"""
AethelDisk Forward Error Correction (FEC) Stack:
1. Outer Layer: Systematic Cauchy MDS Erasure Code over GF(2^8), interleaved across stripes.
   Survives up to P_out / N_out (~22%) complete sector loss (tears, thumbprints, occlusions).
2. Inner Layer: Systematic QC-IRA-LDPC (Quasi-Cyclic Irregular Repeat-Accumulate LDPC)
   with Normalized Min-Sum soft-decision Belief Propagation decoding.
3. Packet Framing: 1024-byte payload + 2-byte packet_id + 4-byte CRC-32 = 1030 bytes (8240 bits).
"""

import zlib
import struct
from concurrent.futures import ProcessPoolExecutor
import numpy as np


# ==============================================================================
# GF(2^8) Arithmetic & Systematic Cauchy MDS Erasure Code
# ==============================================================================

def _build_gf256_tables():
    prim = 0x11D
    exp = np.zeros(512, dtype=np.uint8)
    log = np.zeros(256, dtype=np.int32)
    x = 1
    for i in range(255):
        exp[i] = x
        exp[i + 255] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= prim
    exp[510:] = exp[:2]

    inv = np.zeros(256, dtype=np.uint8)
    for i in range(1, 256):
        inv[i] = exp[255 - log[i]]

    mul = np.zeros((256, 256), dtype=np.uint8)
    for a in range(1, 256):
        la = log[a]
        for b in range(1, 256):
            mul[a, b] = exp[la + log[b]]
    return exp, log, inv, mul


GF_EXP, GF_LOG, GF_INV, GF_MUL = _build_gf256_tables()


def gf_mat_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply GF(256) matrices A (R, K) and B (K, C) -> (R, C) uint8."""
    R, K = A.shape
    _, C = B.shape
    out = np.zeros((R, C), dtype=np.uint8)
    for r in range(R):
        acc = np.zeros(C, dtype=np.uint8)
        row = A[r]
        nz = np.nonzero(row)[0]
        for k in nz:
            acc ^= GF_MUL[row[k], B[k]]
        out[r] = acc
    return out


def gf_invert_matrix(M: np.ndarray) -> np.ndarray:
    """Invert an (E, E) matrix over GF(256) via Gauss-Jordan elimination."""
    E = M.shape[0]
    A = M.copy()
    I = np.eye(E, dtype=np.uint8)
    for col in range(E):
        piv = -1
        for r in range(col, E):
            if A[r, col] != 0:
                piv = r
                break
        if piv < 0:
            raise ValueError("Singular matrix in GF(256) inversion")
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
            I[[col, piv]] = I[[piv, col]]
        inv_p = int(GF_INV[A[col, col]])
        if inv_p != 1:
            A[col] = GF_MUL[inv_p, A[col]]
            I[col] = GF_MUL[inv_p, I[col]]
        for r in range(E):
            if r != col and A[r, col] != 0:
                factor = int(A[r, col])
                A[r] ^= GF_MUL[factor, A[col]]
                I[r] ^= GF_MUL[factor, I[col]]
    return I


class CauchyMDSCodec:
    """Systematic (N_out, K_out) Cauchy MDS erasure codec over GF(256)."""

    def __init__(self, k_data: int = 128, p_parity: int = 36):
        assert k_data + p_parity <= 256, "GF(256) supports N <= 256"
        self.k = k_data
        self.p = p_parity
        self.n = k_data + p_parity
        # Build Cauchy parity generator matrix G of shape (p, k): G[i, j] = 1 / (x_i ^ y_j)
        xs = np.arange(0, p_parity, dtype=np.uint8)
        ys = np.arange(p_parity, p_parity + k_data, dtype=np.uint8)
        diff = xs[:, None] ^ ys[None, :]
        self.G = GF_INV[diff]

    def encode_stripe(self, data_pkts: np.ndarray) -> np.ndarray:
        """
        data_pkts: (k, pkt_bytes) uint8
        returns: (n, pkt_bytes) uint8
        """
        parity = gf_mat_mul(self.G, data_pkts)
        return np.vstack([data_pkts, parity])

    def decode_stripe(self, pkts: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """
        pkts: (n, pkt_bytes) uint8 (erased rows can be anything)
        valid_mask: (n,) bool
        returns: recovered (k, pkt_bytes) uint8
        """
        k = self.k
        data_valid = valid_mask[:k]
        missing_data = np.where(~data_valid)[0]
        if len(missing_data) == 0:
            return pkts[:k].copy()

        avail_parity = np.where(valid_mask[k:])[0]
        e = len(missing_data)
        if len(avail_parity) < e:
            raise ValueError(
                f"Too many erasures in stripe: missing {e} data packets, "
                f"only {len(avail_parity)} parity packets survived."
            )
        chosen_p = avail_parity[:e]
        known_data = np.where(data_valid)[0]

        # parity[chosen_p] = G[chosen_p, known_data] @ data[known_data] ^ G[chosen_p, missing_data] @ data[missing_data]
        rhs = pkts[k + chosen_p].copy()
        if len(known_data) > 0:
            rhs ^= gf_mat_mul(self.G[np.ix_(chosen_p, known_data)], pkts[known_data])

        sub_G = self.G[np.ix_(chosen_p, missing_data)]
        inv_G = gf_invert_matrix(sub_G)
        recovered_missing = gf_mat_mul(inv_G, rhs)

        out = pkts[:k].copy()
        out[missing_data] = recovered_missing
        return out


# ==============================================================================
# Inner Systematic QC-IRA-LDPC Codec
# ==============================================================================

class QCIRALDPC:
    """
    Quasi-Cyclic Irregular Repeat-Accumulate LDPC with staircase dual-diagonal parity.
    Default: K_b=103, M_b=42, Z=80 -> K=8240 bits (1030 bytes), N=11600 bits (rate=0.7103).
    """

    def __init__(self, k_b: int = 103, m_b: int = 42, z: int = 80, col_w: int = 3, seed: int = 42):
        self.k_b = k_b
        self.m_b = m_b
        self.z = z
        self.k = k_b * z
        self.m = m_b * z
        self.n = (k_b + m_b) * z
        self.shifts, self.ev, self.ec = self._build_graph(k_b, m_b, z, col_w, seed)
        self._build_tables()

    @staticmethod
    def _build_graph(k_b, m_b, z, col_w, seed):
        rng = np.random.default_rng(seed)
        shifts = np.full((m_b, k_b), -1, dtype=np.int32)
        row_deg = np.zeros(m_b, dtype=np.int32)
        for c in range(k_b):
            # Mix col_w=3 and slight degree-4 on first 20% columns for stronger waterfall!
            cw = col_w + (1 if c < k_b // 5 else 0)
            for _ in range(cw):
                avail = np.where(shifts[:, c] == -1)[0]
                min_d = row_deg[avail].min()
                cands = avail[row_deg[avail] <= min_d + 1]
                r = int(rng.choice(cands))
                used_cols = np.where(shifts[r, :c] >= 0)[0]
                best_s = int(rng.integers(0, z))
                if len(used_cols) > 0:
                    best_cyc = 10**9
                    placed_rows = np.where(shifts[:, c] >= 0)[0]
                    for s_try in rng.permutation(z)[:20]:
                        cyc = 0
                        for r2 in placed_rows:
                            s_r2_c = shifts[r2, c]
                            for c2 in used_cols:
                                if shifts[r2, c2] >= 0:
                                    if ((s_try - shifts[r, c2]) - (s_r2_c - shifts[r2, c2])) % z == 0:
                                        cyc += 1
                        if cyc == 0:
                            best_s = int(s_try)
                            best_cyc = 0
                            break
                        if cyc < best_cyc:
                            best_cyc = cyc
                            best_s = int(s_try)
                shifts[r, c] = best_s
                row_deg[r] += 1

        edges_v, edges_c = [], []
        for r in range(m_b):
            for c in range(k_b):
                s = shifts[r, c]
                if s >= 0:
                    for zi in range(z):
                        edges_c.append(r * z + zi)
                        edges_v.append(c * z + (zi + s) % z)
        for r in range(m_b):
            for zi in range(z):
                edges_c.append(r * z + zi)
                edges_v.append(k_b * z + r * z + zi)
                if r > 0:
                    edges_c.append(r * z + zi)
                    edges_v.append(k_b * z + (r - 1) * z + zi)
        return shifts, np.array(edges_v, dtype=np.int32), np.array(edges_c, dtype=np.int32)

    def _build_tables(self):
        E = len(self.ev)
        c_deg = np.bincount(self.ec, minlength=self.m)
        max_dc = int(c_deg.max())
        self.c_table = np.full((self.m, max_dc), -1, dtype=np.int32)
        fill = np.zeros(self.m, dtype=np.int32)
        for e_idx, c_idx in enumerate(self.ec):
            self.c_table[c_idx, fill[c_idx]] = e_idx
            fill[c_idx] += 1

        v_deg = np.bincount(self.ev, minlength=self.n)
        max_dv = int(v_deg.max())
        self.v_table = np.full((self.n, max_dv), -1, dtype=np.int32)
        fill_v = np.zeros(self.n, dtype=np.int32)
        for e_idx, v_idx in enumerate(self.ev):
            self.v_table[v_idx, fill_v[v_idx]] = e_idx
            fill_v[v_idx] += 1

        self.valid_c = self.c_table >= 0
        self.c_idx_safe = np.where(self.valid_c, self.c_table, E)
        self.valid_v = self.v_table >= 0
        self.v_idx_safe = np.where(self.valid_v, self.v_table, E)
        self.c_flat_dst = self.c_table[self.valid_c]
        self.v_flat_dst = self.v_table[self.valid_v]

    def encode_bits(self, u_bits: np.ndarray) -> np.ndarray:
        """u_bits: (B, K) uint8 -> (B, N) uint8."""
        B = u_bits.shape[0]
        u = u_bits.reshape(B, self.k_b, self.z)
        p = np.zeros((B, self.m_b, self.z), dtype=np.uint8)
        for r in range(self.m_b):
            acc = np.zeros((B, self.z), dtype=np.uint8)
            for c in range(self.k_b):
                s = self.shifts[r, c]
                if s >= 0:
                    acc ^= np.roll(u[:, c, :], -s, axis=1)
            if r > 0:
                acc ^= p[:, r - 1, :]
            p[:, r, :] = acc
        return np.concatenate([u.reshape(B, -1), p.reshape(B, -1)], axis=1)

    def decode_llr_batch(self, llr: np.ndarray, max_iter: int = 24, alpha: float = 0.75) -> np.ndarray:
        """
        llr: (B, N) float32 (+llr => bit 0, -llr => bit 1)
        returns: (B, K) decoded uint8 info bits
        """
        B = llr.shape[0]
        E = len(self.ev)
        llr_T = np.ascontiguousarray(llr.T, dtype=np.float32)
        c2v = np.zeros((E + 1, B), dtype=np.float32)
        v2c = np.zeros((E + 1, B), dtype=np.float32)
        v2c[:E] = llr_T[self.ev]

        c_mask = self.valid_c[:, :, None]
        v_mask = self.valid_v[:, :, None]
        c_idx_safe = self.c_idx_safe
        v_idx_safe = self.v_idx_safe
        dc_range = np.arange(self.c_table.shape[1])[None, :, None]
        e_pad = np.zeros((E + 1, B), dtype=np.uint8)

        for it in range(max_iter):
            in_c = v2c[c_idx_safe]
            sgn = np.where(c_mask, np.where(in_c < 0.0, -1.0, 1.0), 1.0)
            abs_v = np.where(c_mask, np.abs(in_c), 1e6)
            tot_sgn = np.prod(sgn, axis=1, keepdims=True)
            arg1 = np.argmin(abs_v, axis=1)
            min1 = np.take_along_axis(abs_v, arg1[:, None, :], axis=1)[:, 0, :]
            # Use partition on masked copy or put_along_axis in place
            abs_v[np.arange(self.m)[:, None], arg1, np.arange(B)[None, :]] = 1e6
            min2 = np.min(abs_v, axis=1)

            is_min1 = (dc_range == arg1[:, None, :])
            ext_mag = np.where(is_min1, min2[:, None, :], min1[:, None, :])
            out_c = alpha * tot_sgn * sgn * ext_mag
            c2v[self.c_flat_dst] = out_c[self.valid_c]

            in_v = np.where(v_mask, c2v[v_idx_safe], 0.0)
            tot_v = llr_T + np.sum(in_v, axis=1)

            if it % 4 == 3 or it == max_iter - 1:
                hard = (tot_v < 0.0).astype(np.uint8)
                e_pad[:E] = hard[self.ev]
                syn = np.bitwise_xor.reduce(e_pad[c_idx_safe], axis=1)
                if not np.any(syn):
                    return hard[:self.k].T

            out_v = tot_v[:, None, :] - in_v
            v2c[self.v_flat_dst] = out_v[self.valid_v]

        return (tot_v[:self.k] < 0.0).astype(np.uint8).T

    def decode_llr_parallel(
        self,
        llr: np.ndarray,
        batch_size: int = 64,
        max_iter: int = 24,
        alpha: float = 0.75,
        n_workers: int = 8,
    ) -> np.ndarray:
        """Decode (B, N) LLRs across ProcessPoolExecutor when B exceeds a single batch."""
        B = len(llr)
        if B == 0:
            return np.zeros((0, self.k), dtype=np.uint8)
        if n_workers <= 1 or B <= batch_size:
            return self.decode_llr_batch(llr, max_iter=max_iter, alpha=alpha)
        chunks = [(np.arange(s, min(B, s + batch_size)), llr[s:min(B, s + batch_size)], max_iter, alpha)
                  for s in range(0, B, batch_size)]
        out = np.zeros((B, self.k), dtype=np.uint8)
        with ProcessPoolExecutor(max_workers=min(n_workers, len(chunks)), initializer=_mp_init_ldpc, initargs=(self,)) as ex:
            for idxs, dec_bits in ex.map(_mp_decode_chunk, chunks):
                out[idxs] = dec_bits
        return out


# ==============================================================================
# End-to-End Packet Framing + Interleaved Outer MDS + Inner LDPC Codec
# ==============================================================================

PAYLOAD_BYTES_PER_PKT = 1024
FRAME_BYTES = 1030  # 2B pkt_id + 1024B data + 4B CRC32 = 8240 bits
NUM_STRIPES = 16
K_OUT = 128
P_OUT = 50
N_OUT = K_OUT + P_OUT  # 178 (survives up to 28.1% full-sector erasure!)
TOTAL_DATA_PKTS = NUM_STRIPES * K_OUT  # 2048 packets = 2,097,152 bytes = 2.00 MB exact!
TOTAL_PKTS = NUM_STRIPES * N_OUT       # 2848 packets

FEC_PRESETS = {
    "2mb": {
        "payload_bytes_per_pkt": 1024,
        "num_stripes": 16,
        "k_out": 128,
        "p_out": 50,
        "k_b": 103,
        "m_b": 46,
        "z": 80,
        "col_w": 3,
    },
    "3.5mb_rect": {
        "payload_bytes_per_pkt": 1024,
        "num_stripes": 28,
        "k_out": 128,
        "p_out": 50,
        "k_b": 103,
        "m_b": 46,
        "z": 80,
        "col_w": 3,
    },
    "500kb_rect_tile": {
        "payload_bytes_per_pkt": 1024,
        "num_stripes": 5,
        "k_out": 100,
        "p_out": 38,
        "k_b": 103,
        "m_b": 46,
        "z": 80,
        "col_w": 3,
    },
    "2mb_rect_tile": {
        "payload_bytes_per_pkt": 1024,
        "num_stripes": 16,
        "k_out": 128,
        "p_out": 50,
        "k_b": 103,
        "m_b": 46,
        "z": 80,
        "col_w": 3,
    },
    "3.5mb_rect_tile": {
        "payload_bytes_per_pkt": 1024,
        "num_stripes": 28,
        "k_out": 128,
        "p_out": 50,
        "k_b": 103,
        "m_b": 46,
        "z": 80,
        "col_w": 3,
    },
    "50kb": {
        "payload_bytes_per_pkt": 400,
        "num_stripes": 1,
        "k_out": 128,
        "p_out": 44,
        "k_b": 102,
        "m_b": 58,
        "z": 32,
        "col_w": 3,
    },
    "70kb": {
        "payload_bytes_per_pkt": 560,
        "num_stripes": 1,
        "k_out": 128,
        "p_out": 44,
        "k_b": 142,
        "m_b": 82,
        "z": 32,
        "col_w": 3,
    },
    "3kb_ss": {
        "payload_bytes_per_pkt": 78,
        "num_stripes": 1,
        "k_out": 40,
        "p_out": 14,
        "k_b": 42,
        "m_b": 25,
        "z": 16,
        "col_w": 3,
    },
    "20kb_ss": {
        "payload_bytes_per_pkt": 320,
        "num_stripes": 1,
        "k_out": 64,
        "p_out": 10,
        "k_b": 82,
        "m_b": 26,
        "z": 32,
        "col_w": 3,
    },
    "100kb_rect": {
        "payload_bytes_per_pkt": 512,
        "num_stripes": 1,
        "k_out": 200,
        "p_out": 54,
        "k_b": 130,
        "m_b": 76,
        "z": 32,
        "col_w": 3,
    },
    "64kb_rect_print": {
        "payload_bytes_per_pkt": 410,
        "num_stripes": 1,
        "k_out": 160,
        "p_out": 46,
        "k_b": 104,
        "m_b": 62,
        "z": 32,
        "col_w": 3,
    },
    "32kb_rect_ss": {
        "payload_bytes_per_pkt": 256,
        "num_stripes": 1,
        "k_out": 128,
        "p_out": 22,
        "k_b": 131,
        "m_b": 42,
        "z": 16,
        "col_w": 3,
    },
    "12kb_chat_ss": {
        "payload_bytes_per_pkt": 256,
        "num_stripes": 1,
        "k_out": 48,
        "p_out": 14,
        "k_b": 131,
        "m_b": 42,
        "z": 16,
        "col_w": 3,
    },
}


# Worker globals for multiprocessing LDPC decoding
_MP_LDPC = None


def _mp_init_ldpc(ldpc_obj):
    global _MP_LDPC
    _MP_LDPC = ldpc_obj


def _mp_decode_chunk(args):
    idxs, llr_chunk, max_iter = args[:3]
    alpha = args[3] if len(args) > 3 else 0.75
    return idxs, _MP_LDPC.decode_llr_batch(llr_chunk, max_iter=max_iter, alpha=alpha)


class AethelFECCodec:
    """Complete Outer Cauchy-MDS + CRC-32 + Inner QC-IRA-LDPC codec (supports '2mb' and '50kb' presets)."""

    def __init__(self, ldpc_m_b: int | None = None, preset: str = "2mb"):
        if preset not in FEC_PRESETS:
            raise ValueError(f"Unknown FEC preset {preset!r}; expected one of {list(FEC_PRESETS)}")
        cfg = FEC_PRESETS[preset]
        self.preset = preset
        self.payload_bytes_per_pkt = cfg["payload_bytes_per_pkt"]
        self.frame_bytes = self.payload_bytes_per_pkt + 6  # 2B pkt_id + payload + 4B CRC32
        self.num_stripes = cfg["num_stripes"]
        self.k_out = cfg["k_out"]
        self.p_out = cfg["p_out"]
        self.n_out = self.k_out + self.p_out
        self.total_data_pkts = self.num_stripes * self.k_out
        self.total_pkts = self.num_stripes * self.n_out

        m_b = cfg["m_b"] if ldpc_m_b is None else ldpc_m_b
        self.mds = CauchyMDSCodec(k_data=self.k_out, p_parity=self.p_out)
        self.ldpc = QCIRALDPC(k_b=cfg["k_b"], m_b=m_b, z=cfg["z"], col_w=cfg["col_w"], seed=42)
        self.frame_bits = self.frame_bytes * 8
        assert self.ldpc.k >= self.frame_bits

    def encode(self, data: bytes) -> np.ndarray:
        """Encode exact preset payload bytes into (total_pkts, N_in) uint8 bit matrix."""
        expected = self.total_data_pkts * self.payload_bytes_per_pkt
        if len(data) != expected:
            raise ValueError(f"Expected exact {expected} bytes ({self.preset}), got {len(data)}")

        arr = np.frombuffer(data, dtype=np.uint8).reshape(self.total_data_pkts, self.payload_bytes_per_pkt)
        stripes_data = np.zeros((self.num_stripes, self.k_out, self.payload_bytes_per_pkt), dtype=np.uint8)
        for s in range(self.num_stripes):
            stripes_data[s] = arr[s::self.num_stripes]

        all_pkts_payload = np.zeros((self.num_stripes, self.n_out, self.payload_bytes_per_pkt), dtype=np.uint8)
        for s in range(self.num_stripes):
            all_pkts_payload[s] = self.mds.encode_stripe(stripes_data[s])

        frames = np.zeros((self.total_pkts, self.frame_bytes), dtype=np.uint8)
        tile_idx = 0
        for j in range(self.n_out):
            for s in range(self.num_stripes):
                payload_bytes = all_pkts_payload[s, j].tobytes()
                hdr = struct.pack(">H", tile_idx)
                body = hdr + payload_bytes
                crc = zlib.crc32(body) & 0xFFFFFFFF
                frames[tile_idx] = np.frombuffer(body + struct.pack(">I", crc), dtype=np.uint8)
                tile_idx += 1

        u_bits = np.unpackbits(frames, axis=1)
        if self.ldpc.k > self.frame_bits:
            pad = np.zeros((self.total_pkts, self.ldpc.k - self.frame_bits), dtype=np.uint8)
            u_bits = np.concatenate([u_bits, pad], axis=1)
        return self.ldpc.encode_bits(u_bits)

    def encode_2mb(self, data: bytes) -> np.ndarray:
        return self.encode(data)

    def decode(self, llrs: np.ndarray, batch_size: int = 64, max_iter: int = 24,
               erased_hint: np.ndarray | None = None, n_workers: int = 8) -> tuple[bytes, dict]:
        """Decode (total_pkts, N_in) LLRs back to exact payload bytes."""
        assert llrs.shape == (self.total_pkts, self.ldpc.n)
        decoded_u = np.zeros((self.total_pkts, self.ldpc.k), dtype=np.uint8)
        skip = np.zeros(self.total_pkts, dtype=bool)
        if erased_hint is not None:
            skip = erased_hint.astype(bool)

        to_decode = np.where(~skip)[0]
        chunks = []
        for start in range(0, len(to_decode), batch_size):
            idxs = to_decode[start:start + batch_size]
            chunks.append((idxs, llrs[idxs], max_iter))

        if n_workers > 1 and len(chunks) > 1:
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_mp_init_ldpc, initargs=(self.ldpc,)) as ex:
                for idxs, dec_chunk in ex.map(_mp_decode_chunk, chunks):
                    decoded_u[idxs] = dec_chunk
        else:
            for idxs, llr_chunk, mi in chunks:
                decoded_u[idxs] = self.ldpc.decode_llr_batch(llr_chunk, max_iter=mi)

        frames = np.packbits(decoded_u[:, :self.frame_bits], axis=1)
        stripe_pkts = np.zeros((self.num_stripes, self.n_out, self.payload_bytes_per_pkt), dtype=np.uint8)
        stripe_valid = np.zeros((self.num_stripes, self.n_out), dtype=bool)

        crc_ok = 0
        crc_fail = 0
        for j in range(self.n_out):
            for s in range(self.num_stripes):
                tile_idx = j * self.num_stripes + s
                if skip[tile_idx]:
                    crc_fail += 1
                    continue
                raw = frames[tile_idx].tobytes()
                pkt_id = struct.unpack(">H", raw[:2])[0]
                crc_read = struct.unpack(">I", raw[-4:])[0]
                crc_calc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
                if pkt_id == tile_idx and crc_read == crc_calc:
                    stripe_pkts[s, j] = frames[tile_idx, 2:-4]
                    stripe_valid[s, j] = True
                    crc_ok += 1
                else:
                    crc_fail += 1

        print(f"  [FEC] CRC passed={crc_ok}/{self.total_pkts}, failed/erased={crc_fail}, per_stripe_erasures={[int(np.sum(~stripe_valid[s])) for s in range(self.num_stripes)]}", flush=True)
        recovered_stripes = np.zeros((self.num_stripes, self.k_out, self.payload_bytes_per_pkt), dtype=np.uint8)
        stripe_erasures = []
        for s in range(self.num_stripes):
            missing_cnt = int(np.sum(~stripe_valid[s]))
            stripe_erasures.append(missing_cnt)
            recovered_stripes[s] = self.mds.decode_stripe(stripe_pkts[s], stripe_valid[s])

        out_arr = np.zeros((self.total_data_pkts, self.payload_bytes_per_pkt), dtype=np.uint8)
        for s in range(self.num_stripes):
            out_arr[s::self.num_stripes] = recovered_stripes[s]

        stats = {
            "total_packets": self.total_pkts,
            "crc_passed": crc_ok,
            "crc_failed_erased": crc_fail,
            "max_stripe_erasures": max(stripe_erasures),
            "stripe_erasure_capacity": self.p_out,
            "skipped_by_occlusion": int(np.sum(skip)),
        }
        return out_arr.tobytes(), stats

    def decode_2mb(self, llrs: np.ndarray, batch_size: int = 64, max_iter: int = 24,
                   erased_hint: np.ndarray | None = None, n_workers: int = 8) -> tuple[bytes, dict]:
        return self.decode(llrs, batch_size=batch_size, max_iter=max_iter,
                           erased_hint=erased_hint, n_workers=n_workers)


if __name__ == "__main__":
    import os, time, hashlib
    from scipy.stats import norm

    print("Testing AethelFECCodec with 2 MB random incompressible data...")
    codec = AethelFECCodec(ldpc_m_b=42)
    data = os.urandom(2 * 1024 * 1024)
    h_orig = hashlib.sha256(data).hexdigest()

    t0 = time.time()
    coded = codec.encode_2mb(data)
    t_enc = time.time() - t0
    print(f"Encoded 2 MB -> {coded.shape} bits ({coded.size:,} total bits) in {t_enc:.2f}s")

    # Simulate 4.5% raw bit errors + 15% total packet erasures (simulating torn corner/thumb!)
    rng = np.random.default_rng(77)
    sig = 1.0 / norm.ppf(1.0 - 0.045)
    tx = 1.0 - 2.0 * coded.astype(np.float32)
    rx = tx + rng.normal(0, sig, size=tx.shape).astype(np.float32)
    llrs = 2.0 * rx / (sig**2)

    # Erase 15% of packets completely (random + contiguous block)
    erased = np.zeros(TOTAL_PKTS, dtype=bool)
    erased[:390] = True  # ~14.9% contiguous chunk destroyed!
    llrs[erased] = 0.0

    t1 = time.time()
    rec, stats = codec.decode_2mb(llrs, batch_size=64, max_iter=20)
    t_dec = time.time() - t1
    h_rec = hashlib.sha256(rec).hexdigest()
    print(f"Decoded in {t_dec:.2f}s | Stats: {stats}")
    print(f"SHA256 match: {h_orig == h_rec} ({h_orig[:16]}...)")
    assert h_orig == h_rec
    print("SUCCESS: 100% bit-exact 2 MB recovery under 4.5% BER + 14.9% contiguous erasure!")
