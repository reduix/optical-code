"""
Infinite-Zoom True Vector PDF Optical Storage & Dual Recovery System
===================================================================
Encodes maximal 1-Bit (3.50 MB = 1,242.8x Max QR) and 4-Bit (1.00 MB = 355.1x Max QR)
pure B&W payloads into a ZERO-RASTER-IMAGE (images == 0) ISO 32000 PDF where every symbol
and fiducial stays mathematically sharp at arbitrary 100% -> 6400%+ PDF zoom:

  Page 1 — 1-Bit True Hexagonal-Lattice Vector Sheet (AethelRect-Vector-3.50MB):
    - 61 x 82 sector grid (4,984 coded sectors = 28 Cauchy MDS(128, 50) stripes x 1,024 B/pkt)
    - Uses ISO 32000 Type0/CIDFontType2 (/Identity-H) 256-glyph 4x2 staggered-hex vector TrueType
      font (/F1, lsb=xMin) inside 8x8 spatial /BBox Form XObjects (/K_k, per-sector BT..ET)
      + cubic-Bezier Micro-Bullseyes + Compass + 6 Stars.
    - Total Incompressible Payload: 3,670,016 B (3.50 MB = 29,360,128 bits = 1,242.8x Max QR).

  Page 2 — 4-Bit True Neural Bio-Glyph Vector Sheet (MorphoRect-Vector-1.00MB):
    - 68 x 84 sector grid (5,696 coded sectors = 32 Cauchy MDS(128, 50) stripes x 256 B/pkt)
    - All 16 STE-trained curved bio-glyphs from MorphoGlyphNet compiled into a lossless 256-glyph
      orthogonal-contour pair TrueType font (/F2, Type0/CIDFontType2 /Identity-H) inside 8x8
      spatial /BBox Form XObjects (/S_k, per-sector BT..ET) + cubic-Bezier Micro-Eyespots.
    - Total Incompressible Payload: 1,048,576 B (1.00 MB = 8,388,608 bits = 355.1x Max QR).

Two Complementary Recovery Algorithms:
  Algorithm 1 (BlindVectorZoomDecoder):
    Opens ONLY the PDF, verifies 0 embedded bitmaps, builds a DisplayList once, sweeps
    high-zoom overlapping viewports (~1400%-2200% zoom, razor-sharp edges), runs blind
    fiducial tracking + Poly-5 + 2D-DFE/MorphoGlyphNet + parallel QC-IRA-LDPC + CRC-32 with
    per-stripe Early-Stop -> Cauchy MDS bit-exact reconstruction.
  Algorithm 2 (DirectVectorGeometryDecoder):
    Extracts the embedded TrueType vector glyph outlines (/FontFile2) + spatial PDF Form
    XObject text streams directly across CPU workers, maps vector glyph coordinates back into
    exact sector bits/glyphs, and decodes via parallel QC-IRA-LDPC + CRC-32 + Cauchy MDS (0 err).
"""

import io
import re
import sys
import zlib
import time
import json
import struct
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import pymupdf
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT / "aethel_disk") not in sys.path:
    sys.path.insert(0, str(SRC_ROOT / "aethel_disk"))
if str(SRC_ROOT / "morpho_glyph") not in sys.path:
    sys.path.insert(0, str(SRC_ROOT / "morpho_glyph"))

from fec_codec import AethelFECCodec, CauchyMDSCodec, QCIRALDPC
from geometry_lattice import AethelDiskGeometry, sector_whitening_mask
from tile_sweep import BlindTileScanner
from neural_glyph_codec import MorphoGlyphNet
from run_morpho_multishot_250kb import (
    G_SEC, CAM_SZ, P_SCALE, P_SZ, SEC_PRT_PX,
    build_morpho_rect_mask,
)
from fast_morpho_decoder import prepare_fast_jit_decoder, fast_blind_extract_morpho_llrs


# ==============================================================================
# 4-Bit 1.00 MB Self-Identifying Multi-Stripe FEC (32 x Cauchy(128, 50))
# ==============================================================================

VEC4_PAYLOAD_BYTES = 256
VEC4_MAGIC_TAG = 0xA55A
VEC4_FRAME_BYTES = 264  # 2B pid + 2B magic + 256B payload + 4B CRC32 = 2,112 bits
VEC4_STRIPES = 32
VEC4_K_OUT = 128
VEC4_P_OUT = 50
VEC4_N_OUT = VEC4_K_OUT + VEC4_P_OUT      # 178 (28.1% full-sector erasure tolerance)
VEC4_DATA_PKTS = VEC4_STRIPES * VEC4_K_OUT  # 4,096 pkts = 1,048,576 B = 1.00 MB exact!
VEC4_TOTAL_PKTS = VEC4_STRIPES * VEC4_N_OUT  # 5,696 coded sectors
VEC4_ROWS = 68
VEC4_COLS = 84

_BLK_DO_RE = re.compile(rb"q 1 0 0 1 ([-\d.]+) ([-\d.]+) cm /(K\d+|S\d+) Do Q")

_ESC_BYTES = [
    b"\\\\" if b == 92 else b"\\(" if b == 40 else b"\\)" if b == 41 else b"\\012" if b == 10 else b"\\015" if b == 13 else bytes([b])
    for b in range(256)
]


def _escape_pdf_bytes(raw_u8: bytes) -> bytes:
    """Escape raw bytes into an exact ISO 32000 literal string payload."""
    return b"".join(_ESC_BYTES[b] for b in raw_u8)


def _unescape_pdf_bytes(esc: bytes) -> bytes:
    """Invert ISO 32000 literal string escapes (single pass) back into raw bytes."""
    if b"\\" not in esc:
        return esc
    out = bytearray()
    i, n = 0, len(esc)
    while i < n:
        ch = esc[i]
        if ch != 92:
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= n:
            break
        nxt = esc[i]
        if nxt in (92, 40, 41):  # \\, \(, \)
            out.append(nxt)
            i += 1
        elif 48 <= nxt <= 55:  # octal \ddd
            oct_val = nxt - 48
            j = 1
            while j < 3 and i + j < n and 48 <= esc[i + j] <= 55:
                oct_val = (oct_val << 3) + (esc[i + j] - 48)
                j += 1
            out.append(oct_val & 0xFF)
            i += j
        elif nxt == 110:  # \n
            out.append(10)
            i += 1
        elif nxt == 114:  # \r
            out.append(13)
            i += 1
        else:
            out.append(nxt)
            i += 1
    return bytes(out)


class MorphoVector1MBFEC:
    """32-stripe GF(256) Cauchy MDS(128, 50) + QC-IRA-LDPC(66, 36, 32) for 1.00 MB Vector Page."""

    def __init__(self):
        self.num_stripes = VEC4_STRIPES
        self.k_out = VEC4_K_OUT
        self.p_out = VEC4_P_OUT
        self.n_out = VEC4_N_OUT
        self.total_data_pkts = VEC4_DATA_PKTS
        self.total_pkts = VEC4_TOTAL_PKTS
        self.mds = CauchyMDSCodec(k_data=self.k_out, p_parity=self.p_out)
        self.ldpc = QCIRALDPC(k_b=66, m_b=36, z=32, col_w=3, seed=42)
        assert self.ldpc.k == VEC4_FRAME_BYTES * 8
        assert self.ldpc.n == 3264

    def encode(self, data: bytes) -> np.ndarray:
        assert len(data) == self.total_data_pkts * VEC4_PAYLOAD_BYTES
        raw = np.frombuffer(data, dtype=np.uint8).reshape(self.total_data_pkts, VEC4_PAYLOAD_BYTES)
        all_pkts = np.zeros((self.total_pkts, VEC4_PAYLOAD_BYTES), dtype=np.uint8)
        for s in range(self.num_stripes):
            all_pkts[s::self.num_stripes] = self.mds.encode_stripe(raw[s::self.num_stripes])
        frames = np.zeros((self.total_pkts, VEC4_FRAME_BYTES), dtype=np.uint8)
        for pid in range(self.total_pkts):
            body = struct.pack(">HH", pid, VEC4_MAGIC_TAG) + all_pkts[pid].tobytes()
            crc = zlib.crc32(body) & 0xFFFFFFFF
            frames[pid] = np.frombuffer(body + struct.pack(">I", crc), dtype=np.uint8)
        return self.ldpc.encode_bits(np.unpackbits(frames, axis=1))


def _extract_packets_4bit_tile(
    cam_u8: np.ndarray,
    net,
    fec: MorphoVector1MBFEC,
    mask: dict,
    jit_dec,
    collected: dict[int, bytes],
) -> dict:
    """Decode one zoomed 4-bit tile via normalized JIT MorphoGlyphNet and insert valid >HH packets."""
    t0 = time.time()
    llrs, info = fast_blind_extract_morpho_llrs(cam_u8, net, mask, jit_dec=jit_dec)
    hard_k = fec.ldpc.decode_llr_batch(llrs, max_iter=15, alpha=0.75)
    frame_bytes = np.packbits(hard_k, axis=1)

    crc_ok, added = 0, 0
    for row in frame_bytes:
        rb = row.tobytes()
        pid, tag = struct.unpack(">HH", rb[:4])
        if tag != VEC4_MAGIC_TAG or pid >= fec.total_pkts:
            continue
        crc_obs = struct.unpack(">I", rb[VEC4_FRAME_BYTES - 4:VEC4_FRAME_BYTES])[0]
        if (zlib.crc32(rb[:VEC4_FRAME_BYTES - 4]) & 0xFFFFFFFF) == crc_obs:
            crc_ok += 1
            if pid not in collected:
                collected[pid] = rb[4:4 + VEC4_PAYLOAD_BYTES]
                added += 1
    return {"crc_ok": crc_ok, "added": added, "pilot_acc": info["pilot_bit_acc"], "rms": info["poly_rms_px"], "sec": round(time.time() - t0, 2)}


# ==============================================================================
# ISO 32000 Type0/CIDFontType2 TrueType Vector Font Builders & Contour Tracers
# ==============================================================================

def _trace_ortho_contours(grid_01: np.ndarray, scale: int = 20) -> list[list[tuple[int, int]]]:
    """
    Convert binary mask (H, W), 1=black, into non-overlapping exact boundary polygons
    in TrueType font units (y-up, grid row 0 at top y=H*scale, row H-1 at bottom y=0).
    CW for outer boundaries, CCW for holes (TrueType non-zero winding rule).
    """
    H, W = grid_01.shape
    m = grid_01[::-1, :]
    next_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for iy in range(H):
        for x in range(W):
            if m[iy, x] == 0:
                continue
            if iy == 0 or m[iy - 1, x] == 0:
                next_map.setdefault((x + 1, iy), []).append((x, iy))
            if x == 0 or m[iy, x - 1] == 0:
                next_map.setdefault((x, iy), []).append((x, iy + 1))
            if iy == H - 1 or m[iy + 1, x] == 0:
                next_map.setdefault((x, iy + 1), []).append((x + 1, iy + 1))
            if x == W - 1 or m[iy, x + 1] == 0:
                next_map.setdefault((x + 1, iy + 1), []).append((x + 1, iy))

    contours = []
    while next_map:
        start = next(iter(next_map))
        nxt = next_map[start].pop()
        if not next_map[start]:
            del next_map[start]
        pts = [start]
        dx0, dy0 = nxt[0] - start[0], nxt[1] - start[1]
        cur = nxt
        while cur != start:
            cands = next_map[cur]
            if len(cands) == 1:
                nxt2 = cands.pop()
                del next_map[cur]
            else:
                pref = (dy0, -dx0)
                pick_i = 0
                for ci, cand in enumerate(cands):
                    if (cand[0] - cur[0], cand[1] - cur[1]) == pref:
                        pick_i = ci
                        break
                nxt2 = cands.pop(pick_i)
                if not cands:
                    del next_map[cur]
            dx1, dy1 = nxt2[0] - cur[0], nxt2[1] - cur[1]
            if (dx1, dy1) != (dx0, dy0):
                pts.append(cur)
                dx0, dy0 = dx1, dy1
            cur = nxt2
        if len(pts) >= 3:
            v_in = (pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
            v_out = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            if v_in[0] * v_out[1] - v_in[1] * v_out[0] == 0 and (v_in[0] * v_out[0] + v_in[1] * v_out[1]) > 0:
                pts.pop(0)
        contours.append([(px * scale, py * scale) for px, py in pts])
    return contours


def _build_p1_4x2_ttf(dx_scale: int = 1000, dy_scale: int = 866) -> bytes:
    """
    Build 512-glyph Type0 TrueType font where GID 256..511 encode 4 cols x 2 staggered hex rows.
    GIDs >= 256 ensure big-endian high bytes stay non-NUL (0x01), while `lsb=xMin` keeps
    horizontal cell spacing sub-pixel exact.
    """
    g_names = [".notdef"] + [f"g{i:03d}" for i in range(1, 512)]
    glyph_dict = {".notdef": TTGlyphPen(None).glyph()}
    metrics = {".notdef": (4 * dx_scale, 0)}
    for i in range(1, 256):
        glyph_dict[f"g{i:03d}"] = TTGlyphPen(None).glyph()
        metrics[f"g{i:03d}"] = (4 * dx_scale, 0)

    half_dx = dx_scale // 2
    pad_a = int(0.45 * dx_scale)
    pad_b = int(0.55 * dx_scale)
    for val in range(256):
        pen = TTGlyphPen(None)
        xmin = None
        for rr in range(2):
            row_bits = (val >> (rr * 4)) & 0xF
            sh = half_dx if (rr == 1) else 0
            cy = -rr * dy_scale
            y0, y1 = cy - pad_a, cy + pad_a
            c = 0
            while c < 4:
                if (row_bits >> c) & 1:
                    c0 = c
                    while c < 4 and ((row_bits >> c) & 1):
                        c += 1
                    x0 = c0 * dx_scale + sh - pad_a
                    x1 = c * dx_scale + sh - pad_b
                    if xmin is None or x0 < xmin:
                        xmin = x0
                    pen.moveTo((x0, y0))
                    pen.lineTo((x0, y1))
                    pen.lineTo((x1, y1))
                    pen.lineTo((x1, y0))
                    pen.closePath()
                else:
                    c += 1
        name = f"g{256 + val:03d}"
        glyph_dict[name] = pen.glyph()
        metrics[name] = (4 * dx_scale, 0 if xmin is None else xmin)

    fb = FontBuilder(10000, isTTF=True)
    fb.setupGlyphOrder(g_names)
    fb.setupCharacterMap({})
    fb.setupGlyf(glyph_dict)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=2000, descent=-1000)
    fb.setupNameTable({"familyName": "Aethel4x2CID", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=2000, sTypoDescender=-1000, usWinAscent=2000, usWinDescent=1000)
    fb.setupPost(keepGlyphNames=False)
    buf = io.BytesIO()
    fb.font.save(buf)
    return buf.getvalue()


def _build_p2_pair_ttf(glyph_bin_01: np.ndarray, unit: int = 20) -> bytes:
    """
    Build 512-glyph Type0 TrueType font where GID 256..511 encode all 256 horizontal pairs
    (24 x 12 grid) of 4-bit MorphoGlyphNet symbols as lossless orthogonal contours.
    """
    g_names = [".notdef"] + [f"p{i:03d}" for i in range(1, 512)]
    glyph_dict = {".notdef": TTGlyphPen(None).glyph()}
    metrics = {".notdef": (24 * unit, 0)}
    for i in range(1, 256):
        glyph_dict[f"p{i:03d}"] = TTGlyphPen(None).glyph()
        metrics[f"p{i:03d}"] = (24 * unit, 0)

    for idx in range(256):
        g0, g1 = idx >> 4, idx & 15
        mask = np.hstack([glyph_bin_01[g0], glyph_bin_01[g1]])
        contours = _trace_ortho_contours(mask, scale=unit)
        pen = TTGlyphPen(None)
        xmin = None
        for pts in contours:
            for p in pts:
                if xmin is None or p[0] < xmin:
                    xmin = p[0]
            pen.moveTo(pts[0])
            for p in pts[1:]:
                pen.lineTo(p)
            pen.closePath()
        name = f"p{256 + idx:03d}"
        glyph_dict[name] = pen.glyph()
        metrics[name] = (24 * unit, 0 if xmin is None else xmin)

    fb = FontBuilder(240, isTTF=True)
    fb.setupGlyphOrder(g_names)
    fb.setupCharacterMap({})
    fb.setupGlyf(glyph_dict)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=240, descent=0)
    fb.setupNameTable({"familyName": "MorphoPairCID", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=240, sTypoDescender=0, usWinAscent=240, usWinDescent=0)
    fb.setupPost(keepGlyphNames=False)
    buf = io.BytesIO()
    fb.font.save(buf)
    return buf.getvalue()


def _embed_type0_cid_ttf(doc: pymupdf.Document, ttf_bytes: bytes, base_name: str, dw: int, bbox: str) -> int:
    """Embed TrueType font as ISO 32000 Type0 / CIDFontType2 / Identity-H / CIDToGIDMap /Identity."""
    ff_xr = doc.get_new_xref()
    doc.update_object(ff_xr, f"<< /Length1 {len(ttf_bytes)} >>")
    doc.update_stream(ff_xr, ttf_bytes)

    fd_xr = doc.get_new_xref()
    doc.update_object(
        fd_xr,
        f"<< /Type /FontDescriptor /FontName /{base_name} /Flags 4 "
        f"/FontBBox {bbox} /ItalicAngle 0 /Ascent 240 /Descent -100 "
        f"/CapHeight 240 /StemV 80 /FontFile2 {ff_xr} 0 R >>",
    )

    cid_xr = doc.get_new_xref()
    doc.update_object(
        cid_xr,
        f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{base_name} "
        f"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
        f"/FontDescriptor {fd_xr} 0 R /DW {dw} /CIDToGIDMap /Identity >>",
    )

    f0_xr = doc.get_new_xref()
    doc.update_object(
        f0_xr,
        f"<< /Type /Font /Subtype /Type0 /BaseFont /{base_name} "
        f"/Encoding /Identity-H /DescendantFonts [{cid_xr} 0 R] >>",
    )
    return f0_xr


def _extract_gid_samples_from_ttf(ttf_bytes: bytes, gids: list[int], pts_xy: np.ndarray) -> dict[int, np.ndarray]:
    """
    Evaluate exact binary black/white occupancy (1=black inside glyph) at `(N, 2)` font-unit
    coordinates directly from embedded TrueType `glyf` vector polygon contours.
    """
    tt = TTFont(io.BytesIO(ttf_bytes))
    glyf = tt["glyf"]
    gorder = tt.getGlyphOrder()
    sx = pts_xy[:, 0]
    sy = pts_xy[:, 1]
    n_pts = len(pts_xy)
    out = {}
    for gid in gids:
        g = glyf[gorder[gid]]
        if g.numberOfContours == 0:
            out[gid] = np.zeros(n_pts, dtype=np.uint8)
            continue
        coords, end_pts, _ = g.getCoordinates(glyf)
        pts = np.asarray(coords, dtype=np.int32)
        cross = np.zeros(n_pts, dtype=np.int32)
        start = 0
        for end in end_pts:
            c_pts = pts[start:end + 1]
            start = end + 1
            nxt = np.roll(c_pts, -1, axis=0)
            is_vert = (c_pts[:, 0] == nxt[:, 0]) & (c_pts[:, 1] != nxt[:, 1])
            for p0, p1 in zip(c_pts[is_vert], nxt[is_vert]):
                xv = int(p0[0])
                ya, yb = int(min(p0[1], p1[1])), int(max(p0[1], p1[1]))
                cross ^= ((sy >= ya) & (sy < yb) & (xv > sx))
        out[gid] = (cross & 1).astype(np.uint8)
    tt.close()
    return out


def _extract_embedded_ttf_from_xobj(doc: pymupdf.Document, xobj_xr: int, font_key: str) -> bytes:
    """Extract raw TrueType font bytes from an XObject's embedded Type0/CIDFontType2 /FontFile2."""
    res_type, res_val = doc.xref_get_key(xobj_xr, "Resources")
    if res_type == "xref":
        res_val = doc.xref_object(int(res_val.split()[0]))
    f_xr = int(re.search(rf"/{font_key}\s+(\d+)\s+0\s+R", res_val).group(1))
    cid_xr = int(re.search(r"(\d+)\s+0\s+R", doc.xref_get_key(f_xr, "DescendantFonts")[1]).group(1))
    fd_xr = int(re.search(r"(\d+)\s+0\s+R", doc.xref_get_key(cid_xr, "FontDescriptor")[1]).group(1))
    ff_xr = int(re.search(r"(\d+)\s+0\s+R", doc.xref_get_key(fd_xr, "FontFile2")[1]).group(1))
    return doc.xref_stream(ff_xr)


# ==============================================================================
# Cubic-Bezier Circle & Picklable Parallel Stream Parsers (Algorithm 2)
# ==============================================================================

def _bezier_circle_ops(cx: float, cy: float, r: float, fill_rgb: str = "0 0 0 rg") -> list[str]:
    """Emit exact 4-segment cubic Bezier circle (`m ... c ... h f`) in PDF user coordinates."""
    k = 0.5522847498 * r
    return [
        fill_rgb,
        f"{cx + r:.3f} {cy:.3f} m",
        f"{cx + r:.3f} {cy + k:.3f} {cx + k:.3f} {cy + r:.3f} {cx:.3f} {cy + r:.3f} c",
        f"{cx - k:.3f} {cy + r:.3f} {cx - r:.3f} {cy + k:.3f} {cx - r:.3f} {cy:.3f} c",
        f"{cx - r:.3f} {cy - k:.3f} {cx - k:.3f} {cy - r:.3f} {cx:.3f} {cy - r:.3f} c",
        f"{cx + k:.3f} {cy - r:.3f} {cx + r:.3f} {cy - k:.3f} {cx + r:.3f} {cy:.3f} c",
        "h f",
    ]


def _p1_parse_block_worker(args: tuple) -> list[np.ndarray]:
    """Extract valid 1-bit sector LLR vectors from Page 1 /K_k Type0 text stream + TTFont `glyf` LUT."""
    blk_bytes, s_rows, s_cols, pr0, pr1, pc0, pc1, pilot_bits, data_coords, whiten, gid_to_4x2_01 = args
    sec_grids: list[np.ndarray] = []
    cur_sg = None
    row_pair = 0

    for line in blk_bytes.split(b"\n"):
        if line == b"BT":
            cur_sg = np.ones((s_rows, s_cols), dtype=np.uint8)
            row_pair = 0
        elif line == b"ET":
            if cur_sg is not None:
                sec_grids.append(cur_sg)
                cur_sg = None
        elif cur_sg is not None and line.endswith(b") Tj"):
            lp = line.find(b"(")
            if lp == -1:
                continue
            raw = _unescape_pdf_bytes(line[lp + 1:-4])
            gids = np.frombuffer(raw, dtype=">u2")
            # gid_to_4x2_01: (512, 2, 4) -> 1=black in glyf -> cell bit 0=black, 1=white!
            blk_bits = (1 - gid_to_4x2_01[gids]).transpose(1, 0, 2).reshape(2, s_cols)
            cur_sg[2 * row_pair:2 * row_pair + 2] = blk_bits
            row_pair += 1

    out_llrs = []
    dc_r, dc_c = data_coords[:, 0], data_coords[:, 1]
    n_ldpc = len(whiten)
    for sg in sec_grids:
        if float(np.mean(sg[pr0:pr1, pc0:pc1] == pilot_bits)) < 0.99:
            continue
        bits_rx = sg[dc_r, dc_c][:n_ldpc] ^ whiten
        out_llrs.append(np.where(bits_rx == 1, -12.0, 12.0).astype(np.float32))
    return out_llrs


def _p2_parse_block_worker(args: tuple) -> list[np.ndarray]:
    """Extract valid 4-bit sector LLR vectors from Page 2 /S_k Type0 text stream + TTFont `glyf` LUT."""
    blk_bytes, gid_to_pair, pilot_g, data_coords, wh2 = args
    sec_grids: list[np.ndarray] = []
    cur_sg = None
    rr = 0

    for line in blk_bytes.split(b"\n"):
        if line == b"BT":
            cur_sg = np.empty((G_SEC, G_SEC), dtype=np.uint8)
            rr = 0
        elif line == b"ET":
            if cur_sg is not None:
                sec_grids.append(cur_sg)
                cur_sg = None
        elif cur_sg is not None and line.endswith(b") Tj"):
            lp = line.find(b"(")
            if lp == -1:
                continue
            raw = _unescape_pdf_bytes(line[lp + 1:-4])
            gids = np.frombuffer(raw, dtype=">u2")
            cur_sg[rr] = gid_to_pair[gids].reshape(-1)
            rr += 1

    out_llrs = []
    dc_r, dc_c = data_coords[:, 0], data_coords[:, 1]
    bit_masks = (1 << np.arange(4, dtype=np.uint8))[None, :]
    for sg in sec_grids:
        if np.any(sg == 255) or np.any(sg[13:17, 13:17] != pilot_g):
            continue
        syms_clean = sg[dc_r, dc_c] ^ wh2
        bits_rx = ((syms_clean[:, None] & bit_masks) != 0).astype(np.uint8).ravel()
        out_llrs.append(np.where(bits_rx == 1, -12.0, 12.0).astype(np.float32))
    return out_llrs


# ==============================================================================
# True Vector PDF Builder (Page 1: 3.50 MB 1-Bit Hex + Page 2: 1.00 MB 4-Bit)
# ==============================================================================

def build_infinite_vector_pdf(
    out_pdf: Path,
    data_1bit_35mb: bytes,
    data_4bit_1mb: bytes,
    net: MorphoGlyphNet,
) -> dict:
    """
    Create ZERO-RASTER-IMAGE 2-page Infinite-Zoom True Vector PDF:
      Page 1: 3.50 MB 1-Bit True Hexagonal Lattice (AethelRect-Vector-3.50MB)
      Page 2: 1.00 MB 4-Bit Neural Bio-Glyph Sheet (MorphoRect-Vector-1.00MB)
    Uses ISO 32000 Type0/CIDFontType2 (/Identity-H) 256-glyph vector TrueType fonts
    inside 8x8 spatial /BBox Form XObjects (per-sector BT..ET) + garbage=4/objstms=1 for
    ~16 MB total PDF size and 1-3s page opening across Chrome, Edge, Acrobat, and MuPDF.
    """
    t0 = time.time()
    doc = pymupdf.open()
    page_w, page_h = 1140.0, 840.0  # Clean 4:3 Landscape Vector Sheet

    # --------------------------------------------------------------------------
    # PAGE 1: 1-Bit 3.50 MB Spatial Type0 Vector Font (/K_k 8x8 blocks)
    # --------------------------------------------------------------------------
    p1 = doc.new_page(width=page_w, height=page_h)
    ttf1_bytes = _build_p1_4x2_ttf(dx_scale=1000, dy_scale=866)
    f1_xr = _embed_type0_cid_ttf(doc, ttf1_bytes, "Aethel4x2CID", dw=400, bbox="[-500 -1400 4000 500]")
    f_res1_xr = doc.get_new_xref()
    doc.update_object(f_res1_xr, f"<< /Font << /F1 {f1_xr} 0 R >> >>")

    geom1 = AethelDiskGeometry(dx=1.0, r_black=0.62, preset="3.5mb_rect_tile")
    fec1 = AethelFECCodec(preset="3.5mb_rect_tile")
    coded1 = fec1.encode(data_1bit_35mb)  # (4984, 11920)
    cfg1 = geom1.cfg
    g_rows1, g_cols1 = cfg1["grid_rows"], cfg1["grid_cols"]   # 61 x 82
    s_rows1, s_cols1 = cfg1["sector_rows"], cfg1["sector_cols"]  # 120 x 104
    pr0, pr1, pc0, pc1 = cfg1["pilot_r0"], cfg1["pilot_r1"], cfg1["pilot_c0"], cfg1["pilot_c1"]
    dx1, dy1 = geom1.dx, geom1.dy
    w_sec1, h_sec1 = geom1.w_sec, geom1.h_sec
    grid_w1, grid_h1 = g_cols1 * w_sec1, g_rows1 * h_sec1
    scale1 = min((page_w - 60.0) / grid_w1, (page_h - 80.0) / grid_h1)
    ox1 = (page_w - grid_w1 * scale1) * 0.5
    oy1 = (page_h - grid_h1 * scale1) * 0.5 - 8.0

    sec_to_idx1 = {sec: i for i, sec in enumerate(geom1.layout["data_sectors"])}
    data_coords1 = geom1.sector_masks["data_coords"]
    pilot_bits1 = geom1.sector_masks["pilot_bits"]
    n_dc1 = len(data_coords1)
    whiten1 = sector_whitening_mask(0, n_dc1)
    rng_sp1 = np.random.default_rng(987654321)

    w_r0 = np.array([1, 2, 4, 8], dtype=np.uint16)[None, :]
    w_r1 = np.array([16, 32, 64, 128], dtype=np.uint16)[None, :]
    dy2 = 2.0 * dy1

    blk_sz1 = 8
    p1_ops = [f"q {scale1:.7f} 0 0 {-scale1:.7f} {ox1:.2f} {page_h - oy1:.2f} cm".encode("ascii")]
    p1_res = ["<< /XObject <<"]
    k_idx1 = 0
    for br in range(0, g_rows1, blk_sz1):
        for bc in range(0, g_cols1, blk_sz1):
            r_end = min(g_rows1, br + blk_sz1)
            c_end = min(g_cols1, bc + blk_sz1)
            bo = bytearray(b"0 0 0 rg\n")
            for sr in range(br, r_end):
                for sc in range(bc, c_end):
                    if abs(sr - cfg1["center_r"]) <= 1 and abs(sc - cfg1["center_c"]) <= 1:
                        continue
                    if (sr, sc) in cfg1["star_coords"]:
                        continue
                    cell_bits = np.ones((s_rows1, s_cols1), dtype=np.uint8)
                    cell_bits[pr0:pr1, pc0:pc1] = pilot_bits1
                    stream = np.empty(n_dc1, dtype=np.uint8)
                    if (sr, sc) in sec_to_idx1:
                        s_i = sec_to_idx1[(sr, sc)]
                        stream[:fec1.ldpc.n] = coded1[s_i]
                        if n_dc1 > fec1.ldpc.n:
                            stream[fec1.ldpc.n:] = rng_sp1.integers(0, 2, size=n_dc1 - fec1.ldpc.n, dtype=np.uint8)
                    else:
                        stream[:] = rng_sp1.integers(0, 2, size=n_dc1, dtype=np.uint8)
                    cell_bits[data_coords1[:, 0], data_coords1[:, 1]] = stream ^ whiten1

                    blk = (cell_bits == 0).astype(np.uint16).reshape(s_rows1 // 2, 2, s_cols1 // 4, 4)
                    gids_be = (256 + np.sum(blk[:, 0] * w_r0, axis=2) + np.sum(blk[:, 1] * w_r1, axis=2)).astype(">u2")
                    sx, sy = (sc - bc) * w_sec1, (sr - br) * h_sec1
                    bo.extend(b"BT\n/F1 10 Tf\n")
                    bo.extend(f"1 0 0 -1 {sx:.2f} {sy:.2f} Tm (".encode("ascii"))
                    bo.extend(_escape_pdf_bytes(gids_be[0].tobytes()))
                    bo.extend(b") Tj\n")
                    for rp in range(1, s_rows1 // 2):
                        bo.extend(f"0 -{dy2:.5f} Td (".encode("ascii"))
                        bo.extend(_escape_pdf_bytes(gids_be[rp].tobytes()))
                        bo.extend(b") Tj\n")
                    bo.extend(b"ET\n")

            r_lim = r_end + (1 if r_end == g_rows1 else 0)
            c_lim = c_end + (1 if c_end == g_cols1 else 0)
            for vr in range(br, r_lim):
                for vc in range(bc, c_lim):
                    if abs(vr - (cfg1["center_r"] + 0.5)) < 1.2 and abs(vc - (cfg1["center_c"] + 0.5)) < 1.2:
                        continue
                    vx_pt, vy_pt = (vc - bc) * w_sec1, (vr - br) * h_sec1
                    for rad, val in zip(cfg1["mb_radii_dx"], [255, 0, 255, 0]):
                        bo.extend(("\n".join(_bezier_circle_ops(vx_pt, vy_pt, float(rad) * dx1, "1 1 1 rg" if val == 255 else "0 0 0 rg")) + "\n").encode("ascii"))

            bxr = doc.get_new_xref()
            bw, bh = (c_end - bc) * w_sec1, (r_end - br) * h_sec1
            doc.update_object(
                bxr,
                f"<< /Type /XObject /Subtype /Form /FormType 1 /Matrix [1 0 0 1 0 0] "
                f"/BBox [-8 -8 {bw + 8:.1f} {bh + 8:.1f}] /Resources {f_res1_xr} 0 R >>",
            )
            doc.update_stream(bxr, bytes(bo))
            p1_res.append(f"/K{k_idx1} {bxr} 0 R")
            p1_ops.append(f"q 1 0 0 1 {bc * w_sec1:.2f} {br * h_sec1:.2f} cm /K{k_idx1} Do Q".encode("ascii"))
            k_idx1 += 1

    # Add Central Vector Polar Compass + 6 Stars + Outer Frame
    cc_y, cc_x = (cfg1["center_r"] + 0.5) * h_sec1, (cfg1["center_c"] + 0.5) * w_sec1
    r_comp = 1.46 * w_sec1
    p1_extra = _bezier_circle_ops(cc_x, cc_y, 1.50 * w_sec1, "1 1 1 rg")
    for frac, val in [(1.0, 0), (0.90, 255), (0.74, 0), (0.58, 255), (0.42, 0), (0.26, 255), (0.12, 0)]:
        p1_extra.extend(_bezier_circle_ops(cc_x, cc_y, r_comp * frac, "1 1 1 rg" if val == 255 else "0 0 0 rg"))
    for w_deg, hw_deg, val in [(0.0, 11.0, 0), (105.0, 8.0, 255), (235.0, 8.0, 0)]:
        a1, a2 = np.deg2rad(w_deg - hw_deg), np.deg2rad(w_deg + hw_deg)
        p1_extra.append("1 1 1 rg" if val == 255 else "0 0 0 rg")
        p1_extra.append(
            f"{cc_x + 0.26 * r_comp * np.cos(a1):.2f} {cc_y + 0.26 * r_comp * np.sin(a1):.2f} m "
            f"{cc_x + 0.90 * r_comp * np.cos(a1):.2f} {cc_y + 0.90 * r_comp * np.sin(a1):.2f} l "
            f"{cc_x + 0.90 * r_comp * np.cos(a2):.2f} {cc_y + 0.90 * r_comp * np.sin(a2):.2f} l "
            f"{cc_x + 0.26 * r_comp * np.cos(a2):.2f} {cc_y + 0.26 * r_comp * np.sin(a2):.2f} l h f"
        )
    for st_r, st_c in cfg1["star_coords"]:
        sy, sx = (st_r + 0.5) * h_sec1, (st_c + 0.5) * w_sec1
        r_st = 0.44 * w_sec1
        p1_extra.extend(_bezier_circle_ops(sx, sy, 0.48 * w_sec1, "1 1 1 rg"))
        for fr, val in [(1.0, 0), (0.84, 255), (0.68, 0), (0.50, 255), (0.34, 0), (0.17, 255)]:
            p1_extra.extend(_bezier_circle_ops(sx, sy, r_st * fr, "1 1 1 rg" if val == 255 else "0 0 0 rg"))
    p1_extra.append(f"0 0 0 RG 12 w -24 -24 {grid_w1 + 48:.1f} {grid_h1 + 48:.1f} re S")
    p1_extra.append("Q")
    p1_ops.extend(s.encode("ascii") for s in p1_extra)
    p1_res.append(">> >>")
    c1_xr = doc.get_new_xref()
    doc.update_object(c1_xr, "<<>>")
    doc.update_stream(c1_xr, b"\n".join(p1_ops))
    doc.xref_set_key(p1.xref, "Contents", f"{c1_xr} 0 R")
    doc.xref_set_key(p1.xref, "Resources", "\n".join(p1_res))
    p1.insert_text((30, page_h - 16), f"Page 1/2 | TRUE VECTOR 1-Bit Hex Lattice (0 Raster Images) | Payload: {len(data_1bit_35mb):,} B (3.50 MB = 1,242.8x Max QR) | Infinite Zoom", fontsize=9.5, fontname="helv")

    # --------------------------------------------------------------------------
    # PAGE 2: 4-Bit 1.00 MB Spatial Type0 Bio-Glyph Pair Font (/S_k 8x8 blocks)
    # --------------------------------------------------------------------------
    p2 = doc.new_page(width=page_w, height=page_h)
    glyph_bin_01 = (net.get_glyph_bank_uint8() == 0).astype(np.uint8)  # (16, 12, 12): 1=black
    ttf2_bytes = _build_p2_pair_ttf(glyph_bin_01, unit=20)
    f2_xr = _embed_type0_cid_ttf(doc, ttf2_bytes, "MorphoPairCID", dw=2000, bbox="[0 0 480 240]")
    f_res2_xr = doc.get_new_xref()
    doc.update_object(f_res2_xr, f"<< /Font << /F2 {f2_xr} 0 R >> >>")

    fec2 = MorphoVector1MBFEC()
    coded2 = fec2.encode(data_4bit_1mb)  # (5696, 3264)
    mask2 = build_morpho_rect_mask()

    bits_4 = coded2.reshape(fec2.total_pkts, 816, 4)
    syms_raw2 = np.sum(bits_4 * (1 << np.arange(4, dtype=np.uint8))[None, None, :], axis=2).astype(np.uint8)
    data_coords2 = mask2["data_coords"]
    n_slots2 = len(data_coords2)
    wh2 = mask2["shared_whitening"]
    pilot_g2 = mask2["pilot_glyphs"]
    rng_bg2 = np.random.default_rng(20261000)

    all_sec2 = [(sr, sc) for sr in range(VEC4_ROWS) for sc in range(VEC4_COLS)]
    perm2 = np.random.default_rng(20261001).permutation(len(all_sec2))
    sec_grid_syms = np.zeros((VEC4_ROWS, VEC4_COLS, G_SEC, G_SEC), dtype=np.uint8)
    for k_i, flat_i in enumerate(perm2):
        sr, sc = all_sec2[flat_i]
        sg = rng_bg2.integers(0, 16, size=(G_SEC, G_SEC), dtype=np.uint8)
        sg[13:17, 13:17] = pilot_g2
        stream = np.empty(n_slots2, dtype=np.uint8)
        if k_i < fec2.total_pkts:
            stream[:816] = syms_raw2[k_i]
            stream[816:] = rng_bg2.integers(0, 16, size=n_slots2 - 816, dtype=np.uint8)
        else:
            stream[:] = rng_bg2.integers(0, 16, size=n_slots2, dtype=np.uint8)
        sg[data_coords2[:, 0], data_coords2[:, 1]] = stream ^ wh2
        sec_grid_syms[sr, sc] = sg

    packed2_be = (256 + ((sec_grid_syms[:, :, :, 0::2].astype(np.uint16) << 4) | sec_grid_syms[:, :, :, 1::2].astype(np.uint16))).astype(">u2")

    grid_w2, grid_h2 = VEC4_COLS * SEC_PRT_PX, VEC4_ROWS * SEC_PRT_PX
    scale2 = min((page_w - 60.0) / grid_w2, (page_h - 80.0) / grid_h2)
    ox2 = (page_w - grid_w2 * scale2) * 0.5
    oy2 = (page_h - grid_h2 * scale2) * 0.5 - 8.0
    p2_ops = [f"q {scale2:.7f} 0 0 {-scale2:.7f} {ox2:.2f} {page_h - oy2:.2f} cm".encode("ascii")]
    p2_res = ["<< /XObject <<"]
    blk_sz2 = 8
    k_idx2 = 0
    for br in range(0, VEC4_ROWS, blk_sz2):
        for bc in range(0, VEC4_COLS, blk_sz2):
            r_end = min(VEC4_ROWS, br + blk_sz2)
            c_end = min(VEC4_COLS, bc + blk_sz2)
            bo = bytearray(b"0 0 0 rg\n")
            for sr in range(br, r_end):
                for sc in range(bc, c_end):
                    sx, sy = (sc - bc) * SEC_PRT_PX, (sr - br) * SEC_PRT_PX
                    blk = packed2_be[sr, sc]
                    bo.extend(b"BT\n/F2 12 Tf\n")
                    bo.extend(f"1 0 0 -1 {sx} {sy + 12} Tm (".encode("ascii"))
                    bo.extend(_escape_pdf_bytes(blk[0].tobytes()))
                    bo.extend(b") Tj\n")
                    for rr in range(1, G_SEC):
                        bo.extend(b"0 -12 Td (")
                        bo.extend(_escape_pdf_bytes(blk[rr].tobytes()))
                        bo.extend(b") Tj\n")
                    bo.extend(b"ET\n")

            r_lim = r_end + (1 if r_end == VEC4_ROWS else 0)
            c_lim = c_end + (1 if c_end == VEC4_COLS else 0)
            for vr in range(br, r_lim):
                for vc in range(bc, c_lim):
                    vx, vy = (vc - bc) * SEC_PRT_PX, (vr - br) * SEC_PRT_PX
                    for rad, val in zip([29.5, 24.0, 14.5, 6.8], [255, 0, 255, 0]):
                        bo.extend(("\n".join(_bezier_circle_ops(vx, vy, rad, "1 1 1 rg" if val == 255 else "0 0 0 rg")) + "\n").encode("ascii"))

            bxr = doc.get_new_xref()
            bw, bh = (c_end - bc) * SEC_PRT_PX, (r_end - br) * SEC_PRT_PX
            doc.update_object(
                bxr,
                f"<< /Type /XObject /Subtype /Form /FormType 1 /Matrix [1 0 0 1 0 0] "
                f"/BBox [-35 -35 {bw + 35:.0f} {bh + 35:.0f}] /Resources {f_res2_xr} 0 R >>",
            )
            doc.update_stream(bxr, bytes(bo))
            p2_res.append(f"/S{k_idx2} {bxr} 0 R")
            p2_ops.append(f"q 1 0 0 1 {bc * SEC_PRT_PX} {br * SEC_PRT_PX} cm /S{k_idx2} Do Q".encode("ascii"))
            k_idx2 += 1

    p2_ops.append(f"0 0 0 RG 36 w -60 -60 {grid_w2 + 120:.0f} {grid_h2 + 120:.0f} re S".encode("ascii"))
    p2_ops.append(b"Q")
    p2_res.append(">> >>")
    c2_xr = doc.get_new_xref()
    doc.update_object(c2_xr, "<<>>")
    doc.update_stream(c2_xr, b"\n".join(p2_ops))
    doc.xref_set_key(p2.xref, "Contents", f"{c2_xr} 0 R")
    doc.xref_set_key(p2.xref, "Resources", "\n".join(p2_res))
    p2.insert_text((30, page_h - 16), f"Page 2/2 | TRUE VECTOR 4-Bit Neural Bio-Glyphs (0 Raster Images) | Payload: {len(data_4bit_1mb):,} B (1.00 MB = 355.1x Max QR) | Infinite Zoom", fontsize=9.5, fontname="helv")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_pdf, deflate=True, garbage=4, use_objstms=1)
    doc.close()

    # Verify ZERO raster images inside final saved PDF
    d_chk = pymupdf.open(out_pdf)
    imgs_p1 = len(d_chk[0].get_images())
    imgs_p2 = len(d_chk[1].get_images())
    d_chk.close()
    assert imgs_p1 == 0 and imgs_p2 == 0

    return {
        "pdf_path": str(out_pdf),
        "pdf_size_mb": round(out_pdf.stat().st_size / 1e6, 2),
        "build_sec": round(time.time() - t0, 2),
        "embedded_raster_images_p1": imgs_p1,
        "embedded_raster_images_p2": imgs_p2,
        "page1_scale_pt": scale1, "page1_ox": ox1, "page1_oy": oy1,
        "page1_grid_wh": [grid_w1, grid_h1], "page_wh": [page_w, page_h],
        "page2_scale_pt": scale2, "page2_ox": ox2, "page2_oy": oy2,
        "page2_grid_wh": [grid_w2, grid_h2],
    }


# ==============================================================================
# Algorithm 1: BlindVectorZoomDecoder (Arbitrary Zoom Viewport Sweep Recovery)
# ==============================================================================

def blind_zoom_recover_page1_1bit(pdf_path: Path, meta: dict, cached_dl=None) -> tuple[bytes, dict]:
    """
    Open saved Vector PDF blindly, render overlapping ~2000%-zoomed viewports from DisplayList,
    and decode self-identifying 1-bit sector packets via BlindTileScanner (Early-Stop MDS).
    """
    t0 = time.time()
    doc = None
    if cached_dl is None:
        doc = pymupdf.open(pdf_path)
        pg = doc[0]
        assert len(pg.get_images()) == 0
        dl = pg.get_displaylist()
    else:
        dl = cached_dl
    t_dl = time.time() - t0

    scale1, ox1, oy1 = meta["page1_scale_pt"], meta["page1_ox"], meta["page1_oy"]
    grid_w1, grid_h1 = meta["page1_grid_wh"]
    zoom_px_per_pt = 2.50 / scale1
    mat = pymupdf.Matrix(zoom_px_per_pt, zoom_px_per_pt)

    scanner = BlindTileScanner(dx=2.50, r_black=0.62, preset="3.5mb_rect_tile", hexcnn_net=None)
    fec1 = scanner.codec
    collected: dict[int, bytes] = {}

    # 6 x 8 overlapping zoomed viewports (~10.2 x 10.2 sectors each = ideal FFT + 2D-DFE tile size)
    n_ty, n_tx = 6, 8
    step_y = grid_h1 * scale1 / n_ty
    step_x = grid_w1 * scale1 / n_tx
    pad_y, pad_x = step_y * 0.16, step_x * 0.16

    tiles_scanned = 0
    for tr in range(n_ty):
        for tc in range(n_tx):
            x0 = max(5.0, ox1 + tc * step_x - pad_x)
            x1 = min(meta["page_wh"][0] - 5.0, ox1 + (tc + 1) * step_x + pad_x)
            y0 = max(5.0, oy1 + tr * step_y - pad_y)
            y1 = min(meta["page_wh"][1] - 25.0, oy1 + (tr + 1) * step_y + pad_y)
            pix = dl.get_pixmap(matrix=mat, clip=pymupdf.Rect(x0, y0, x1, y1), colorspace=pymupdf.csGRAY)
            cam_u8 = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            tiles_scanned += 1
            rep = scanner.scan_tile(cam_u8, collected, n_workers=8)
            min_str = min(sum(1 for k in collected if (k % fec1.num_stripes) == s) for s in range(fec1.num_stripes))
            print(f"  [Alg1-Zoom 1-Bit Tile {tiles_scanned:02d}] zoom={zoom_px_per_pt*100:.0f}% | {pix.width}x{pix.height} | "
                  f"+crc={rep['crc_passed_in_tile']} (+new={rep['new_unique_pkts']}) | unique={len(collected)}/{fec1.total_pkts} | min_stripe={min_str}/{fec1.k_out}", flush=True)
            if min_str >= fec1.k_out:
                break
        if min(sum(1 for k in collected if (k % fec1.num_stripes) == s) for s in range(fec1.num_stripes)) >= fec1.k_out:
            break

    rec_bytes, _ = scanner.reconstruct_from_bag(collected)
    if doc is not None:
        doc.close()
    return rec_bytes, {
        "displaylist_sec": round(t_dl, 2),
        "tiles_scanned": tiles_scanned,
        "unique_packets": len(collected),
        "total_packets": fec1.total_pkts,
        "total_sec": round(time.time() - t0, 2),
    }


def blind_zoom_recover_page2_4bit(pdf_path: Path, meta: dict, net: MorphoGlyphNet, jit_dec, cached_dl=None) -> tuple[bytes, dict]:
    """
    Open saved Vector PDF blindly, render overlapping ~1430%-zoomed viewports from DisplayList,
    and decode self-identifying 4-bit neural bio-glyphs (Early-Stop MDS).
    """
    t0 = time.time()
    doc = None
    if cached_dl is None:
        doc = pymupdf.open(pdf_path)
        pg = doc[1]
        assert len(pg.get_images()) == 0
        dl = pg.get_displaylist()
    else:
        dl = cached_dl
    t_dl = time.time() - t0

    scale2, ox2, oy2 = meta["page2_scale_pt"], meta["page2_ox"], meta["page2_oy"]
    grid_w2, grid_h2 = meta["page2_grid_wh"]
    zoom_px_per_pt = 0.50 / scale2  # Exact 6 px / glyph (CAM_SZ = 6)!
    mat = pymupdf.Matrix(zoom_px_per_pt, zoom_px_per_pt)

    fec2 = MorphoVector1MBFEC()
    mask2 = build_morpho_rect_mask()
    collected: dict[int, bytes] = {}

    n_ty, n_tx = 7, 9
    step_y = grid_h2 * scale2 / n_ty
    step_x = grid_w2 * scale2 / n_tx
    pad_y, pad_x = step_y * 0.16, step_x * 0.16

    tiles_scanned = 0
    for tr in range(n_ty):
        for tc in range(n_tx):
            x0 = max(5.0, ox2 + tc * step_x - pad_x)
            x1 = min(meta["page_wh"][0] - 5.0, ox2 + (tc + 1) * step_x + pad_x)
            y0 = max(5.0, oy2 + tr * step_y - pad_y)
            y1 = min(meta["page_wh"][1] - 25.0, oy2 + (tr + 1) * step_y + pad_y)
            pix = dl.get_pixmap(matrix=mat, clip=pymupdf.Rect(x0, y0, x1, y1), colorspace=pymupdf.csGRAY)
            cam_u8 = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
            tiles_scanned += 1
            rep = _extract_packets_4bit_tile(cam_u8, net, fec2, mask2, jit_dec, collected)
            min_str = min(sum(1 for k in collected if (k % fec2.num_stripes) == s) for s in range(fec2.num_stripes))
            print(f"  [Alg1-Zoom 4-Bit Tile {tiles_scanned:02d}] zoom={zoom_px_per_pt*100:.0f}% | {pix.width}x{pix.height} | "
                  f"+crc={rep['crc_ok']} (+add={rep['added']}, pilot={rep['pilot_acc']}) | unique={len(collected)}/{fec2.total_pkts} | min_stripe={min_str}/{fec2.k_out} ({rep['sec']}s)", flush=True)
            if min_str >= fec2.k_out:
                break
        if min(sum(1 for k in collected if (k % fec2.num_stripes) == s) for s in range(fec2.num_stripes)) >= fec2.k_out:
            break

    pkts = np.zeros((fec2.total_pkts, VEC4_PAYLOAD_BYTES), dtype=np.uint8)
    val = np.zeros(fec2.total_pkts, dtype=bool)
    for pid, pl in collected.items():
        pkts[pid] = np.frombuffer(pl, dtype=np.uint8)
        val[pid] = True
    out = np.zeros((fec2.total_data_pkts, VEC4_PAYLOAD_BYTES), dtype=np.uint8)
    for s in range(fec2.num_stripes):
        out[s::fec2.num_stripes] = fec2.mds.decode_stripe(pkts[s::fec2.num_stripes], val[s::fec2.num_stripes])
    if doc is not None:
        doc.close()
    return out.tobytes(), {
        "displaylist_sec": round(t_dl, 2),
        "tiles_scanned": tiles_scanned,
        "unique_packets": len(collected),
        "total_packets": fec2.total_pkts,
        "total_sec": round(time.time() - t0, 2),
    }


# ==============================================================================
# Algorithm 2: DirectVectorGeometryDecoder (Parallel Stream Geometry Decode)
# ==============================================================================

def direct_vector_geometry_recover(pdf_path: Path, net: MorphoGlyphNet | None = None) -> tuple[bytes, bytes, dict]:
    """
    Recover BOTH 3.50 MB (1-Bit) and 1.00 MB (4-Bit) directly from embedded TrueType `glyf`
    vector contours + spatial /K_k & /S_k XObject text streams across CPU workers -> parallel
    QC-IRA-LDPC BP + CRC-32 + GF(2^8) Cauchy MDS (0 bit errors).
    """
    t0 = time.time()
    doc = pymupdf.open(pdf_path)

    # ---- Page 1: Parse Embedded Type0 TTF Outlines + Spatial /K_k Streams ----
    p1 = doc[0]
    geom1 = AethelDiskGeometry(dx=1.0, r_black=0.62, preset="3.5mb_rect_tile")
    fec1 = AethelFECCodec(preset="3.5mb_rect_tile")
    data_coords1 = geom1.sector_masks["data_coords"]
    pilot_bits1 = geom1.sector_masks["pilot_bits"]
    n_dc1 = len(data_coords1)
    whiten1 = sector_whitening_mask(0, n_dc1)[:fec1.ldpc.n]
    pr0, pr1, pc0, pc1 = geom1.cfg["pilot_r0"], geom1.cfg["pilot_r1"], geom1.cfg["pilot_c0"], geom1.cfg["pilot_c1"]
    s_rows1, s_cols1 = geom1.cfg["sector_rows"], geom1.cfg["sector_cols"]

    c1_stream = p1.read_contents()
    res1_str = doc.xref_get_key(p1.xref, "Resources")[1]
    k_to_xr = {k: int(xr) for k, xr in re.findall(r"/(K\d+)\s+(\d+)\s+0\s+R", res1_str)}

    ttf1_bytes = _extract_embedded_ttf_from_xobj(doc, k_to_xr["K0"], "F1")
    pts1 = np.array(
        [[c * 1000 + (500 if rr else 0), -rr * 866] for rr in range(2) for c in range(4)],
        dtype=np.int32,
    )
    bm1_map = _extract_gid_samples_from_ttf(ttf1_bytes, list(range(256, 512)), pts1)
    gid_to_4x2_01 = np.zeros((512, 2, 4), dtype=np.uint8)
    for gid, bits in bm1_map.items():
        gid_to_4x2_01[gid] = bits.reshape(2, 4)

    p1_parse_args = []
    for _, _, k_name in _BLK_DO_RE.findall(c1_stream):
        kn = k_name.decode()
        if kn not in k_to_xr:
            continue
        p1_parse_args.append((
            doc.xref_stream(k_to_xr[kn]),
            s_rows1, s_cols1, pr0, pr1, pc0, pc1, pilot_bits1, data_coords1, whiten1, gid_to_4x2_01,
        ))

    llrs1 = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for chunk_llrs in ex.map(_p1_parse_block_worker, p1_parse_args):
            llrs1.extend(chunk_llrs)
    llr_mat1 = np.stack(llrs1, axis=0)
    hard1 = fec1.ldpc.decode_llr_parallel(llr_mat1, batch_size=64, max_iter=12, n_workers=8)
    print(f"  [Alg2 Page 1] Decoded {len(llr_mat1)} sectors in {time.time() - t0:.2f}s", flush=True)

    f_bytes1 = np.packbits(hard1[:, :fec1.frame_bits], axis=1)
    spkts1 = np.zeros((fec1.num_stripes, fec1.n_out, fec1.payload_bytes_per_pkt), dtype=np.uint8)
    sval1 = np.zeros((fec1.num_stripes, fec1.n_out), dtype=bool)
    for row in f_bytes1:
        raw = row.tobytes()
        pid = struct.unpack(">H", raw[:2])[0]
        if pid < fec1.total_pkts and struct.unpack(">I", raw[-4:])[0] == (zlib.crc32(raw[:-4]) & 0xFFFFFFFF):
            s = pid % fec1.num_stripes
            j = pid // fec1.num_stripes
            spkts1[s, j] = np.frombuffer(raw[2:-4], dtype=np.uint8)
            sval1[s, j] = True
    out1 = np.zeros((fec1.total_data_pkts, fec1.payload_bytes_per_pkt), dtype=np.uint8)
    for s in range(fec1.num_stripes):
        out1[s::fec1.num_stripes] = fec1.mds.decode_stripe(spkts1[s], sval1[s])
    rec_1bit = out1.tobytes()

    # ---- Page 2: Parse Embedded Type0 TTF Contours + Spatial /S_k Streams ----
    t_p2 = time.time()
    p2 = doc[1]
    if net is None:
        ckpt_path = Path(__file__).resolve().parents[2] / "weights" / "morpho_weights_16ary.pt"
        net = MorphoGlyphNet(n_bits=4, cam_sz=CAM_SZ, p_scale=P_SCALE)
        net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        net.eval()
    glyph_lut = {(net.get_glyph_bank_uint8()[g] == 0).astype(np.uint8).tobytes(): g for g in range(16)}

    fec2 = MorphoVector1MBFEC()
    mask2 = build_morpho_rect_mask()
    data_coords2 = mask2["data_coords"][:816]
    wh2 = mask2["shared_whitening"][:816]
    pilot_g2 = mask2["pilot_glyphs"]
    c2_stream = p2.read_contents()
    res2_str = doc.xref_get_key(p2.xref, "Resources")[1]
    s_to_xr = {k: int(xr) for k, xr in re.findall(r"/(S\d+)\s+(\d+)\s+0\s+R", res2_str)}

    ttf2_bytes = _extract_embedded_ttf_from_xobj(doc, s_to_xr["S0"], "F2")
    pts2 = np.array(
        [[c * 20 + 10, (11 - rr) * 20 + 10] for rr in range(12) for c in range(24)],
        dtype=np.int32,
    )
    bm2_map = _extract_gid_samples_from_ttf(ttf2_bytes, list(range(256, 512)), pts2)
    gid_to_pair = np.full((512, 2), 255, dtype=np.uint8)
    for gid, flat_px in bm2_map.items():
        pair_2d = flat_px.reshape(12, 24)
        gid_to_pair[gid, 0] = glyph_lut.get(pair_2d[:, :12].tobytes(), 255)
        gid_to_pair[gid, 1] = glyph_lut.get(pair_2d[:, 12:].tobytes(), 255)

    p2_parse_args = []
    for _, _, s_name in _BLK_DO_RE.findall(c2_stream):
        sn = s_name.decode()
        if sn not in s_to_xr:
            continue
        p2_parse_args.append((
            doc.xref_stream(s_to_xr[sn]),
            gid_to_pair, pilot_g2, data_coords2, wh2,
        ))

    llrs2 = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for chunk_llrs in ex.map(_p2_parse_block_worker, p2_parse_args):
            llrs2.extend(chunk_llrs)
    llr_mat2 = np.stack(llrs2, axis=0)
    hard2 = fec2.ldpc.decode_llr_parallel(llr_mat2, batch_size=64, max_iter=12, n_workers=8)
    print(f"  [Alg2 Page 2] Decoded {len(llr_mat2)} sectors in {time.time() - t_p2:.2f}s", flush=True)

    f_bytes2 = np.packbits(hard2, axis=1)
    pkts2 = np.zeros((fec2.total_pkts, VEC4_PAYLOAD_BYTES), dtype=np.uint8)
    val2 = np.zeros(fec2.total_pkts, dtype=bool)
    for row in f_bytes2:
        rb = row.tobytes()
        pid, tag = struct.unpack(">HH", rb[:4])
        if tag == VEC4_MAGIC_TAG and pid < fec2.total_pkts and struct.unpack(">I", rb[-4:])[0] == (zlib.crc32(rb[:-4]) & 0xFFFFFFFF):
            pkts2[pid] = np.frombuffer(rb[4:4 + VEC4_PAYLOAD_BYTES], dtype=np.uint8)
            val2[pid] = True
    out2 = np.zeros((fec2.total_data_pkts, VEC4_PAYLOAD_BYTES), dtype=np.uint8)
    for s in range(fec2.num_stripes):
        out2[s::fec2.num_stripes] = fec2.mds.decode_stripe(pkts2[s::fec2.num_stripes], val2[s::fec2.num_stripes])
    rec_4bit = out2.tobytes()
    doc.close()

    return rec_1bit, rec_4bit, {
        "page1_crc_passed": int(np.sum(sval1)),
        "page1_total_pkts": fec1.total_pkts,
        "page2_crc_passed": int(np.sum(val2)),
        "page2_total_pkts": fec2.total_pkts,
        "total_sec": round(time.time() - t0, 2),
    }


def render_infinite_zoom_proof(pdf_path: Path, meta: dict, out_fig: Path, cached_dls=None):
    """Render 100% Full -> 600%/800% Zoom -> 4800% Microscopic Vector Zoom proving ZERO pixelation!"""
    doc = None
    if cached_dls is None:
        doc = pymupdf.open(pdf_path)
        dl1, dl2 = doc[0].get_displaylist(), doc[1].get_displaylist()
    else:
        dl1, dl2 = cached_dls

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2), dpi=145)
    fig.patch.set_facecolor("#0f1117")

    m_full = pymupdf.Matrix(1.0, 1.0)
    z1_full = dl1.get_pixmap(matrix=m_full, colorspace=pymupdf.csGRAY)
    c1x, c1y = meta["page_wh"][0] * 0.5, meta["page_wh"][1] * 0.5
    z1_mid = dl1.get_pixmap(matrix=pymupdf.Matrix(6.0, 6.0), clip=pymupdf.Rect(c1x - 45, c1y - 36, c1x + 45, c1y + 36), colorspace=pymupdf.csGRAY)
    vx1 = meta["page1_ox"] + 25 * 104.0 * meta["page1_scale_pt"]
    vy1 = meta["page1_oy"] + 15 * 120.0 * (np.sqrt(3.0) / 2.0) * meta["page1_scale_pt"]
    z1_micro = dl1.get_pixmap(matrix=pymupdf.Matrix(48.0, 48.0), clip=pymupdf.Rect(vx1 - 4.5, vy1 - 4.5, vx1 + 4.5, vy1 + 4.5), colorspace=pymupdf.csGRAY)

    z2_full = dl2.get_pixmap(matrix=m_full, colorspace=pymupdf.csGRAY)
    vx2 = meta["page2_ox"] + 25 * SEC_PRT_PX * meta["page2_scale_pt"]
    vy2 = meta["page2_oy"] + 18 * SEC_PRT_PX * meta["page2_scale_pt"]
    z2_mid = dl2.get_pixmap(matrix=pymupdf.Matrix(8.0, 8.0), clip=pymupdf.Rect(vx2 - 28, vy2 - 24, vx2 + 28, vy2 + 24), colorspace=pymupdf.csGRAY)
    z2_micro = dl2.get_pixmap(matrix=pymupdf.Matrix(48.0, 48.0), clip=pymupdf.Rect(vx2 - 4.5, vy2 - 4.5, vx2 + 4.5, vy2 + 4.5), colorspace=pymupdf.csGRAY)

    panels = [
        (axes[0, 0], z1_full,  "Page 1: 1-Bit True Vector (3.50 MB = 1,243x QR)\n0 Raster Images | 61x82 Spatial Type0 Font Grid"),
        (axes[0, 1], z1_mid,   "Page 1 @ 600% Zoom (Polar Compass + Sectors)\nZero JPEG/Raster Blur — Crisp Vector Arcs"),
        (axes[0, 2], z1_micro, "Page 1 @ 4800% Microscopic Zoom\nCrisp Vector Staggered Cells + Bezier Bullseye!"),
        (axes[1, 0], z2_full,  "Page 2: 4-Bit True Vector (1.00 MB = 355x QR)\n0 Raster Images | 68x84 Spatial Type0 Bio-Glyphs"),
        (axes[1, 1], z2_mid,   "Page 2 @ 800% Zoom (Bio-Glyphs + Eyespots)\nStepless Vector Precision Across All 5,696 Pkts"),
        (axes[1, 2], z2_micro, "Page 2 @ 4800% Microscopic Zoom\nRazor-Sharp Vector Bio-Glyph Contours + Bezier Ring!"),
    ]
    for ax, px, title in panels:
        arr = np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width)
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, color="#f8fafc", fontsize=9.2, fontweight="bold")
        ax.axis("off")

    fig.suptitle(
        f"Infinite-Zoom True Vector PDF ({meta['pdf_size_mb']} MB, 0 Bitmap Images): 3.50 MB 1-Bit + 1.00 MB 4-Bit (4.50 MB Total)",
        color="#f8fafc", fontsize=11.6, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_fig, facecolor=fig.get_facecolor(), dpi=145)
    plt.close(fig)
    if doc is not None:
        doc.close()


def main():
    repo_root = Path(__file__).resolve().parents[2]
    fig_dir = repo_root / "figures"
    results_dir = repo_root / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = repo_root / "weights" / "morpho_weights_16ary.pt"
    net = MorphoGlyphNet(n_bits=4, cam_sz=CAM_SZ, p_scale=P_SCALE)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    net.eval()
    jit_dec = prepare_fast_jit_decoder(net)

    n1 = int(3.5 * 1024 * 1024)  # 3,670,016 B = 3.50 MB exact (1,242.8x Max QR)
    n2 = 1 * 1024 * 1024         # 1,048,576 B = 1.00 MB exact (355.1x Max QR)
    data1 = np.random.default_rng(20263500).bytes(n1)
    data2 = np.random.default_rng(20261000).bytes(n2)
    sha1 = hashlib.sha256(data1).hexdigest()
    sha2 = hashlib.sha256(data2).hexdigest()

    pdf_path = fig_dir / "bio_optical_vector_max.pdf"

    print(f"=== [1/4] Building True Infinite-Zoom Vector PDF ({n1:,}B 1-Bit + {n2:,}B 4-Bit) ===", flush=True)
    meta = build_infinite_vector_pdf(pdf_path, data1, data2, net)
    print(f"Built Vector PDF: {meta['pdf_size_mb']} MB in {meta['build_sec']}s | images=({meta['embedded_raster_images_p1']}, {meta['embedded_raster_images_p2']})", flush=True)

    print("\n=== [2/4] Benchmarking Page Open (150 DPI) + Building DisplayLists + 4800% Proof ===", flush=True)
    doc_dl = pymupdf.open(pdf_path)
    t_o1 = time.time()
    _ = doc_dl[0].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    open1_sec = round(time.time() - t_o1, 2)
    t_o2 = time.time()
    _ = doc_dl[1].get_pixmap(dpi=150, colorspace=pymupdf.csGRAY)
    open2_sec = round(time.time() - t_o2, 2)
    meta["page1_open_150dpi_sec"] = open1_sec
    meta["page2_open_150dpi_sec"] = open2_sec
    print(f"Viewer 150 DPI Open Times: Page 1 (3.50 MB) = {open1_sec}s | Page 2 (1.00 MB) = {open2_sec}s", flush=True)

    t_dlc = time.time()
    dl1, dl2 = doc_dl[0].get_displaylist(), doc_dl[1].get_displaylist()
    dl_build_sec = round(time.time() - t_dlc, 2)
    print(f"Cached Page 1 & Page 2 DisplayLists in {dl_build_sec}s", flush=True)
    out_fig = fig_dir / "vector_pdf_zoom_proof.png"
    render_infinite_zoom_proof(pdf_path, meta, out_fig, cached_dls=(dl1, dl2))
    print(f"Saved Zoom Proof: {out_fig}", flush=True)

    print("\n=== [3/4] Algorithm 2: Parallel Direct Vector Geometry Recovery ===", flush=True)
    d_r1, d_r2, d_rep = direct_vector_geometry_recover(pdf_path, net=net)
    err_d1 = int(np.sum(np.unpackbits(np.frombuffer(data1, np.uint8) ^ np.frombuffer(d_r1, np.uint8))))
    err_d2 = int(np.sum(np.unpackbits(np.frombuffer(data2, np.uint8) ^ np.frombuffer(d_r2, np.uint8))))
    assert hashlib.sha256(d_r1).hexdigest() == sha1 and err_d1 == 0
    assert hashlib.sha256(d_r2).hexdigest() == sha2 and err_d2 == 0
    print(f"[Alg2 PASS] 1-Bit CRC={d_rep['page1_crc_passed']}/{d_rep['page1_total_pkts']} (0 err) | "
          f"4-Bit CRC={d_rep['page2_crc_passed']}/{d_rep['page2_total_pkts']} (0 err) | {d_rep['total_sec']}s", flush=True)

    print("\n=== [4/4] Algorithm 1: Blind High-Zoom Viewport Sweep Recovery (Zero Stream Access) ===", flush=True)
    z_r1, z_rep1 = blind_zoom_recover_page1_1bit(pdf_path, meta, cached_dl=dl1)
    z_rep1["displaylist_sec"] = dl_build_sec
    err_z1 = int(np.sum(np.unpackbits(np.frombuffer(data1, np.uint8) ^ np.frombuffer(z_r1, np.uint8))))
    assert hashlib.sha256(z_r1).hexdigest() == sha1 and err_z1 == 0
    print(f"[Alg1 Page 1 PASS] 3.50 MB 1-Bit Recovered! {z_rep1} | bit_errors={err_z1}/{n1*8:,}", flush=True)

    z_r2, z_rep2 = blind_zoom_recover_page2_4bit(pdf_path, meta, net, jit_dec, cached_dl=dl2)
    z_rep2["displaylist_sec"] = dl_build_sec
    err_z2 = int(np.sum(np.unpackbits(np.frombuffer(data2, np.uint8) ^ np.frombuffer(z_r2, np.uint8))))
    assert hashlib.sha256(z_r2).hexdigest() == sha2 and err_z2 == 0
    print(f"[Alg1 Page 2 PASS] 1.00 MB 4-Bit Recovered! {z_rep2} | bit_errors={err_z2}/{n2*8:,}", flush=True)
    doc_dl.close()

    summary = {
        "system": "Infinite-Zoom True Vector PDF (1-Bit 3.50 MB + 4-Bit 1.00 MB = 4.50 MB Total)",
        "pdf_meta": meta,
        "page1_1bit": {"payload_bytes": n1, "payload_mb": 3.50, "qr_x": round(n1 / 2953.0, 1), "sha256": sha1},
        "page2_4bit": {"payload_bytes": n2, "payload_mb": 1.00, "qr_x": round(n2 / 2953.0, 1), "sha256": sha2},
        "algorithm_1_blind_zoom_recovery": {"page1_1bit": z_rep1, "page2_4bit": z_rep2, "bit_errors_p1": err_z1, "bit_errors_p2": err_z2},
        "algorithm_2_direct_vector_geometry_recovery": {**d_rep, "bit_errors_p1": err_d1, "bit_errors_p2": err_d2},
    }
    out_json = results_dir / "vector_pdf_verified.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL VERIFIED 0 BIT ERRORS! Saved: {out_json}", flush=True)


if __name__ == "__main__":
    main()
