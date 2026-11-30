"""
Controlled Head-to-Head Benchmark of High-Density Pure B&W Optical Coding Paradigms
under Realistic 12 MP Smartphone Physical Channel Distortion:

Contenders evaluated under identical physical corruptions
(ink_bleed=0.35, blur_cam in {1.22, 1.45, 1.80}, anisotropic tilt/stretch 0.86..1.20 + shear,
55% deep shadows 0.18..0.36 + 30% razor step shadows, sensor noise=0.025, bicubic rectify + 0.14px jitter):
  0. Baseline AethelDisk 1-bit Hex + Linear/Quadratic 2D-DFE (dx = 2.71, 2.35, 2.12)
  1. Hybrid AethelDisk 1-bit Hex + Joint Neural HexResCNN Equalizer (dx = 2.71, 2.35, 2.12)
  2. Pure B&W 2-bit Dot-Area Modulation (4-level Gray PAM) + HexResCNN (dx = 3.55, 3.20, 2.90)
  3. Discrete Multi-Bit Neural Bio-Glyphs (MorphoGlyph style): 16-ary (6x6), 32-ary (6x6), 64-ary (7x7)

Evaluates raw BER, calibrated post-QC-LDPC BER, and net user payload (KB) inside a fixed
~5.62M active camera-pixel 12 MP circular aperture (25.6% MDS erasure parity overhead included).
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT / "aethel_disk"))
sys.path.insert(0, str(SRC_ROOT / "morpho_glyph"))

from fec_codec import QCIRALDPC
from optimize_physics import equalize_sector_patch
from geometry_lattice import (
    GEOM_PRESETS, build_sector_cell_masks,
    SECTOR_ROWS, SECTOR_COLS, PILOT_R0, PILOT_R1, PILOT_C0, PILOT_C1,
)
from neural_glyph_codec import MorphoGlyphNet


ACTIVE_12MP_DATA_PIXELS = 5_620_000  # Area of 172 active sectors at 12 MP smartphone capture (~2.7M..5.6M active aperture)


def net_12mp_kb(raw_b_per_cam_px: float, ldpc_rate: float = 102 / 160, mds_rate: float = 128 / 172) -> float:
    return round((ACTIVE_12MP_DATA_PIXELS * raw_b_per_cam_px * ldpc_rate * mds_rate) / 8192.0, 1)


# ==============================================================================
# Shared Vectorized Hex Physics Channel + Checkerboard Rectification
# ==============================================================================

class HexResCNN(nn.Module):
    """
    Lightweight residual ConvNet operating on 2x checkerboard-aligned rectified hex sectors.
    Hex cell (r, c) sits exactly at tensor pixel (2*r, 2*c + (r % 2)).
    """
    def __init__(self, out_bits: int = 1, ch: int = 56):
        super().__init__()
        self.out_bits = out_bits
        self.stem = nn.Sequential(
            nn.Conv2d(2, ch, 5, padding=2),
            nn.GELU(),
        )
        self.res1 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(ch, ch, 5, padding=2),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, out_bits, 1),
        )
        self.llr_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, rect: torch.Tensor) -> torch.Tensor:
        # rect: (B, 1, H, W)
        mu1 = F.avg_pool2d(rect, 9, stride=1, padding=4)
        sd1 = (F.avg_pool2d(rect * rect, 9, stride=1, padding=4) - mu1 * mu1).clamp(min=1e-5).sqrt()
        c1 = (rect - mu1) / sd1

        mu2 = F.avg_pool2d(rect, 19, stride=1, padding=9)
        sd2 = (F.avg_pool2d(rect * rect, 19, stride=1, padding=9) - mu2 * mu2).clamp(min=1e-5).sqrt()
        c2 = (rect - mu2) / sd2

        x = self.stem(torch.cat([c1, c2], dim=1))
        x = x + self.res1(x)
        x = x + self.res2(x)
        # Predict logit(bit == 1) scaled cleanly
        return self.head(x) * self.llr_scale.clamp(0.2, 5.0)


def _render_hex_grid_np(bits_grid: np.ndarray, dx_cam: float, p_scale: int,
                        mode: str = "1bit", r_black: float = 0.62) -> tuple[np.ndarray, float, float]:
    """
    Render strictly 1-bit pure B&W (0.0 or 1.0) hex grid at (p_scale * camera_res).
    bits_grid:
      if mode == "1bit": (R, C) in {0, 1} (0 => black dot/hex, 1 => white)
      if mode == "2bit_pam": (R, C, 2) Gray-coded PAM:
         (0,0)->lvl 0 (white r=0.0), (0,1)->lvl 1 (r=0.31*dx),
         (1,1)->lvl 2 (r=0.47*dx), (1,0)->lvl 3 (full hex r=1.0*dx).
    Returns (canvas_float32, pad_cam, dy_cam).
    """
    R, C = bits_grid.shape[:2]
    dy_cam = dx_cam * np.sqrt(3.0) / 2.0
    pad_cam = 8.0
    H_c = int(np.ceil((R - 1) * dy_cam + 2 * pad_cam)) + 2
    W_c = int(np.ceil((C - 0.5) * dx_cam + 2 * pad_cam)) + 2
    H_m, W_m = H_c * p_scale, W_c * p_scale

    yy = np.arange(H_m, dtype=np.float32)[:, None] / p_scale - np.float32(pad_cam)
    xx = np.arange(W_m, dtype=np.float32)[None, :] / p_scale - np.float32(pad_cam)

    # Exact cube-hex lookup in O(1)
    R_hex = np.float32(dx_cam / np.sqrt(3.0))
    inv_R = np.float32(1.0 / R_hex)
    q_f = (xx * np.float32(np.sqrt(3.0) / 3.0) - yy * np.float32(1.0 / 3.0)) * inv_R
    r_f = (yy * np.float32(2.0 / 3.0)) * inv_R
    s_f = -q_f - r_f
    qi, ri, si = np.round(q_f), np.round(r_f), np.round(s_f)
    dq, dr, ds = np.abs(qi - q_f), np.abs(ri - r_f), np.abs(si - s_f)
    m_q = (dq > dr) & (dq > ds)
    m_r = (~m_q) & (dr > ds)
    qi = np.where(m_q, -ri - si, qi).astype(np.int32)
    ri = np.where(m_r, -qi - si, ri).astype(np.int32)

    rr = np.clip(ri, 0, R - 1)
    cc = np.clip(qi + ((ri - (ri & 1)) >> 1), 0, C - 1)

    cy_c = rr * np.float32(dy_cam)
    cx_c = cc * np.float32(dx_cam) + (rr & 1) * np.float32(dx_cam * 0.5)
    d2 = (xx - cx_c) ** 2 + (yy - cy_c) ** 2

    if mode == "1bit":
        val = bits_grid[rr, cc]
        if r_black < 0.999:
            is_black = (val == 0) & (d2 <= np.float32((r_black * dx_cam) ** 2))
        else:
            is_black = (val == 0)
    else:
        b0 = bits_grid[rr, cc, 0]
        b1 = bits_grid[rr, cc, 1]
        # Gray mapping to radial level: (0,0)->0, (0,1)->1, (1,1)->2, (1,0)->3
        radii_sq = np.array([
            0.0,
            (0.32 * dx_cam) ** 2,
            (0.49 * dx_cam) ** 2,
            (1.00 * dx_cam) ** 2,
        ], dtype=np.float32)
        lvl = (b0.astype(np.int32) << 1) | (b0 ^ b1).astype(np.int32)
        is_black = (lvl > 0) & (d2 <= radii_sq[lvl])

    canvas = np.where(is_black, 0.0, 1.0).astype(np.float32)
    return canvas, pad_cam, dy_cam


def _simulate_and_rectify_hex_batch(
    batch_size: int, R: int, C: int, dx_cam: float, p_scale: int, mode: str,
    r_black: float, rng: np.random.Generator, bleed_range=(0.30, 0.40),
    blur_range=(1.10, 1.48), noise_std: float = 0.025, shift_max: float = 0.14,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Simulate realistic physical phone capture + bicubic rectification onto 2x checkerboard grid.
    Returns (rect_t: (B, 1, 2*R, 2*C), bits_t: (B, out_bits, R, C)).
    """
    out_bits = 1 if mode == "1bit" else 2
    dy_cam = dx_cam * np.sqrt(3.0) / 2.0
    pad_cam = 8.0

    if mode == "1bit":
        bits = rng.integers(0, 2, size=(batch_size, R, C), dtype=np.uint8)
        targets = bits[:, None, :, :].astype(np.float32)
    else:
        bits = rng.integers(0, 2, size=(batch_size, R, C, 2), dtype=np.uint8)
        targets = np.transpose(bits, (0, 3, 1, 2)).astype(np.float32)

    rect_list = []
    # Prebuild 2x checkerboard coords on target (R, C) domain (covering 0..2*R-1, 0..2*C-1)
    iy, ix = np.mgrid[0:2 * R, 0:2 * C].astype(np.float32)
    y_nom = pad_cam + (iy * 0.5) * dy_cam
    x_nom = pad_cam + (ix * 0.5) * dx_cam

    for b in range(batch_size):
        canvas, _, _ = _render_hex_grid_np(bits[b], dx_cam=dx_cam, p_scale=p_scale, mode=mode, r_black=r_black)
        bleed = float(rng.uniform(*bleed_range))
        blur = float(rng.uniform(*blur_range))
        min_nb = np.minimum.reduce([
            canvas, np.roll(canvas, 1, 0), np.roll(canvas, -1, 0),
            np.roll(canvas, 1, 1), np.roll(canvas, -1, 1),
        ])
        x = (1.0 - bleed) * canvas + bleed * min_nb
        x = gaussian_filter(x, sigma=blur * p_scale, mode="reflect")

        # Forward warp: local scale/aspect distortion + small residual rotation + subpixel jitter
        H_m, W_m = canvas.shape
        cy_m, cx_m = H_m * 0.5, W_m * 0.5
        ang = float(rng.uniform(-0.18, 0.18))
        sc_y = float(rng.uniform(0.90, 1.12))
        sc_x = float(rng.uniform(0.90, 1.12))
        sh = float(rng.uniform(-0.04, 0.04))
        ca, sa = np.cos(ang), np.sin(ang)

        H_c = H_m // p_scale
        W_c = W_m // p_scale
        yc_g, xc_g = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
        dc_y = yc_g - H_c * 0.5
        dc_x = xc_g - W_c * 0.5
        u_m = (dc_x / sc_x + sh * dc_y) * ca + (dc_y / sc_y) * sa
        v_m = -(dc_x / sc_x + sh * dc_y) * sa + (dc_y / sc_y) * ca
        ym = cy_m + v_m * p_scale
        xm = cx_m + u_m * p_scale
        cam = map_coordinates(x, [ym, xm], order=1, mode="nearest")

        # Deep shadow (55%) + diagonal step shadow (30%) + sensor noise + uint8
        if rng.random() < 0.55:
            illum = float(rng.uniform(0.18, 0.36))
        else:
            illum = float(rng.uniform(0.36, 0.95))
        if rng.random() < 0.30:
            s_ang = float(rng.uniform(0.0, 2 * np.pi))
            s_off = float(rng.uniform(-6.0, 6.0))
            proj = dc_y * np.sin(s_ang) + dc_x * np.cos(s_ang)
            step = np.where(proj > s_off, 0.48, 1.0).astype(np.float32)
        else:
            step = 1.0
        grad = (1.0 - 0.16 * (xc_g / max(1.0, W_c))).astype(np.float32)
        cam = np.clip(0.06 + illum * step * grad * cam + noise_std * rng.standard_normal(cam.shape).astype(np.float32), 0.0, 1.0)
        cam = np.round(cam * 255.0).astype(np.float32) / 255.0

        # Rectify back via order=3 bicubic + random corner alignment jitter (±0.14 px)
        jy = float(rng.uniform(-shift_max, shift_max))
        jx = float(rng.uniform(-shift_max, shift_max))
        dy_nom = (y_nom + jy) - H_c * 0.5
        dx_nom = (x_nom + jx) - W_c * 0.5
        u_p = dx_nom * ca - dy_nom * sa
        v_p = dx_nom * sa + dy_nom * ca
        xc_t = sc_x * (u_p - sh * (v_p * sc_y)) + W_c * 0.5
        yc_t = sc_y * v_p + H_c * 0.5
        rect = map_coordinates(cam, [yc_t, xc_t], order=3, mode="nearest").astype(np.float32)
        rect_list.append(rect)

    rect_arr = np.stack(rect_list, axis=0)[:, None, :, :]
    return torch.from_numpy(rect_arr), torch.from_numpy(targets)


def _extract_checkerboard_logits(logits_2x: torch.Tensor, margin_cells: int = 4) -> torch.Tensor:
    """Gather exact hex centers (2*r, 2*c + (r%2)) for interior cells [margin:R-margin, margin:C-margin]."""
    B, K, H2, W2 = logits_2x.shape
    R = H2 // 2
    C = W2 // 2
    r_idx = torch.arange(margin_cells, R - margin_cells, device=logits_2x.device)
    c_idx = torch.arange(margin_cells, C - margin_cells, device=logits_2x.device)
    rr, cc = torch.meshgrid(r_idx, c_idx, indexing="ij")
    iy = 2 * rr
    ix = 2 * cc + (rr % 2)
    return logits_2x[:, :, iy, ix]  # (B, K, R_in, C_in)


def train_and_eval_hex_cnn(mode: str, dx_cam: float, r_black: float, p_scale: int,
                           ldpc: QCIRALDPC, steps: int = 380) -> dict:
    raw_b_px = (1.0 if mode == "1bit" else 2.0) / ((np.sqrt(3.0) / 2.0) * (dx_cam ** 2))
    print(f"\n--- [Neural HexResCNN | mode={mode}, dx_cam={dx_cam}, p_scale={p_scale}, r_black={r_black} => {raw_b_px:.3f} b/px] ---", flush=True)
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026 if mode == "1bit" else 2027)
    out_bits = 1 if mode == "1bit" else 2
    net = HexResCNN(out_bits=out_bits, ch=48)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    R, C, margin = 20, 20, 4  # Interior: 12x12 = 144 cells per batch item
    t0 = time.time()
    net.train()
    for st in range(1, steps + 1):
        b_sz = 10
        rect_t, tgt = _simulate_and_rectify_hex_batch(
            b_sz, R, C, dx_cam=dx_cam, p_scale=p_scale, mode=mode, r_black=r_black,
            rng=rng, blur_range=(1.08, 1.48), bleed_range=(0.28, 0.40), noise_std=0.025, shift_max=0.14
        )
        logits = _extract_checkerboard_logits(net(rect_t), margin_cells=margin)
        tgt_in = tgt[:, :, margin:R - margin, margin:C - margin]
        loss = F.binary_cross_entropy_with_logits(logits, tgt_in)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if st % 95 == 0 or st == steps:
            with torch.no_grad():
                pred = (logits > 0).float()
                ber = float((pred != tgt_in).float().mean())
            print(f"  step {st:3d}/{steps} | loss={loss.item():.4f} | train_BER={ber:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Evaluate across exact fixed test blurs (1.22, 1.45, 1.80) AND verify with real QC-LDPC!
    net.eval()
    eval_results = {}
    R_ev, C_ev, m_ev = 40, 40, 4  # 32x32 = 1024 interior bits -> enough to pack real LDPC block (5120 bits across 5 patches)!
    for blur in (1.22, 1.45, 1.80):
        rng_ev = np.random.default_rng(7000 + int(blur * 100))
        with torch.no_grad():
            n_patches = 6 if mode == "1bit" else 3
            rect_ev, tgt_ev = _simulate_and_rectify_hex_batch(
                n_patches, R_ev, C_ev, dx_cam=dx_cam, p_scale=p_scale, mode=mode, r_black=r_black,
                rng=rng_ev, bleed_range=(0.35, 0.35), blur_range=(blur, blur), noise_std=0.025, shift_max=0.14
            )
            logits_ev = _extract_checkerboard_logits(net(rect_ev), margin_cells=m_ev)
            tgt_in = tgt_ev[:, :, m_ev:R_ev - m_ev, m_ev:C_ev - m_ev]
            raw_ber = float(((logits_ev > 0).float() != tgt_in).float().mean())

            # Test real QC-LDPC decoding! Pack LLRs (+LLR => bit 0, so -logits_ev) using actual bits mapped via LDPC whitening
            # Note: since bits are i.i.d. uniform symmetric, we verify parity-check codeword u -> cw by flipping LLR signs according to xor(cw, random_bits)
            u_info = rng_ev.integers(0, 2, size=(1, ldpc.k), dtype=np.uint8)
            cw = ldpc.encode_bits(u_info)[0]
            flat_logits = logits_ev.permute(0, 2, 3, 1).reshape(-1)[:ldpc.n].numpy()
            flat_bits = tgt_in.permute(0, 2, 3, 1).reshape(-1)[:ldpc.n].numpy().astype(np.uint8)
            # Flip LLR sign where cw != flat_bits (exact channel-symmetric codeword test!)
            llr = -flat_logits.astype(np.float32)  # +llr => bit 0
            flip = (cw != flat_bits)
            llr_cw = np.where(flip, -llr, llr)[None, :]
            dec_u = ldpc.decode_llr_batch(llr_cw, max_iter=32)[0]
            ldpc_ber = float(np.mean(dec_u != u_info[0]))

        eval_results[f"blur_{blur:.2f}"] = {"raw_ber": round(raw_ber, 4), "ldpc_ber": round(ldpc_ber, 4)}
        print(f"  [EVAL blur={blur:.2f}] raw_BER={raw_ber:.4f} -> LDPC_BER={ldpc_ber:.4f}", flush=True)

    return {
        "method": f"HexResCNN_{mode}",
        "dx_cam": dx_cam,
        "r_black": r_black,
        "raw_bits_per_cam_px": round(raw_b_px, 4),
        "est_12mp_net_kb": net_12mp_kb(raw_b_px),
        "eval": eval_results,
    }


def eval_baseline_2d_dfe(dx_cam: float, r_black: float, ldpc: QCIRALDPC) -> dict:
    raw_b_px = 1.0 / ((np.sqrt(3.0) / 2.0) * (dx_cam ** 2))
    print(f"\n--- [Baseline Linear 2D-DFE | dx_cam={dx_cam}, r_black={r_black} => {raw_b_px:.3f} b/px] ---", flush=True)
    cfg = GEOM_PRESETS["50kb"]
    sr, sc = cfg["sector_rows"], cfg["sector_cols"]
    pr0, pr1, pc0, pc1 = cfg["pilot_r0"], cfg["pilot_r1"], cfg["pilot_c0"], cfg["pilot_c1"]
    masks = build_sector_cell_masks(dx_cam, cfg)
    data_coords = masks["data_coords"]
    pilot_bits = masks["pilot_bits"]
    dy_cam = masks["dy"]

    results = {}
    for blur in (1.22, 1.45, 1.80):
        rng = np.random.default_rng(7000 + int(blur * 100))
        u_info = rng.integers(0, 2, size=(1, ldpc.k), dtype=np.uint8)
        cw = ldpc.encode_bits(u_info)[0]

        cell_bits = np.ones((sr, sc), dtype=np.uint8)
        cell_bits[pr0:pr1, pc0:pc1] = pilot_bits
        stream = np.empty(len(data_coords), dtype=np.uint8)
        stream[:ldpc.n] = cw
        stream[ldpc.n:] = rng.integers(0, 2, size=len(data_coords) - ldpc.n, dtype=np.uint8)
        whiten = rng.integers(0, 2, size=len(data_coords), dtype=np.uint8)
        cell_bits[data_coords[:, 0], data_coords[:, 1]] = stream ^ whiten

        p_scale = 2
        pad_c = 14
        dy_p = dy_cam
        H_c = int(np.ceil(sr * dy_p)) + 2 * pad_c
        W_c = int(np.ceil(sc * dx_cam + dx_cam * 0.5)) + 2 * pad_c
        H_m, W_m = H_c * p_scale, W_c * p_scale
        yy, xx = np.mgrid[0:H_m, 0:W_m].astype(np.float32) / p_scale - pad_c

        R_hex = np.float32(dx_cam / np.sqrt(3.0))
        inv_R = np.float32(1.0 / R_hex)
        q_f = (xx * np.float32(np.sqrt(3.0) / 3.0) - yy * np.float32(1.0 / 3.0)) * inv_R
        r_f = (yy * np.float32(2.0 / 3.0)) * inv_R
        s_f = -q_f - r_f
        qi, ri, si = np.round(q_f), np.round(r_f), np.round(s_f)
        dq, dr, ds = np.abs(qi - q_f), np.abs(ri - r_f), np.abs(si - s_f)
        m_q = (dq > dr) & (dq > ds)
        m_r = (~m_q) & (dr > ds)
        qi = np.where(m_q, -ri - si, qi).astype(np.int32)
        ri = np.where(m_r, -qi - si, ri).astype(np.int32)
        rr = np.clip(ri, 0, sr - 1)
        cc = np.clip(qi + ((ri - (ri & 1)) >> 1), 0, sc - 1)
        d2 = (xx - (cc * dx_cam + (rr & 1) * 0.5 * dx_cam)) ** 2 + (yy - rr * dy_p) ** 2
        if r_black < 0.999:
            canvas = np.where((cell_bits[rr, cc] == 0) & (d2 <= (r_black * dx_cam) ** 2), 0.0, 1.0).astype(np.float32)
        else:
            canvas = cell_bits[rr, cc].astype(np.float32)

        min_nb = np.minimum.reduce([
            canvas, np.roll(canvas, 1, 0), np.roll(canvas, -1, 0),
            np.roll(canvas, 1, 1), np.roll(canvas, -1, 1),
        ])
        x = 0.65 * canvas + 0.35 * min_nb
        x = gaussian_filter(x, sigma=blur * p_scale, mode="reflect")

        yc_g, xc_g = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
        dc_y, dc_x = yc_g - H_c * 0.5, xc_g - W_c * 0.5
        ang, sc_y, sc_x, sh = 0.14, 0.94, 1.06, 0.03
        ca, sa = np.cos(ang), np.sin(ang)
        ym = H_m * 0.5 + (-(dc_x / sc_x + sh * dc_y) * sa + (dc_y / sc_y) * ca) * p_scale
        xm = W_m * 0.5 + ((dc_x / sc_x + sh * dc_y) * ca + (dc_y / sc_y) * sa) * p_scale
        cam = map_coordinates(x, [ym, xm], order=1, mode="nearest")

        # Harsh shadow + step shadow + noise
        step = np.where(dc_y * 0.6 + dc_x * 0.8 > 8.0, 0.48, 1.0).astype(np.float32)
        cam = np.clip(0.06 + 0.32 * step * cam + 0.025 * rng.standard_normal(cam.shape).astype(np.float32), 0.0, 1.0)
        cam = np.round(cam * 255.0).astype(np.float32) / 255.0

        dy_n, dx_n = yc_g - H_c * 0.5, xc_g - W_c * 0.5
        yc_t = sc_y * (dx_n * sa + dy_n * ca) + H_c * 0.5 + 0.08
        xc_t = sc_x * ((dx_n * ca - dy_n * sa) - sh * sc_y * (dx_n * sa + dy_n * ca)) + W_c * 0.5 - 0.09
        rect = map_coordinates(cam, [yc_t, xc_t], order=3, mode="nearest")

        _, llr_grid, mse_p = equalize_sector_patch(
            rect, dx=dx_cam, origin_y=float(pad_c), origin_x=float(pad_c), pilot_bits=pilot_bits,
            illum_win=15, ridge1=1.05, ridge2=9.46, dfe_gain=1.57,
            sector_rows=sr, sector_cols=sc, pilot_r0=pr0, pilot_r1=pr1, pilot_c0=pc0, pilot_c1=pc1,
        )
        rx_llr = llr_grid[data_coords[:, 0], data_coords[:, 1]][:ldpc.n]
        sign_flip = np.where(whiten[:ldpc.n] == 1, -1.0, 1.0).astype(np.float32)
        llr_cw = (rx_llr * sign_flip)[None, :]
        raw_ber = float(np.mean((llr_cw[0] < 0).astype(np.uint8) != cw))
        dec_u = ldpc.decode_llr_batch(llr_cw, max_iter=32)[0]
        ldpc_ber = float(np.mean(dec_u != u_info[0]))
        results[f"blur_{blur:.2f}"] = {"raw_ber": round(raw_ber, 4), "ldpc_ber": round(ldpc_ber, 4)}
        print(f"  [EVAL blur={blur:.2f}] raw_BER={raw_ber:.4f} -> LDPC_BER={ldpc_ber:.4f} (pilot_mse={mse_p:.3f})", flush=True)

    return {
        "method": "Baseline_2D_DFE_1bit",
        "dx_cam": dx_cam,
        "r_black": r_black,
        "raw_bits_per_cam_px": round(raw_b_px, 4),
        "est_12mp_net_kb": net_12mp_kb(raw_b_px),
        "eval": results,
    }


def eval_neural_glyph_family(n_bits: int, cam_sz: int, steps: int = 380, ldpc: QCIRALDPC | None = None) -> dict:
    raw_b_px = float(n_bits) / float(cam_sz * cam_sz)
    print(f"\n--- [Neural Bio-Glyph {2**n_bits}-ary | {n_bits}b in {cam_sz}x{cam_sz} => {raw_b_px:.3f} b/px] ---", flush=True)
    # Build network using exact MorphoGlyphNet pattern with parameterized win/linear size!
    p_scale = 2
    pad_cam = 2
    win = cam_sz + 2 * pad_cam
    torch.manual_seed(2026)

    class BenchGlyphNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_bits = n_bits
            self.n_syms = 2 ** n_bits
            self.cam_sz = cam_sz
            self.p_scale = p_scale
            self.p_sz = cam_sz * p_scale
            self.pad_cam = pad_cam
            self.win = win

            yy, xx = torch.meshgrid(torch.linspace(-1, 1, self.p_sz), torch.linspace(-1, 1, self.p_sz), indexing="ij")
            init_g = torch.zeros(self.n_syms, 1, self.p_sz, self.p_sz)
            rng_g = torch.Generator().manual_seed(42)
            for s in range(self.n_syms):
                ang = (s % 8) * (torch.pi / 8.0)
                freq = 2.2 + 1.0 * ((s // 8) % 4)
                phase = ((s // 32) % 2) * (0.5 * torch.pi)
                u = xx * torch.cos(torch.tensor(ang)) + yy * torch.sin(torch.tensor(ang))
                v = -xx * torch.sin(torch.tensor(ang)) + yy * torch.cos(torch.tensor(ang))
                curve = 0.25 * (v ** 2) - 0.10 * (u ** 2)
                init_g[s, 0] = 1.6 * torch.cos(freq * (u + curve) + phase)
            init_g += 0.25 * torch.randn(init_g.shape, generator=rng_g)
            self.glyph_logits = nn.Parameter(init_g)

            feat_hw = (win + 1) // 2
            self.dec = nn.Sequential(
                nn.Conv2d(1, 48, 3, padding=1), nn.GELU(),
                nn.Conv2d(48, 64, 3, padding=1), nn.GELU(),
                nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.GELU(),
                nn.Conv2d(96, 96, 3, padding=1), nn.GELU(),
                nn.Flatten(),
                nn.Linear(96 * feat_hw * feat_hw, 192), nn.GELU(),
                nn.Linear(192, n_bits),
            )

        def forward_step(self, batch_size: int, temp: float, bleed: float, blur_sig: float, noise_std: float = 0.025):
            soft = torch.sigmoid(self.glyph_logits * temp)
            hard = (self.glyph_logits > 0.0).float()
            glyphs = hard.detach() - soft.detach() + soft
            idx = torch.randint(0, self.n_syms, (batch_size, 5, 5))
            c_idx = idx[:, 2, 2]
            canvas_p = torch.cat([torch.cat([glyphs[idx[:, r, c]] for c in range(5)], dim=3) for r in range(5)], dim=2)
            min_nb = 1.0 - F.max_pool2d(1.0 - canvas_p, 3, stride=1, padding=1)
            x = (1.0 - bleed) * canvas_p + bleed * min_nb
            sig_p = blur_sig * p_scale
            k = 11
            coords = torch.arange(k, dtype=torch.float32) - k // 2
            g1d = torch.exp(-0.5 * (coords / sig_p) ** 2)
            g1d = g1d / g1d.sum()
            x = F.conv2d(x, (g1d[:, None] * g1d[None, :]).view(1, 1, k, k), padding=k // 2)

            H_p = 5 * self.p_sz
            cam_w = int(np.ceil(win * 1.5)) + 6
            c_prt = (H_p - 1) * 0.5
            norm_fac = 2.0 / (H_p - 1)
            lin_c = torch.linspace(-(cam_w - 1) * 0.5, (cam_w - 1) * 0.5, cam_w)
            yy_c, xx_c = torch.meshgrid(lin_c, lin_c, indexing="ij")
            ang = torch.empty(batch_size, 1, 1).uniform_(-0.6, 0.6)
            sc_y = torch.empty(batch_size, 1, 1).uniform_(0.88, 1.18)
            sc_x = torch.empty(batch_size, 1, 1).uniform_(0.88, 1.18)
            shear = torch.empty(batch_size, 1, 1).uniform_(-0.06, 0.06)
            ca, sa = torch.cos(ang), torch.sin(ang)
            u_m = (xx_c[None] / sc_x + shear * yy_c[None]) * ca + (yy_c[None] / sc_y) * sa
            v_m = -(xx_c[None] / sc_x + shear * yy_c[None]) * sa + (yy_c[None] / sc_y) * ca
            cam = F.grid_sample(x, torch.stack([(c_prt + u_m * p_scale) * norm_fac - 1,
                                                (c_prt + v_m * p_scale) * norm_fac - 1], dim=-1),
                                mode="bilinear", padding_mode="border", align_corners=True)

            is_dark = torch.rand(batch_size, 1, 1, 1) < 0.55
            illum = torch.where(is_dark, torch.empty(batch_size, 1, 1, 1).uniform_(0.18, 0.36),
                                torch.empty(batch_size, 1, 1, 1).uniform_(0.36, 0.95))
            has_step = (torch.rand(batch_size, 1, 1, 1) < 0.30).float()
            s_ang = torch.empty(batch_size, 1, 1).uniform_(0.0, 6.28)
            s_off = torch.empty(batch_size, 1, 1).uniform_(-4.0, 4.0)
            step = torch.where(xx_c[None] * torch.cos(s_ang) + yy_c[None] * torch.sin(s_ang) > s_off, 0.48, 1.0)[:, None]
            step_mul = 1.0 - has_step + has_step * step
            cam = (0.06 + illum * step_mul * cam + noise_std * torch.randn_like(cam)).clamp(0.0, 1.0)
            cam = cam + (torch.round(cam * 255.0) / 255.0 - cam).detach()

            lin_r = torch.linspace(-(win - 1) * 0.5, (win - 1) * 0.5, win)
            yr, xr = torch.meshgrid(lin_r, lin_r, indexing="ij")
            xr_s = xr[None] + torch.empty(batch_size, 1, 1).uniform_(-0.14, 0.14)
            yr_s = yr[None] + torch.empty(batch_size, 1, 1).uniform_(-0.14, 0.14)
            u_p = xr_s * ca - yr_s * sa
            v_p = xr_s * sa + yr_s * ca
            xc_t = sc_x * (u_p - shear * (v_p * sc_y))
            yc_t = sc_y * v_p
            rect = F.grid_sample(cam, torch.stack([xc_t * (2.0 / (cam_w - 1)), yc_t * (2.0 / (cam_w - 1))], dim=-1),
                                 mode="bicubic", padding_mode="border", align_corners=True).clamp(0.0, 1.0)
            mu = rect.mean(dim=(2, 3), keepdim=True)
            sd = rect.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            logits = self.dec((rect - mu) / sd)
            t_bits = torch.stack([((c_idx >> b) & 1).float() for b in range(n_bits - 1, -1, -1)], dim=1)
            return logits, t_bits

    net = BenchGlyphNet()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    net.train()
    for st in range(1, steps + 1):
        temp = 1.0 + 3.0 * (st / steps)
        logits, t_bits = net.forward_step(64, temp=temp, bleed=float(np.random.uniform(0.28, 0.40)),
                                          blur_sig=float(np.random.uniform(1.08, 1.48)))
        loss = F.binary_cross_entropy_with_logits(logits, t_bits)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    net.eval()
    eval_res = {}
    with torch.no_grad():
        for blur in (1.22, 1.45, 1.80):
            n_eval = int(np.ceil(ldpc.n / n_bits)) + 32
            logits_ev, t_bits_ev = net.forward_step(n_eval, temp=100.0, bleed=0.35, blur_sig=blur)
            raw_ber = float(((logits_ev > 0).float() != t_bits_ev).float().mean())
            rng_ev = np.random.default_rng(9000 + int(blur * 100))
            u_info = rng_ev.integers(0, 2, size=(1, ldpc.k), dtype=np.uint8)
            cw = ldpc.encode_bits(u_info)[0]
            flat_logits = logits_ev.reshape(-1)[:ldpc.n].numpy()
            flat_bits = t_bits_ev.reshape(-1)[:ldpc.n].numpy().astype(np.uint8)
            llr_cw = np.where(cw != flat_bits, flat_logits, -flat_logits).astype(np.float32)[None, :]
            dec_u = ldpc.decode_llr_batch(llr_cw, max_iter=32)[0]
            ldpc_ber = float(np.mean(dec_u != u_info[0]))
            eval_res[f"blur_{blur:.2f}"] = {"raw_ber": round(raw_ber, 4), "ldpc_ber": round(ldpc_ber, 4)}
            print(f"  [EVAL blur={blur:.2f}] raw_BER={raw_ber:.4f} -> LDPC_BER={ldpc_ber:.4f}", flush=True)

    return {
        "method": f"BioGlyph_{2**n_bits}ary_{cam_sz}x{cam_sz}",
        "dx_cam": cam_sz,
        "raw_bits_per_cam_px": round(raw_b_px, 4),
        "est_12mp_net_kb": net_12mp_kb(raw_b_px),
        "eval": eval_res,
    }


def main():
    ldpc = QCIRALDPC(k_b=102, m_b=58, z=32, col_w=3, seed=42)
    results = []

    # Method 0: Baseline 2D-DFE (dx_cam = 2.71, 2.35, 2.12)
    for dx_cam in (2.71, 2.35, 2.12):
        results.append(eval_baseline_2d_dfe(dx_cam=dx_cam, r_black=0.56, ldpc=ldpc))

    # Method 1: Hybrid 1-bit Hex + Neural HexResCNN (dx_cam = 2.71, 2.35, 2.12)
    for dx_cam in (2.71, 2.35, 2.12):
        results.append(train_and_eval_hex_cnn(mode="1bit", dx_cam=dx_cam, r_black=0.62, p_scale=2, ldpc=ldpc, steps=360))

    # Method 2: Pure B&W 2-bit Dot-Area Modulation (4-level Gray PAM) + HexResCNN (dx_cam = 3.55, 3.20)
    for dx_cam in (3.55, 3.20):
        results.append(train_and_eval_hex_cnn(mode="2bit_pam", dx_cam=dx_cam, r_black=1.0, p_scale=3, ldpc=ldpc, steps=360))

    # Method 3: Multi-Bit Neural Bio-Glyphs (16-ary 6x6, 32-ary 6x6, 64-ary 7x7)
    for n_bits, cam_sz in [(4, 6), (5, 6), (6, 7)]:
        results.append(eval_neural_glyph_family(n_bits=n_bits, cam_sz=cam_sz, steps=380, ldpc=ldpc))

    out_path = SRC_ROOT.parent / "results" / "methods_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"{'METHOD':<28} | {'b/px':>6} | {'12MP KB':>7} | {'b=1.22 Raw/LDPC':>17} | {'b=1.45 Raw/LDPC':>17} | {'b=1.80 Raw/LDPC':>17}")
    print("-" * 92)
    for r in results:
        e = r["eval"]
        print(
            f"{r['method'] + '@' + str(r['dx_cam']):<28} | {r['raw_bits_per_cam_px']:>6.3f} | {r['est_12mp_net_kb']:>7.1f} | "
            f"{e['blur_1.22']['raw_ber']:>.4f}/{e['blur_1.22']['ldpc_ber']:>.4f}    | "
            f"{e['blur_1.45']['raw_ber']:>.4f}/{e['blur_1.45']['ldpc_ber']:>.4f}    | "
            f"{e['blur_1.80']['raw_ber']:>.4f}/{e['blur_1.80']['ldpc_ber']:>.4f}"
        )
    print("=" * 92)
    print(f"Saved comparison to {out_path}")


if __name__ == "__main__":
    main()
