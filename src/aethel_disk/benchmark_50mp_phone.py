"""
Optical Reality Check for Modern 48 MP / 50 MP (6,120 x 8,160) High-Res Phone Modes:
Account for Quad-Bayer diffraction/demosaicing PSF (sigma_50mp ~ 1.85 - 2.30 px in unbinned pixels)
and printer DPI ceilings (600 DPI office A4 ~ 250 KB vs 2400 DPI book press).
"""

import io
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import torch

SRC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT / "aethel_disk"))

from fec_codec import QCIRALDPC
from hexcnn_codec import train_or_load_hexcnn, extract_checkerboard_samples
from benchmark_methods import _render_hex_grid_np


# 50 MP (6,120 x 8,160) has 4.16x total pixels of 12 MP (3,000 x 4,000).
# Reference: 100.00 KB at dx_12mp = 2.1875 px -> 416.2 KB at dx_50mp = 2.1875 px.
def est_50mp_kb(dx_50mp: float) -> float:
    return round(100.0 * (8160.0 / 4000.0) * (6120.0 / 3000.0) * ((2.1875 / dx_50mp) ** 2), 1)


def eval_50mp_point(hexcnn, dx_50mp: float, blur_50mp: float, ink_bleed: float, ldpc: QCIRALDPC, seed: int = 50) -> dict:
    rng = np.random.default_rng(seed)
    R, C, margin = 42, 42, 4
    n_patches = 6
    dy_c = dx_50mp * np.sqrt(3.0) / 2.0
    pad_c = 8.0
    iy, ix = np.mgrid[0:2 * R, 0:2 * C].astype(np.float32)
    y_nom = pad_c + (iy * 0.5) * dy_c
    x_nom = pad_c + (ix * 0.5) * dx_50mp

    # Notice HexResCNN operates cleanly when normalized dot pitch on its input corresponds to ~dx=2.55 px,
    # Wait: HexResCNN was trained on canonical 2x grid directly from camera coordinates regardless of dx_cam!
    # We rectify directly onto the canonical 2x checkerboard grid from the 50 MP sensor image!
    p_scale = 2
    rects = []
    tgts = []
    for _ in range(n_patches):
        bits = rng.integers(0, 2, size=(R, C), dtype=np.uint8)
        tgts.append(bits)
        canvas, _, _ = _render_hex_grid_np(bits, dx_cam=dx_50mp, p_scale=p_scale, mode="1bit", r_black=0.62)
        min_nb = np.minimum.reduce([
            canvas, np.roll(canvas, 1, 0), np.roll(canvas, -1, 0),
            np.roll(canvas, 1, 1), np.roll(canvas, -1, 1),
        ])
        x = (1.0 - ink_bleed) * canvas + ink_bleed * min_nb
        # Physical Quad-Bayer PSF blur across 50 MP unbinned pixels
        x = gaussian_filter(x, sigma=blur_50mp * p_scale, mode="reflect")

        Hm, Wm = canvas.shape
        Hc, Wc = Hm // p_scale, Wm // p_scale
        ang = float(rng.uniform(-0.14, 0.14))
        sc_y, sc_x = float(rng.uniform(0.93, 1.08)), float(rng.uniform(0.93, 1.08))
        sh = float(rng.uniform(-0.03, 0.03))
        ca, sa = np.cos(ang), np.sin(ang)

        yc_g, xc_g = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
        dc_y, dc_x = yc_g - Hc * 0.5, xc_g - Wc * 0.5
        u_m = (dc_x / sc_x + sh * dc_y) * ca + (dc_y / sc_y) * sa
        v_m = -(dc_x / sc_x + sh * dc_y) * sa + (dc_y / sc_y) * ca
        cam = map_coordinates(x, [Hm * 0.5 + v_m * p_scale, Wm * 0.5 + u_m * p_scale], order=1, mode="nearest")

        # Realistic 50 MP small-pixel sensor shot noise (~0.032) + shadow + JPEG Q=90
        illum = float(rng.uniform(0.35, 0.90))
        s_ang = float(rng.uniform(0, 6.28))
        step = np.where((dc_y * np.sin(s_ang) + dc_x * np.cos(s_ang)) > 5.0, 0.52, 1.0).astype(np.float32)
        cam = np.clip(0.06 + illum * step * cam + 0.030 * rng.standard_normal(cam.shape).astype(np.float32), 0.0, 1.0)

        buf = io.BytesIO()
        Image.fromarray(np.round(cam * 255.0).astype(np.uint8)).convert("RGB").save(buf, format="JPEG", quality=90)
        buf.seek(0)
        cam_jpg = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0

        jy, jx = float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14))
        dy_n, dx_n = (y_nom + jy) - Hc * 0.5, (x_nom + jx) - Wc * 0.5
        up, vp = dx_n * ca - dy_n * sa, dx_n * sa + dy_n * ca
        rect = map_coordinates(cam_jpg, [sc_y * vp + Hc * 0.5, sc_x * (up - sh * (vp * sc_y)) + Wc * 0.5], order=3, mode="nearest").astype(np.float32)
        rects.append(rect)

    with torch.no_grad():
        log_in = extract_checkerboard_samples(hexcnn(torch.from_numpy(np.stack(rects)[:, None])), margin_cells=margin)[:, 0].numpy()

    all_llr = (-log_in).reshape(-1)
    all_bit = np.stack([t[margin:R - margin, margin:C - margin] for t in tgts]).reshape(-1)
    raw_ber = float(np.mean((all_llr < 0).astype(np.uint8) != all_bit))

    rng_cw = np.random.default_rng(5050)
    fail_bits = 0
    trials = 4
    n_c = ldpc.n
    for t in range(trials):
        msg = rng_cw.integers(0, 2, size=(1, ldpc.k), dtype=np.uint8)
        cw = ldpc.encode_bits(msg)[0]
        idx = (np.arange(n_c) + t * 223) % len(all_llr)
        sl, st = all_llr[idx], all_bit[idx]
        cw_llr = (np.abs(sl) * np.where((sl < 0).astype(np.uint8) == st, 1.0, -1.0) * np.where(cw == 0, 1.0, -1.0)).astype(np.float32)
        dec = ldpc.decode_llr_batch(cw_llr[None], max_iter=30)
        fail_bits += int(np.sum(dec[0] != msg[0]))
    return {"raw_ber": round(raw_ber, 4), "ldpc_ber": round(fail_bits / (trials * ldpc.k), 4)}


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    hexcnn = train_or_load_hexcnn(repo_root / "weights" / "aethel_hexcnn_dx255.pt")
    ldpc = QCIRALDPC(k_b=130, m_b=76, z=32, col_w=3, seed=42)

    print("\n=== 50 MP (6,120 x 8,160) Single-Shot Phone High-Res Mode Optical Benchmark ===", flush=True)
    rows = []
    for dx_50 in [4.20, 3.60, 3.20, 2.85, 2.55]:
        kb = est_50mp_kb(dx_50)
        # Daytime Quad-Bayer sharpness (~1.85 px) vs Typical indoor/demosaicing softness (~2.15 px)
        day_r = eval_50mp_point(hexcnn, dx_50, blur_50mp=1.85, ink_bleed=0.35, ldpc=ldpc, seed=100 + int(dx_50 * 10))
        ind_r = eval_50mp_point(hexcnn, dx_50, blur_50mp=2.15, ink_bleed=0.35, ldpc=ldpc, seed=200 + int(dx_50 * 10))
        row = {"dx_50mp": dx_50, "est_50mp_rect_kb": kb, "daylight_b185": day_r, "indoor_b215": ind_r}
        rows.append(row)
        print(
            f"  dx_50mp={dx_50:.2f} (~{kb:5.1f} KB) | Daylight(b=1.85)={day_r['raw_ber']:.4f}/{day_r['ldpc_ber']:.4f} | "
            f"Indoor/QB(b=2.15)={ind_r['raw_ber']:.4f}/{ind_r['ldpc_ber']:.4f}",
            flush=True,
        )

    (results_dir / "phone_50mp_benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
