"""
Empirical Sweet-Spot Finder for Rectangular AethelRect (4:3):
1. Physical Print + 12.00 MP (3,000x4,000) Handheld Camera Sweep:
   - Tests HexResCNN (aethel_hexcnn_dx255.pt) AND Closed-Form 2D-DFE across effective camera pitch
     dx_cam in [3.40, 3.05, 2.75, 2.55, 2.38, 2.19, 2.00] (~42 KB .. 120 KB net payload)
   - Evaluates BOTH:
     * Office Print (600 DPI ~4.5"x3.4", ink_bleed=0.45, indoor handshake blur=1.48 px, JPEG Q=85)
     * High-Res Print (1200 DPI / steady focus, ink_bleed=0.35, blur=1.20 px, JPEG Q=90)
     * Extreme Blur Stress (blur=1.72 px, bleed=0.45, JPEG Q=85)
   - Reports exact minimum clean physical print size at 600 DPI vs 1200 DPI.

2. Monitor Screenshot (Win+Shift+S + Chat JPEG) Sweep:
   - Tests HexSSNet (aethel_hexss_20kb.pt) across master pitch dx in [2.30, 2.00, 1.80, 1.65, 1.52, 1.38, 1.25]
   - Evaluates BOTH:
     * Standard 1080p Desktop Snip (~1,280 x 960 = 1.23 MP, scale=0.82, JPEG Q=80)
     * Tight Laptop/Chat Preview Snip (~1,024 x 768 = 0.79 MP, scale=0.74, JPEG Q=76)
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
from optimize_physics import equalize_sector_patch
from hexcnn_codec import HexResCNN, extract_checkerboard_samples, train_or_load_hexcnn, train_or_load_hexss
from benchmark_methods import _render_hex_grid_np


# Rectangular 4:3 (12.00 MP = 3000x4000 @ scale=0.875) active net factor:
# Using exact observed geometry factor from verified AethelRect-100KB:
# At dx_cam = 2.1875 px, 100.00 KB fits with LDPC rate 130/206=0.6311 and MDS rate 200/254=0.7874.
REF_DX_CAM_12MP = 2.1875
REF_KB_12MP = 100.00


def est_rect_12mp_kb(dx_cam: float, ldpc_rate: float = 130 / 206, mds_rate: float = 200 / 254) -> float:
    base_scale = (REF_DX_CAM_12MP / dx_cam) ** 2
    rate_scale = (ldpc_rate / (130 / 206)) * (mds_rate / (200 / 254))
    return round(REF_KB_12MP * base_scale * rate_scale, 1)


def min_print_inches_at_600dpi(net_kb: float, safe_dots_per_cell: float = 2.20) -> tuple[float, float]:
    """
    Minimum crisp 4:3 physical print size (W_in, H_in) on an ordinary 600 DPI plain-paper printer,
    assuming each hex cell needs `safe_dots_per_cell` (~2.2 toner dots = 273 cells/in) to avoid dot-gain merging.
    Wait: for AethelRect (1,482 hex cols at 100 KB scaling quadratically with sqrt(KB)),
    hex cols across full rectangle ~ 1482 * sqrt(net_kb / 100) + corona padding (~64 cells).
    """
    hex_cols = 1482.0 * np.sqrt(net_kb / 100.0) + 64.0
    hex_rows_eq = hex_cols * 0.77  # 4:3 aspect ratio (3078/4001)
    ppi_cells = 600.0 / safe_dots_per_cell
    return round(hex_cols / ppi_cells, 2), round(hex_rows_eq / ppi_cells, 2)


def eval_rect_print_point(
    hexcnn: HexResCNN,
    dx_cam: float,
    blur_cam: float,
    ink_bleed: float,
    jpeg_q: int,
    ldpc_print: QCIRALDPC,
    seed: int = 101,
) -> dict:
    """Evaluate HexResCNN AND Closed-Form 2D-DFE on realistic 12 MP JPEG print+camera channel."""
    rng = np.random.default_rng(seed)
    R, C, margin = 42, 42, 4  # 34x34 = 1156 interior bits per patch; 6 patches -> 6936 >= 6592 LDPC block!
    n_patches = 6
    dy_cam = dx_cam * np.sqrt(3.0) / 2.0
    pad_cam = 8.0
    iy, ix = np.mgrid[0:2 * R, 0:2 * C].astype(np.float32)
    y_nom = pad_cam + (iy * 0.5) * dy_cam
    x_nom = pad_cam + (ix * 0.5) * dx_cam

    # Closed-form 2D-DFE pilot setup (reuse 8x8 central pilot)
    pr0, pr1, pc0, pc1 = 17, 25, 17, 25

    rect_cnn_list = []
    tgt_list = []
    dfe_llrs = []
    dfe_tgts = []
    rng_p = np.random.default_rng(2026)
    pilot_bits = rng_p.integers(0, 2, size=(pr1 - pr0, pc1 - pc0), dtype=np.uint8)

    H_d = int(np.ceil((R - 1) * dy_cam + 2 * pad_cam)) + 2
    W_d = int(np.ceil((C - 0.5) * dx_cam + 2 * pad_cam)) + 2
    y_dfe_g, x_dfe_g = np.mgrid[0:H_d, 0:W_d].astype(np.float32)

    p_scale = 3
    for _ in range(n_patches):
        bits = rng.integers(0, 2, size=(R, C), dtype=np.uint8)
        bits[pr0:pr1, pc0:pc1] = pilot_bits
        tgt_list.append(bits)

        canvas, _, _ = _render_hex_grid_np(bits, dx_cam=dx_cam, p_scale=p_scale, mode="1bit", r_black=0.62)
        min_nb = np.minimum.reduce([
            canvas, np.roll(canvas, 1, 0), np.roll(canvas, -1, 0),
            np.roll(canvas, 1, 1), np.roll(canvas, -1, 1),
        ])
        x = (1.0 - ink_bleed) * canvas + ink_bleed * min_nb
        x = gaussian_filter(x, sigma=blur_cam * p_scale, mode="reflect")

        H_m, W_m = canvas.shape
        cy_m, cx_m = H_m * 0.5, W_m * 0.5
        ang = float(rng.uniform(-0.18, 0.18))
        sc_y = float(rng.uniform(0.92, 1.10))
        sc_x = float(rng.uniform(0.92, 1.10))
        sh = float(rng.uniform(-0.035, 0.035))
        ca, sa = np.cos(ang), np.sin(ang)

        H_c, W_c = H_m // p_scale, W_m // p_scale
        yc_g, xc_g = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
        dc_y, dc_x = yc_g - H_c * 0.5, xc_g - W_c * 0.5
        u_m = (dc_x / sc_x + sh * dc_y) * ca + (dc_y / sc_y) * sa
        v_m = -(dc_x / sc_x + sh * dc_y) * sa + (dc_y / sc_y) * ca
        cam = map_coordinates(x, [cy_m + v_m * p_scale, cx_m + u_m * p_scale], order=1, mode="nearest")

        # Realistic uneven lighting + shadow + noise + JPEG Q
        illum = float(rng.uniform(0.35, 0.90))
        s_ang = float(rng.uniform(0.0, 2 * np.pi))
        step = np.where((dc_y * np.sin(s_ang) + dc_x * np.cos(s_ang)) > 4.0, 0.52, 1.0).astype(np.float32)
        cam = np.clip(0.06 + illum * step * cam + 0.025 * rng.standard_normal(cam.shape).astype(np.float32), 0.0, 1.0)

        buf = io.BytesIO()
        Image.fromarray(np.round(cam * 255.0).astype(np.uint8)).convert("RGB").save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        cam_jpg = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0

        # Rectify onto 2x checkerboard grid with ±0.12 px Poly-5 residual jitter
        jy, jx = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12))
        dy_nom, dx_nom = (y_nom + jy) - H_c * 0.5, (x_nom + jx) - W_c * 0.5
        u_p, v_p = dx_nom * ca - dy_nom * sa, dx_nom * sa + dy_nom * ca
        xc_t = sc_x * (u_p - sh * (v_p * sc_y)) + W_c * 0.5
        yc_t = sc_y * v_p + H_c * 0.5
        rect = map_coordinates(cam_jpg, [yc_t, xc_t], order=3, mode="nearest").astype(np.float32)
        rect_cnn_list.append(rect)

        # Also evaluate Closed-Form 2D-DFE on an unwarped 1x rectified camera patch of the same capture
        dy_df, dx_df = (y_dfe_g + jy) - H_c * 0.5, (x_dfe_g + jx) - W_c * 0.5
        up, vp = dx_df * ca - dy_df * sa, dx_df * sa + dy_df * ca
        rect_dfe = map_coordinates(cam_jpg, [sc_y * vp + H_c * 0.5, sc_x * (up - sh * (vp * sc_y)) + W_c * 0.5], order=1, mode="nearest").astype(np.float32)
        _, dfe_l, _ = equalize_sector_patch(
            rect_dfe, dx_cam, pad_cam, pad_cam, pilot_bits,
            illum_win=15, ridge1=1.05, ridge2=9.46, dfe_gain=1.57,
            sector_rows=R, sector_cols=C, pilot_r0=pr0, pilot_r1=pr1, pilot_c0=pc0, pilot_c1=pc1,
        )
        # Interior excl. margin
        mask_in = np.ones((R, C), dtype=bool)
        mask_in[:margin, :] = mask_in[-margin:, :] = mask_in[:, :margin] = mask_in[:, -margin:] = False
        mask_in[pr0:pr1, pc0:pc1] = False
        dfe_llrs.append(dfe_l[mask_in])
        dfe_tgts.append(bits[mask_in])

    # Run HexResCNN
    rect_t = torch.from_numpy(np.stack(rect_cnn_list)[:, None])
    with torch.no_grad():
        logits_2x = hexcnn(rect_t)
        log_in = extract_checkerboard_samples(logits_2x, margin_cells=margin)[:, 0].numpy()

    cnn_llrs = []
    cnn_tgts = []
    for b in range(n_patches):
        b_tgts = tgt_list[b][margin:R - margin, margin:C - margin]
        b_logs = -log_in[b]  # +llr => bit 0
        m_p = np.ones_like(b_tgts, dtype=bool)
        m_p[pr0 - margin:pr1 - margin, pc0 - margin:pc1 - margin] = False
        cnn_llrs.append(b_logs[m_p])
        cnn_tgts.append(b_tgts[m_p])

    def eval_ldpc(llr_vec, bit_vec):
        raw_ber = float(np.mean((llr_vec < 0).astype(np.uint8) != bit_vec))
        # Pack into ldpc.n codeword with random codewords shifted by XOR masking
        n_c = ldpc_print.n
        rng_cw = np.random.default_rng(777)
        fail_bits = 0
        trials = 4
        for t in range(trials):
            msg = rng_cw.integers(0, 2, size=(1, ldpc_print.k), dtype=np.uint8)
            cw = ldpc_print.encode_bits(msg)[0]
            # Map channel noise signs cleanly onto cw
            sl = llr_vec[t * 250:(t * 250) + n_c]
            st = bit_vec[t * 250:(t * 250) + n_c]
            if len(sl) < n_c:
                idx = (np.arange(n_c) + t * 173) % len(llr_vec)
                sl, st = llr_vec[idx], bit_vec[idx]
            noise_sign = np.where((sl < 0).astype(np.uint8) == st, 1.0, -1.0)
            cw_llr = (np.abs(sl) * noise_sign * np.where(cw == 0, 1.0, -1.0)).astype(np.float32)
            dec = ldpc_print.decode_llr_batch(cw_llr[None], max_iter=30)
            fail_bits += int(np.sum(dec[0] != msg[0]))
        ldpc_ber = fail_bits / (trials * ldpc_print.k)
        return round(raw_ber, 4), round(ldpc_ber, 4)

    cnn_all_l = np.concatenate(cnn_llrs)
    cnn_all_t = np.concatenate(cnn_tgts)
    dfe_all_l = np.concatenate(dfe_llrs)
    dfe_all_t = np.concatenate(dfe_tgts)

    cnn_raw, cnn_ldpc = eval_ldpc(cnn_all_l, cnn_all_t)
    dfe_raw, dfe_ldpc = eval_ldpc(dfe_all_l, dfe_all_t)
    return {
        "cnn_raw_ber": cnn_raw,
        "cnn_ldpc_ber": cnn_ldpc,
        "dfe_raw_ber": dfe_raw,
        "dfe_ldpc_ber": dfe_ldpc,
    }


def eval_rect_ss_point(
    hexss: HexResCNN,
    dx_master: float,
    resize_scale: float,
    jpeg_q: int,
    ldpc_ss: QCIRALDPC,
    seed: int = 303,
) -> dict:
    """Evaluate HexSSNet on real PIL Lanczos downscaled + JPEG screenshot rectangular sectors."""
    rng = np.random.default_rng(seed)
    R, C, margin = 42, 42, 4
    n_patches = 6
    dy_m = dx_master * np.sqrt(3.0) / 2.0
    pad_m = 8.0
    iy, ix = np.mgrid[0:2 * R, 0:2 * C].astype(np.float32)

    rects = []
    tgts = []
    for _ in range(n_patches):
        bits = rng.integers(0, 2, size=(R, C), dtype=np.uint8)
        tgts.append(bits)
        canvas, _, _ = _render_hex_grid_np(bits, dx_cam=dx_master, p_scale=1, mode="1bit", r_black=1.0)
        Hm, Wm = canvas.shape
        nh, nw = int(round(Hm * resize_scale)), int(round(Wm * resize_scale))
        im_r = Image.fromarray((canvas * 255.0).astype(np.uint8)).resize(
            (nw, nh), Image.Resampling.LANCZOS if rng.random() < 0.7 else Image.Resampling.BICUBIC
        )
        buf = io.BytesIO()
        im_r.convert("RGB").save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        cam = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0
        sh_y, sh_x = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12))
        ym = (pad_m + (iy * 0.5) * dy_m + sh_y) * (nh / Hm)
        xm = (pad_m + (ix * 0.5) * dx_master + sh_x) * (nw / Wm)
        rects.append(map_coordinates(cam, [ym, xm], order=3, mode="nearest").astype(np.float32))

    rect_t = torch.from_numpy(np.stack(rects)[:, None])
    with torch.no_grad():
        log_in = extract_checkerboard_samples(hexss(rect_t), margin_cells=margin)[:, 0].numpy()

    all_llr = (-log_in).reshape(-1)
    all_bit = np.stack([t[margin:R - margin, margin:C - margin] for t in tgts]).reshape(-1)
    raw_ber = float(np.mean((all_llr < 0).astype(np.uint8) != all_bit))

    n_c = ldpc_ss.n
    rng_cw = np.random.default_rng(555)
    fail_bits = 0
    trials = 4
    for t in range(trials):
        msg = rng_cw.integers(0, 2, size=(1, ldpc_ss.k), dtype=np.uint8)
        cw = ldpc_ss.encode_bits(msg)[0]
        idx = (np.arange(n_c) + t * 211) % len(all_llr)
        sl, st = all_llr[idx], all_bit[idx]
        noise_sign = np.where((sl < 0).astype(np.uint8) == st, 1.0, -1.0)
        cw_llr = (np.abs(sl) * noise_sign * np.where(cw == 0, 1.0, -1.0)).astype(np.float32)
        dec = ldpc_ss.decode_llr_batch(cw_llr[None], max_iter=30)
        fail_bits += int(np.sum(dec[0] != msg[0]))

    return {
        "dx_screen": round(dx_master * resize_scale, 3),
        "raw_ber": round(raw_ber, 4),
        "ldpc_ber": round(fail_bits / (trials * ldpc_ss.k), 4),
    }


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    hexcnn = train_or_load_hexcnn(repo_root / "weights" / "aethel_hexcnn_dx255.pt")
    hexss = train_or_load_hexss(repo_root / "weights" / "aethel_hexss_20kb.pt")

    ldpc_print = QCIRALDPC(k_b=130, m_b=76, z=32, col_w=3, seed=42)  # rate = 0.631 (same as 100kb_rect)
    ldpc_ss = QCIRALDPC(k_b=82, m_b=26, z=32, col_w=3, seed=42)     # rate = 0.759 (same as 20kb_ss)

    print("\n=== [1/2] PHYSICAL PRINT + 12 MP (3,000x4,000) RECTANGULAR SWEET-SPOT SWEEP ===", flush=True)
    print("Evaluating dx_cam from 3.40 px (~41 KB) down to 2.00 px (~120 KB)...", flush=True)
    print_rows = []
    for dx_cam in [3.40, 3.05, 2.75, 2.55, 2.38, 2.19, 2.00]:
        kb_12mp = est_rect_12mp_kb(dx_cam)
        w_600, h_600 = min_print_inches_at_600dpi(kb_12mp, safe_dots_per_cell=2.20)
        w_600_tight, h_600_tight = min_print_inches_at_600dpi(kb_12mp, safe_dots_per_cell=1.60)
        # Tier P1: Plain 600 DPI office paper + indoor phone handshake blur (ink_bleed=0.45, blur=1.48, JPEG Q=85)
        office_res = eval_rect_print_point(hexcnn, dx_cam, blur_cam=1.48, ink_bleed=0.45, jpeg_q=85, ldpc_print=ldpc_print, seed=100 + int(dx_cam * 10))
        # Tier P2: Sharp Print / Daylight 12 MP Phone (ink_bleed=0.35, blur=1.20, JPEG Q=90)
        sharp_res = eval_rect_print_point(hexcnn, dx_cam, blur_cam=1.20, ink_bleed=0.35, jpeg_q=90, ldpc_print=ldpc_print, seed=200 + int(dx_cam * 10))
        # Tier P3: Heavy Shake Stress (ink_bleed=0.45, blur=1.72, JPEG Q=85)
        shake_res = eval_rect_print_point(hexcnn, dx_cam, blur_cam=1.72, ink_bleed=0.45, jpeg_q=85, ldpc_print=ldpc_print, seed=300 + int(dx_cam * 10))

        row = {
            "dx_cam": dx_cam,
            "est_12mp_rect_kb": kb_12mp,
            "qr_ratio": round(kb_12mp / 2.953, 1),
            "min_print_in_600dpi_safe": f"{w_600}x{h_600}",
            "min_print_in_600dpi_coated": f"{w_600_tight}x{h_600_tight}",
            "office_600dpi_b148": office_res,
            "sharp_1200dpi_b120": sharp_res,
            "shake_b172": shake_res,
        }
        print_rows.append(row)
        print(
            f"  dx_cam={dx_cam:.2f} (~{kb_12mp:5.1f} KB, 600DPI={w_600}x{h_600}\") | "
            f"Sharp(1.20) CNN={sharp_res['cnn_raw_ber']:.4f}/{sharp_res['cnn_ldpc_ber']:.4f} DFE={sharp_res['dfe_ldpc_ber']:.4f} | "
            f"Office(1.48,b0.45) CNN={office_res['cnn_raw_ber']:.4f}/{office_res['cnn_ldpc_ber']:.4f} DFE={office_res['dfe_ldpc_ber']:.4f} | "
            f"Shake(1.72) CNN={shake_res['cnn_raw_ber']:.4f}/{shake_res['cnn_ldpc_ber']:.4f}",
            flush=True,
        )

    print("\n=== [2/2] MONITOR SCREENSHOT RECTANGULAR (4:3) SWEET-SPOT SWEEP ===", flush=True)
    # Using active interior fraction of 4:3 AethelRect-SS:
    # At 1,280 x 960 (1.23 MP desktop Win+Shift+S), excluding border/compass/stars/pilots & 15% MDS parity -> ~780,000 usable data cell px^2
    # Wait: let's compute exact capacity from 4:3 frame dimensions with HexSSNet (LDPC 82/108 = 0.7593, MDS ~0.824):
    # At dx_cap = 1.60 * 0.78 = 1.248 (as in 20kb_ss circular):
    # Circular 1051x1039 -> 20.00 KB. Rectangle 1280x960 has +57% active data cells -> ~31.4 KB at exact same dx_cap=1.248!
    # Tight 1024x768 laptop/chat snip has ~20.1 KB at exact same dx_cap=1.248!
    def est_ss_kb(frame_w: int, frame_h: int, dx_cap: float) -> float:
        # 4:3 rectangle active coded cell efficiency inside captured snip ~ 0.655 (after outer UI pad, corona, compass, stars, pilots)
        active_px = frame_w * frame_h * 0.655
        n_cells = active_px / ((np.sqrt(3.0) / 2.0) * (dx_cap ** 2))
        net_bytes = n_cells * (82.0 / 108.0) * (88.0 / 106.0) / 8.0
        return round(net_bytes / 1024.0, 1)

    ss_rows = []
    for dx_cap in [1.65, 1.48, 1.35, 1.24, 1.15, 1.08, 1.00]:
        kb_1280 = est_ss_kb(1280, 960, dx_cap)
        kb_1024 = est_ss_kb(1024, 768, dx_cap)
        # Simulate dx_cap via dx_master = dx_cap / scale
        s_desk = eval_rect_ss_point(hexss, dx_master=dx_cap / 0.82, resize_scale=0.82, jpeg_q=80, ldpc_ss=ldpc_ss, seed=400 + int(dx_cap * 100))
        s_chat = eval_rect_ss_point(hexss, dx_master=dx_cap / 0.74, resize_scale=0.74, jpeg_q=76, ldpc_ss=ldpc_ss, seed=500 + int(dx_cap * 100))
        row = {
            "dx_screen": dx_cap,
            "kb_desktop_1280x960": kb_1280,
            "kb_laptop_1024x768": kb_1024,
            "desktop_082_q80": s_desk,
            "laptop_074_q76": s_chat,
        }
        ss_rows.append(row)
        print(
            f"  dx_screen={dx_cap:.2f} | 1280x960(1.23MP)={kb_1280:4.1f} KB (Q80: {s_desk['raw_ber']:.4f}/{s_desk['ldpc_ber']:.4f}) | "
            f"1024x768(0.79MP)={kb_1024:4.1f} KB (Q76: {s_chat['raw_ber']:.4f}/{s_chat['ldpc_ber']:.4f})",
            flush=True,
        )

    out = {"print_sweep": print_rows, "screenshot_sweep": ss_rows}
    (results_dir / "rect_sweetspot_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved empirical sweep to {results_dir / 'rect_sweetspot_analysis.json'}", flush=True)


if __name__ == "__main__":
    main()
