"""
High-Speed Vectorized Blind MorphoRect Decoder (ds=4 Coarse FFT -> ds=2 Refine -> Vectorized Poly-5 + F.grid_sample)
Replaces 7 full-res FFTs + 167 serial SciPy map_coordinates calls with batch PyTorch tensor operations,
cutting MorphoRect-28KB single-shot decode latency cleanly by ~4x-8x on CPU while profiling each stage.
"""

import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter, maximum_filter
from scipy.signal import fftconvolve

from morpho_decoder import _make_micro_eyespot_tpl, _detect_eyespot, _fit_poly, _eval_poly
from run_morpho_multishot_250kb import G_SEC, CAM_SZ, SEC_CAM_PX


def prepare_fast_jit_decoder(net, batch_cap: int = 4096):
    """Trace & optimize MorphoGlyphNet.dec ONCE for ~7x faster CPU execution."""
    torch.set_num_threads(12)
    dummy = torch.randn(min(batch_cap, 512), 1, net.win, net.win)
    with torch.no_grad():
        traced = torch.jit.trace(net.dec, dummy)
        opt_dec = torch.jit.optimize_for_inference(traced)
    return opt_dec


def fast_blind_extract_morpho_llrs(
    cam_u8: np.ndarray,
    net,
    mask: dict,
    jit_dec=None,
) -> tuple[np.ndarray, dict]:
    """Run Stages 1-4 (ds=4/2 FFT + Poly-5 + vectorized grid_sample + normalized JIT MorphoGlyphNet) -> (N_sec, 3264) LLRs."""
    t_start = time.time()
    torch.set_num_threads(12)
    if jit_dec is None:
        jit_dec = prepare_fast_jit_decoder(net)
    cam_f = cam_u8.astype(np.float32) / 255.0
    H, W = cam_f.shape

    # Stage 1: Coarse ds=4 FFT across wide scale range (~0.15s total!) -> ds=2 single-scale locate (~0.25s)
    t0 = time.time()
    ds4 = 4
    h4, w4 = (H // ds4) * ds4, (W // ds4) * ds4
    cam_ds4 = cam_f[:h4, :w4].reshape(h4 // ds4, ds4, w4 // ds4, ds4).mean(axis=(1, 3))
    mu4 = uniform_filter(cam_ds4, size=13)
    sd4 = np.sqrt(np.maximum(1e-4, uniform_filter(cam_ds4 * cam_ds4, size=13) - mu4 * mu4))
    cn4 = (cam_ds4 - mu4) / sd4

    ds4_scores = []
    for sc in [0.78, 0.90, 1.00, 1.14, 1.26, 1.38, 1.50]:
        tpl = _make_micro_eyespot_tpl(sc / ds4)
        sup = (tpl != 0).astype(np.float32)
        ncc = fftconvolve(cn4, tpl[::-1, ::-1], mode="same") / np.sqrt(np.maximum(1e-4, fftconvolve(cn4 * cn4, sup, mode="same")))
        ms = max(7, int(round(0.65 * SEC_CAM_PX * sc / ds4)))
        pks = (ncc == maximum_filter(ncc, size=ms))
        pks[:6, :] = pks[-6:, :] = pks[:, :6] = pks[:, -6:] = False
        vals = np.sort(ncc[pks])
        top_n = min(len(vals), 35)
        pk_m = float(np.mean(vals[-top_n:])) if top_n > 0 else -1.0
        ds4_scores.append((pk_m, sc))

    # Crisp ds=2 verification of top-3 ds=4 candidates (early exit on clear >= 0.58 lock)
    ds2 = 2
    h2, w2 = (H // ds2) * ds2, (W // ds2) * ds2
    cam_ds2 = cam_f[:h2, :w2].reshape(h2 // ds2, ds2, w2 // ds2, ds2).mean(axis=(1, 3))
    mu2 = uniform_filter(cam_ds2, size=25)
    sd2 = np.sqrt(np.maximum(1e-4, uniform_filter(cam_ds2 * cam_ds2, size=25) - mu2 * mu2))
    cn2 = (cam_ds2 - mu2) / sd2

    best_sc, best_ncc2, best_m2 = 1.0, None, -1.0
    for _, sc_cand in sorted(ds4_scores, reverse=True)[:3]:
        tpl2 = _make_micro_eyespot_tpl(sc_cand / ds2)
        sup2 = (tpl2 != 0).astype(np.float32)
        ncc2_c = fftconvolve(cn2, tpl2[::-1, ::-1], mode="same") / np.sqrt(np.maximum(1e-4, fftconvolve(cn2 * cn2, sup2, mode="same")))
        ms2_c = max(14, int(round(0.65 * SEC_CAM_PX * sc_cand / ds2)))
        pks2 = (ncc2_c == maximum_filter(ncc2_c, size=ms2_c))
        pks2[:10, :] = pks2[-10:, :] = pks2[:, :10] = pks2[:, -10:] = False
        vals2 = np.sort(ncc2_c[pks2])
        m2 = float(np.mean(vals2[-min(len(vals2), 25):])) if len(vals2) > 0 else -1.0
        if m2 > best_m2:
            best_m2, best_sc, best_ncc2 = m2, sc_cand, ncc2_c
        if m2 >= 0.58:
            break

    ms2 = max(14, int(round(0.65 * SEC_CAM_PX * best_sc / ds2)))
    local_max = (best_ncc2 == maximum_filter(best_ncc2, size=ms2)) & (best_ncc2 >= 0.35)
    py_ds, px_ds = np.nonzero(local_max)
    keep = (py_ds >= 10) & (py_ds < cam_ds2.shape[0] - 10) & (px_ds >= 10) & (px_ds < cam_ds2.shape[1] - 10)
    py_ds, px_ds = py_ds[keep], px_ds[keep]
    t_fft = time.time() - t0

    # Stage 2: 1x Sub-pixel refinement + strict BFS lattice + outlier-pruned Poly-2 -> Poly-3 -> Poly-5
    t0 = time.time()
    tpl_1x = _make_micro_eyespot_tpl(best_sc)
    pts_yx, scores = [], []
    for y_d, x_d in zip(py_ds, px_ds):
        ry, rx, sc_1 = _detect_eyespot(cam_f, float(y_d * ds2 + 0.5), float(x_d * ds2 + 0.5), tpl_1x, search_r=10)
        if sc_1 >= 0.34:
            pts_yx.append((ry, rx))
            scores.append(sc_1)
    if len(pts_yx) < 12:
        raise RuntimeError(f"Only {len(pts_yx)} eyespots detected at sc={best_sc}; cannot fit lattice.")
    pts = np.array(pts_yx, dtype=np.float64)
    sc_arr = np.array(scores, dtype=np.float64)

    nom_step = SEC_CAM_PX * best_sc
    d_mat = pts[:, None, :] - pts[None, :, :]
    dist_m = np.hypot(d_mat[:, :, 0], d_mat[:, :, 1])
    py, px = np.nonzero((dist_m > 0.78 * nom_step) & (dist_m < 1.24 * nom_step))
    vecs = d_mat[py, px]
    angs = np.mod(np.arctan2(vecs[:, 0], vecs[:, 1]), np.pi / 2.0)
    hist, edges = np.histogram(angs, bins=90, range=(0.0, np.pi / 2.0))
    theta0 = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])

    ang_f = np.arctan2(vecs[:, 0], vecs[:, 1])
    e0 = np.median(vecs[np.abs(np.arctan2(np.sin(ang_f - theta0), np.cos(ang_f - theta0))) < 0.22], axis=0)
    e1_g = np.array([-e0[1], e0[0]], dtype=np.float64)
    ang1 = np.arctan2(e1_g[0], e1_g[1])
    d_th1 = np.abs(np.arctan2(np.sin(ang_f - ang1), np.cos(ang_f - ang1)))
    e1 = np.median(vecs[d_th1 < 0.22], axis=0) if np.sum(d_th1 < 0.22) >= 4 else e1_g

    d_ctr = np.hypot(pts[:, 0] - H * 0.5, pts[:, 1] - W * 0.5)
    seed_idx = int(np.argmin(d_ctr + 300.0 * (1.0 - sc_arr)))
    assigned = {seed_idx: (0, 0)}
    grid_to_idx = {(0, 0): seed_idx}
    queue = [seed_idx]
    snap_tol = 0.23 * np.linalg.norm(e0)
    while queue:
        u = queue.pop(0)
        lr, lc = assigned[u]
        pu = pts[u]
        for dr, dc, sv in [(1, 0, e0), (-1, 0, -e0), (0, 1, e1), (0, -1, -e1)]:
            cand = (lr + dr, lc + dc)
            if cand in grid_to_idx:
                continue
            pred_p = pu + sv
            dists = np.hypot(pts[:, 0] - pred_p[0], pts[:, 1] - pred_p[1])
            nb = int(np.argmin(dists))
            if dists[nb] < snap_tol and nb not in assigned:
                assigned[nb] = cand
                grid_to_idx[cand] = nb
                queue.append(nb)

    center_l = (0.0, 0.0)
    norm_l = max(H, W) * 0.5 / best_sc
    for deg in (2, 3, 3):
        l_pts = np.array([[lr * SEC_CAM_PX, lc * SEC_CAM_PX] for lr, lc in assigned.values()], dtype=np.float64)
        c_pts = np.array([pts[i] for i in assigned.keys()], dtype=np.float64)
        use_deg = deg if len(c_pts) >= 20 else 2
        coef_p = _fit_poly(l_pts, c_pts, center_l, norm_l, use_deg)
        res_p = np.linalg.norm(c_pts - _eval_poly(l_pts, coef_p, center_l, norm_l, use_deg), axis=1)
        inl_p = res_p <= max(2.8, 2.8 * float(np.median(res_p)))
        if int(np.sum(inl_p)) >= 12:
            coef_p = _fit_poly(l_pts[inl_p], c_pts[inl_p], center_l, norm_l, use_deg)
        min_r, max_r = min(r for r, _ in grid_to_idx) - 2, max(r for r, _ in grid_to_idx) + 2
        min_c, max_c = min(c for _, c in grid_to_idx) - 2, max(c for _, c in grid_to_idx) + 2
        cand_rc = [(r, c) for r in range(min_r, max_r + 1) for c in range(min_c, max_c + 1) if (r, c) not in grid_to_idx]
        if cand_rc:
            cand_p = _eval_poly(np.array([[r * SEC_CAM_PX, c * SEC_CAM_PX] for r, c in cand_rc], dtype=np.float64), coef_p, center_l, norm_l, use_deg)
            for (r, c), cp in zip(cand_rc, cand_p):
                if 8 < cp[0] < H - 8 and 8 < cp[1] < W - 8:
                    dists = np.hypot(pts[:, 0] - cp[0], pts[:, 1] - cp[1])
                    nb = int(np.argmin(dists))
                    if dists[nb] < 0.22 * np.linalg.norm(e0) and nb not in assigned:
                        assigned[nb] = (r, c)
                        grid_to_idx[(r, c)] = nb

    min_r, max_r = min(r for r, _ in grid_to_idx), max(r for r, _ in grid_to_idx)
    min_c, max_c = min(c for _, c in grid_to_idx), max(c for _, c in grid_to_idx)
    l_pts = np.array([[lr * SEC_CAM_PX, lc * SEC_CAM_PX] for lr, lc in assigned.values()], dtype=np.float64)
    c_pts = np.array([pts[i] for i in assigned.keys()], dtype=np.float64)
    f_deg = 5 if len(c_pts) >= 28 else (3 if len(c_pts) >= 14 else 2)
    coef_f = _fit_poly(l_pts, c_pts, center_l, norm_l, f_deg)
    res = np.linalg.norm(c_pts - _eval_poly(l_pts, coef_f, center_l, norm_l, f_deg), axis=1)
    inl = res <= max(2.2, 2.5 * float(np.median(res)))
    f_deg = 5 if int(np.sum(inl)) >= 28 else (3 if int(np.sum(inl)) >= 14 else 2)
    coef_f = _fit_poly(l_pts[inl], c_pts[inl], center_l, norm_l, f_deg)
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))
    t_mesh = time.time() - t0

    # Stage 3: Vectorized Batch 17x17 Poly-5 Eval + Single PyTorch F.grid_sample Bicubic Rectification!
    t0 = time.time()
    pad = net.pad_cam
    rect_sz = G_SEC * CAM_SZ + 2 * pad  # 184
    u_min, u_max = -1.50 / float(SEC_CAM_PX), (rect_sz - 1 - 1.50) / float(SEC_CAM_PX)
    gN = 17
    g17 = np.linspace(u_min, u_max, gN, dtype=np.float64)
    gu, gv = np.meshgrid(g17, g17, indexing="ij")
    gu_f, gv_f = gu.ravel(), gv.ravel()

    cand_sectors = [(sr, sc) for sr in range(min_r - 1, max_r + 1) for sc in range(min_c - 1, max_c + 1)]
    ctrs_m = np.array([[(sr + 0.5) * SEC_CAM_PX, (sc + 0.5) * SEC_CAM_PX] for sr, sc in cand_sectors], dtype=np.float64)
    ctrs_cam = _eval_poly(ctrs_m, coef_f, center_l, norm_l, f_deg)
    keep_sec = (ctrs_cam[:, 0] > 20.0) & (ctrs_cam[:, 0] < H - 20.0) & (ctrs_cam[:, 1] > 20.0) & (ctrs_cam[:, 1] < W - 20.0)
    cand_sectors = [s for s, k in zip(cand_sectors, keep_sec) if k]
    ctrs_cam = ctrs_cam[keep_sec]

    N_sec = len(cand_sectors)
    # Batch compute ALL (N_sec, 17, 17, 2) control coords in ONE _eval_poly call
    all_sr = np.array([s[0] for s in cand_sectors], dtype=np.float64)[:, None] + gu_f[None, :]
    all_sc = np.array([s[1] for s in cand_sectors], dtype=np.float64)[:, None] + gv_f[None, :]
    pts_m = np.column_stack([(all_sr * SEC_CAM_PX).ravel(), (all_sc * SEC_CAM_PX).ravel()])
    pts_cam = _eval_poly(pts_m, coef_f, center_l, norm_l, f_deg).reshape(N_sec, gN, gN, 2).astype(np.float32)

    with torch.no_grad():
        # [N_sec, 2, 17, 17] -> bilinear upsample to [N_sec, 2, 184, 184]
        t_ctrl = torch.from_numpy(pts_cam).permute(0, 3, 1, 2)
        t_yx = F.interpolate(t_ctrl, size=(rect_sz, rect_sz), mode="bilinear", align_corners=True)
        # Keep only sectors fully inside image boundaries [2, H-3] x [2, W-3]
        ym_min = t_yx[:, 0].amin(dim=(1, 2))
        ym_max = t_yx[:, 0].amax(dim=(1, 2))
        xm_min = t_yx[:, 1].amin(dim=(1, 2))
        xm_max = t_yx[:, 1].amax(dim=(1, 2))
        inside = (ym_min >= 2.0) & (ym_max <= H - 3.0) & (xm_min >= 2.0) & (xm_max <= W - 3.0)
        t_yx = t_yx[inside]
        ctrs_cam = ctrs_cam[inside.numpy()]

        # Single vectorized F.grid_sample across all sectors!
        # grid_sample expects (x_norm, y_norm) in [-1, 1] with align_corners=True
        gx = 2.0 * t_yx[:, 1] / float(W - 1) - 1.0
        gy = 2.0 * t_yx[:, 0] / float(H - 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1)  # (B, 184, 184, 2)
        cam_t = torch.from_numpy(cam_f)[None, None, :, :].expand(grid.shape[0], -1, -1, -1)
        t_rects = F.grid_sample(cam_t, grid, mode="bicubic", padding_mode="border", align_corners=True)
        # Filter zero-variance mud/torn blotches cleanly
        stds = t_rects.flatten(1).std(dim=1)
        valid_var = stds >= 0.025
        t_rects = t_rects[valid_var]
        ctrs_cam = ctrs_cam[valid_var.numpy()]
    t_rect = time.time() - t0

    # Stage 4: Fast 4-way orientation + JIT PatchCNN ONLY on active glyphs (16 pilots + 816 data coords!)
    t0 = time.time()
    dists_ctr = (ctrs_cam[:, 0] - H * 0.5) ** 2 + (ctrs_cam[:, 1] - W * 0.5) ** 2
    probe_idx = torch.from_numpy(np.argsort(dists_ctr)[:min(8, t_rects.shape[0])])
    t_probe0 = t_rects[probe_idx]
    pilot_sign = np.where(mask["pilot_bits"] == 1, -1.0, 1.0).astype(np.float32)
    llr_scale = float(net.llr_scale.clamp(0.2, 5.0).item())
    pr_r, pr_c = np.meshgrid(np.arange(13, 17), np.arange(13, 17), indexing="ij")
    pr_r, pr_c = pr_r.ravel(), pr_c.ravel()

    def _run_jit_on_coords(rects_t: torch.Tensor, rows_g: np.ndarray, cols_g: np.ndarray) -> np.ndarray:
        """Unfold patches ONLY at requested glyph indices -> normalize -> batched JIT CNN -> LLR (+=>0)."""
        B_s = rects_t.shape[0]
        unfolded = F.unfold(rects_t, kernel_size=net.win, stride=net.cam_sz)  # (B, 100, 900)
        idx_flat = torch.from_numpy(rows_g * G_SEC + cols_g).long()
        sel = unfolded[:, :, idx_flat]  # (B, 100, M)
        p = sel.transpose(1, 2).contiguous().view(-1, 1, net.win, net.win)
        mu_p = p.mean(dim=(2, 3), keepdim=True)
        sd_p = p.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        pn = (p - mu_p) / sd_p
        outs = []
        for s_i in range(0, pn.shape[0], 4096):
            outs.append(-jit_dec(pn[s_i:s_i + 4096]) * llr_scale)
        return torch.cat(outs, dim=0).cpu().numpy().reshape(B_s, len(rows_g), 4)

    best_k, best_score, best_pacc = 0, -1e9, 0.0
    with torch.no_grad():
        for k_rot in range(4):
            t_pk = torch.rot90(t_probe0, k=k_rot, dims=(-2, -1)) if k_rot else t_probe0
            llr_p = _run_jit_on_coords(t_pk, pr_r, pr_c).reshape(-1, 4, 4, 4)
            sc_k = float(np.mean(llr_p * pilot_sign[None, ...]))
            acc_k = float(np.mean(((llr_p < 0.0).astype(np.uint8) == mask["pilot_bits"][None, ...])))
            if sc_k > best_score:
                best_score, best_k, best_pacc = sc_k, k_rot, acc_k

        t_in = torch.rot90(t_rects, k=best_k, dims=(-2, -1)) if best_k else t_rects
        dc = mask["data_coords"][:816]
        wh_syms = mask["shared_whitening"][:816]
        wh_bits = ((wh_syms[:, None] >> np.arange(4, dtype=np.uint8)[None, :]) & 1)
        dewh_sign = np.where(wh_bits == 1, -1.0, 1.0).astype(np.float32)

        g_llrs = _run_jit_on_coords(t_in, dc[:, 0], dc[:, 1])  # (B, 816, 4)
        llrs = (g_llrs * dewh_sign[None, ...]).reshape(t_in.shape[0], -1)
    t_cnn = time.time() - t0
    return llrs, {
        "n_vertices": int(len(assigned)),
        "poly_deg": f_deg,
        "poly_rms_px": round(rms, 3),
        "est_scale": round(best_sc, 3),
        "sectors_extracted": int(t_rects.shape[0]),
        "rot_quadrant": int(best_k * 90),
        "pilot_bit_acc": round(best_pacc, 4),
        "t_start": t_start,
        "timings_pre_fec": {
            "fft_scout": round(t_fft, 3),
            "mesh_poly5": round(t_mesh, 3),
            "rectify_grid_sample": round(t_rect, 3),
            "neural_cnn": round(t_cnn, 3),
        },
    }


def fast_blind_decode_morpho_photo(
    cam_u8: np.ndarray,
    net,
    fec,
    mask: dict,
    max_ldpc_iter: int = 20,
    jit_dec=None,
) -> tuple[bytes, dict]:
    """Vectorized + JIT-accelerated fast blind decoder with per-stage timing breakdown."""
    llrs, info = fast_blind_extract_morpho_llrs(cam_u8, net, mask, jit_dec=jit_dec)
    t_start = info.pop("t_start")
    timings = info.pop("timings_pre_fec")

    # Stage 5: QC-IRA-LDPC + CRC-32 + Cauchy MDS
    t0 = time.time()
    hard_k = fec.ldpc.decode_llr_batch(llrs, max_iter=max_ldpc_iter, alpha=0.75)
    import struct, zlib
    frame_bytes = np.packbits(hard_k, axis=1)
    pkts = np.zeros((fec.total_pkts, len(frame_bytes[0]) - 6), dtype=np.uint8)
    valid = np.zeros(fec.total_pkts, dtype=bool)
    crc_ok = 0
    fb_len = frame_bytes.shape[1]
    p_len = fb_len - 6
    for row in frame_bytes:
        rb = row.tobytes()
        pid, tag = rb[0], rb[1]
        if tag != 0xA5 or pid >= fec.total_pkts:
            continue
        crc_obs = struct.unpack(">I", rb[fb_len - 4:fb_len])[0]
        if (zlib.crc32(rb[:fb_len - 4]) & 0xFFFFFFFF) == crc_obs:
            crc_ok += 1
            if not valid[pid]:
                pkts[pid] = np.frombuffer(rb[2:2 + p_len], dtype=np.uint8).copy()
                valid[pid] = True
    out = np.zeros((fec.total_data_pkts, p_len), dtype=np.uint8)
    stripe_ok = []
    for s in range(fec.num_stripes):
        s_val = valid[s::fec.num_stripes]
        stripe_ok.append(int(np.sum(s_val)))
        out[s::fec.num_stripes] = fec.mds.decode_stripe(pkts[s::fec.num_stripes], s_val)
    rec_bytes = out.reshape(-1).tobytes()
    t_fec = time.time() - t0

    t_tot = time.time() - t_start
    timings["ldpc_mds"] = round(t_fec, 3)
    timings["total"] = round(t_tot, 3)
    info["fec_stats"] = {
        "crc_passed": crc_ok,
        "unique_pkts": int(np.sum(valid)),
        "total_pkts": fec.total_pkts,
        "min_stripe_pkts": int(min(stripe_ok)),
        "k_required": fec.k_out,
    }
    info["timings_sec"] = timings
    return rec_bytes, info
