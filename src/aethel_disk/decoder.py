"""
Blind AethelDisk Decoder:
Receives ONLY the damaged camera uint8 image (plus static codec spec).
Does NOT know rotation, scale, perspective homography, radial lens warp, blur, ink bleed, or occlusion mask.
Pipeline:
1. Downsampled global search for Central Tri-Ring Polar Compass (scale & rotation invariant -> 360 deg angle)
2. 3-Wave outward Micro-Bullseye Mesh Tracking + Degree-3 polynomial perspective/lens-warp regression
3. Missing-vertex interpolation & neighbor smoothing (for occluded regions)
4. Parallel Sector Rectification + local shadow normalization + Pilot-Trained 2D-DFE Equalizer
5. Parallel QC-IRA-LDPC + CRC-32 + Outer GF(256) Cauchy MDS Erasure Reconstruction
"""

import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import uniform_filter, map_coordinates, rotate
from scipy.signal import fftconvolve

from fec_codec import AethelFECCodec
from geometry_lattice import AethelDiskGeometry, sector_whitening_mask
from optimize_physics import equalize_sector_patch


def _make_compass_ring_template(r_comp_ds: float) -> np.ndarray:
    """Rotation-invariant ring template (zero mean, unit L2 norm) for downsampled global detection."""
    rad = int(np.ceil(r_comp_ds)) + 3
    sz = 2 * rad + 1
    yy, xx = np.mgrid[0:sz, 0:sz] - rad
    rr = np.hypot(yy, xx)
    tpl = np.zeros((sz, sz), dtype=np.float32)
    radii = [r_comp_ds * f for f in [1.0, 0.90, 0.74, 0.58, 0.42, 0.26, 0.12]]
    vals = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    for r, v in zip(radii, vals):
        tpl[rr <= r] = v
    mask = rr <= r_comp_ds
    tpl = np.where(mask, tpl - np.mean(tpl[mask]), 0.0)
    norm = np.linalg.norm(tpl)
    if norm > 0:
        tpl /= norm
    return tpl


def _make_compass_full_template(r_comp_ds: float) -> np.ndarray:
    """Full Central Polar Compass template WITH 3 asymmetric radial wedges for 0-360 deg orientation."""
    rad = int(np.ceil(r_comp_ds)) + 3
    sz = 2 * rad + 1
    yy, xx = np.mgrid[0:sz, 0:sz] - rad
    rr = np.hypot(yy, xx)
    ang = np.mod(np.arctan2(yy, xx), 2.0 * np.pi)
    tpl = np.zeros((sz, sz), dtype=np.float32)
    radii = [r_comp_ds * f for f in [1.0, 0.90, 0.74, 0.58, 0.42, 0.26, 0.12]]
    vals = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    for r, v in zip(radii, vals):
        tpl[rr <= r] = v
    for w_deg, half_w_deg, val in [(0.0, 11.0, -1.0), (105.0, 8.0, 1.0), (235.0, 8.0, -1.0)]:
        w_rad = np.deg2rad(w_deg)
        hw = np.deg2rad(half_w_deg)
        d_ang = np.abs(np.arctan2(np.sin(ang - w_rad), np.cos(ang - w_rad)))
        m_w = (d_ang <= hw) & (rr >= 0.26 * r_comp_ds) & (rr <= 0.90 * r_comp_ds)
        tpl[m_w] = val
    mask = rr <= r_comp_ds
    tpl = np.where(mask, tpl - np.mean(tpl[mask]), 0.0)
    norm = np.linalg.norm(tpl)
    if norm > 0:
        tpl /= norm
    return tpl


def _make_star_bullseye_template(r_star_ds: float) -> np.ndarray:
    """Zero-mean unit-norm 4-ring Outer Polar Star matched filter in downsampled space."""
    rad = int(np.ceil(r_star_ds)) + 2
    sz = 2 * rad + 1
    yy, xx = np.mgrid[0:sz, 0:sz] - rad
    rr = np.hypot(yy, xx)
    tpl = np.zeros((sz, sz), dtype=np.float32)
    radii = [r_star_ds * f for f in [1.0, 0.84, 0.68, 0.50, 0.34, 0.17]]
    vals = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    for r, v in zip(radii, vals):
        tpl[rr <= r] = v
    mask = rr <= r_star_ds
    tpl = np.where(mask, tpl - np.mean(tpl[mask]), 0.0)
    norm = np.linalg.norm(tpl)
    if norm > 0:
        tpl /= norm
    return tpl


def _make_micro_bullseye_template(dx: float, scale: float,
                                  mb_radii_dx: tuple[float, ...] | list[float] = (5.2, 4.3, 2.7, 1.3)) -> np.ndarray:
    """Zero-mean unit-norm concentric micro-bullseye matched filter in full camera pixels."""
    eff_dx = dx * scale
    outer_r = float(mb_radii_dx[0])
    rad = int(np.ceil(outer_r * eff_dx)) + 2
    sz = 2 * rad + 1
    yy, xx = np.mgrid[0:sz, 0:sz] - rad
    rr = np.hypot(yy, xx)
    tpl = np.zeros((sz, sz), dtype=np.float32)
    radii = [float(f) * eff_dx for f in mb_radii_dx]
    vals = [1.0, -1.0, 1.0, -1.0]
    for r, v in zip(radii, vals):
        tpl[rr <= r] = v
    mask = rr <= outer_r * eff_dx
    tpl = np.where(mask, tpl - np.mean(tpl[mask]), 0.0)
    norm = np.linalg.norm(tpl)
    if norm > 0:
        tpl /= norm
    return tpl


def _poly_design(src_yx: np.ndarray, center_yx: tuple[float, float],
                 norm_scale: float, degree: int) -> np.ndarray:
    dy = (src_yx[:, 0] - center_yx[0]) / norm_scale
    dx = (src_yx[:, 1] - center_yx[1]) / norm_scale
    cols = []
    for total in range(degree + 1):
        for i in range(total + 1):
            cols.append((dy ** (total - i)) * (dx ** i))
    return np.column_stack(cols)


def _fit_poly2d(src_yx: np.ndarray, dst_yx: np.ndarray, center_yx: tuple[float, float],
                norm_scale: float, degree: int = 5) -> np.ndarray:
    """Fit arbitrary-degree 2D polynomial mapping normalized master -> camera coords."""
    A = _poly_design(src_yx, center_yx, norm_scale, degree)
    reg = 1e-6 * np.eye(A.shape[1])
    coef = np.linalg.solve(A.T @ A + reg, A.T @ dst_yx)
    return coef


def _eval_poly2d(src_yx: np.ndarray, coef: np.ndarray, center_yx: tuple[float, float],
                 norm_scale: float, degree: int = 5) -> np.ndarray:
    A = _poly_design(src_yx, center_yx, norm_scale, degree)
    return A @ coef


def _detect_vertex_patch(cam_f: np.ndarray, py: float, px: float, tpl: np.ndarray,
                         search_r: int) -> tuple[float, float, float]:
    """
    Match bullseye template in a local square window around (py, px).
    Returns (best_y, best_x, ncc_score).
    """
    H, W = cam_f.shape
    th, tw = tpl.shape
    half_t = th // 2
    half_box = search_r + half_t + 4

    y0 = int(round(py)) - half_box
    y1 = int(round(py)) + half_box + 1
    x0 = int(round(px)) - half_box
    x1 = int(round(px)) + half_box + 1
    if y0 < 0 or x0 < 0 or y1 > H or x1 > W:
        return py, px, 0.0

    patch = cam_f[y0:y1, x0:x1]
    # Local patch normalization (window ~ template width)
    mu = uniform_filter(patch, size=max(9, th | 1))
    sd = np.sqrt(np.maximum(1e-5, uniform_filter(patch * patch, size=max(9, th | 1)) - mu * mu))
    pn = (patch - mu) / sd

    # Fast FFT cross-correlation
    resp = fftconvolve(pn, tpl[::-1, ::-1], mode="valid")
    # Also compute local L2 norm of pn over template support to get true NCC in [-1, 1]
    pn_e = np.sqrt(np.maximum(1e-5, fftconvolve(pn * pn, np.ones_like(tpl), mode="valid")))
    ncc = resp / pn_e

    # Restrict peak search strictly inside search_r around center of ncc
    ny, nx = ncc.shape
    cy_n, cx_n = ny // 2, nx // 2
    sy0 = max(1, cy_n - search_r)
    sy1 = min(ny - 1, cy_n + search_r + 1)
    sx0 = max(1, cx_n - search_r)
    sx1 = min(nx - 1, cx_n + search_r + 1)
    if sy1 <= sy0 or sx1 <= sx0:
        return py, px, 0.0

    sub = ncc[sy0:sy1, sx0:sx1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    score = float(sub[iy, ix])
    gy = sy0 + iy
    gx = sx0 + ix

    # Sub-pixel parabolic refinement
    dy_sub = 0.0
    dx_sub = 0.0
    if 0 < gy < ny - 1:
        denom_y = 2.0 * (ncc[gy - 1, gx] - 2.0 * ncc[gy, gx] + ncc[gy + 1, gx])
        if abs(denom_y) > 1e-6:
            dy_sub = float(np.clip((ncc[gy - 1, gx] - ncc[gy + 1, gx]) / denom_y, -0.5, 0.5))
    if 0 < gx < nx - 1:
        denom_x = 2.0 * (ncc[gy, gx - 1] - 2.0 * ncc[gy, gx] + ncc[gy, gx + 1])
        if abs(denom_x) > 1e-6:
            dx_sub = float(np.clip((ncc[gy, gx - 1] - ncc[gy, gx + 1]) / denom_x, -0.5, 0.5))

    # Map valid-mode coordinate back to full cam_f coordinate
    # In mode="valid", index (0,0) corresponds to patch center (half_t, half_t)
    best_y = float(y0 + half_t + gy + dy_sub)
    best_x = float(x0 + half_t + gx + dx_sub)
    return best_y, best_x, score


class BlindAethelDecoder:
    def __init__(self, dx: float = 2.70, illum_win: int = 15,
                 ridge1: float = 1.05, ridge2: float = 9.46, dfe_gain: float = 1.57,
                 ldpc_m_b: int | None = 46, preset: str = "2mb", r_black: float = 1.0,
                 hexcnn_net=None):
        self.preset = preset
        self.geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset=preset)
        self.codec = AethelFECCodec(ldpc_m_b=ldpc_m_b, preset=preset)
        self.illum_win = illum_win
        self.ridge1 = ridge1
        self.ridge2 = ridge2
        self.dfe_gain = dfe_gain
        self.hexcnn_net = hexcnn_net

    def _find_compass_global(self, cam_f: np.ndarray) -> tuple[float, float, float, float]:
        """Stage 1: Locate Central Tri-Ring Polar Compass center, scale, and 0-360 deg rotation."""
        H, W = cam_f.shape
        ds = 4 if min(H, W) < 2200 else 8
        h8, w8 = (H // ds) * ds, (W // ds) * ds
        cam_ds = cam_f[:h8, :w8].reshape(h8 // ds, ds, w8 // ds, ds).mean(axis=(1, 3))

        u_sz = min(37, max(15, (min(cam_ds.shape) // 6) | 1))
        mu = uniform_filter(cam_ds, size=u_sz)
        sd = np.sqrt(np.maximum(1e-4, uniform_filter(cam_ds * cam_ds, size=u_sz) - mu * mu))
        cn_ds = (cam_ds - mu) / sd

        r_comp_master = 1.46 * self.geom.w_sec
        best_score = -1.0
        best_cy_ds, best_cx_ds, best_scale = h8 // (2 * ds), w8 // (2 * ds), 1.0

        for sc in [0.58, 0.65, 0.72, 0.79, 0.86, 0.91, 0.96, 1.00, 1.05, 1.10, 1.18, 1.26]:
            r_ds = (r_comp_master * sc) / ds
            if r_ds < 7.0 or r_ds * 2 + 8 >= min(cn_ds.shape):
                continue
            tpl = _make_compass_ring_template(r_ds)
            resp = fftconvolve(cn_ds, tpl[::-1, ::-1], mode="same")
            pk_y, pk_x = np.unravel_index(np.argmax(resp), resp.shape)
            rad = tpl.shape[0] // 2
            y0, y1 = max(0, pk_y - rad), min(cn_ds.shape[0], pk_y + rad + 1)
            x0, x1 = max(0, pk_x - rad), min(cn_ds.shape[1], pk_x + rad + 1)
            if (y1 - y0) == tpl.shape[0] and (x1 - x0) == tpl.shape[1]:
                patch = cn_ds[y0:y1, x0:x1]
                ncc = float(np.sum(patch * tpl) / max(1e-5, np.linalg.norm(patch)))
                if ncc > best_score:
                    best_score = ncc
                    best_cy_ds, best_cx_ds, best_scale = pk_y, pk_x, sc

        # Fine scale sweep around best_scale
        for sc in np.linspace(max(0.45, best_scale - 0.03), best_scale + 0.03, 7):
            tpl = _make_compass_ring_template((r_comp_master * sc) / ds)
            rad = tpl.shape[0] // 2
            y0, y1 = best_cy_ds - rad, best_cy_ds + rad + 1
            x0, x1 = best_cx_ds - rad, best_cx_ds + rad + 1
            if y0 >= 2 and x0 >= 2 and y1 <= cn_ds.shape[0] - 2 and x1 <= cn_ds.shape[1] - 2:
                for oy in range(-2, 3):
                    for ox in range(-2, 3):
                        patch = cn_ds[y0 + oy:y1 + oy, x0 + ox:x1 + ox]
                        if patch.shape == tpl.shape:
                            ncc = float(np.sum(patch * tpl) / max(1e-5, np.linalg.norm(patch)))
                            if ncc > best_score:
                                best_score = ncc
                                best_cy_ds, best_cx_ds, best_scale = best_cy_ds + oy, best_cx_ds + ox, float(sc)

        # Rotation search 0..360 deg using full Central Compass template with asymmetric wedges
        tpl_full = _make_compass_full_template((r_comp_master * best_scale) / ds)
        rad = tpl_full.shape[0] // 2
        y0_p = max(0, best_cy_ds - rad)
        y1_p = min(cn_ds.shape[0], best_cy_ds + rad + 1)
        x0_p = max(0, best_cx_ds - rad)
        x1_p = min(cn_ds.shape[1], best_cx_ds + rad + 1)
        patch = cn_ds[y0_p:y1_p, x0_p:x1_p]
        if patch.shape != tpl_full.shape:
            # Pad safely if compass touches boundary on tight screenshot crop
            pad_patch = np.zeros_like(tpl_full)
            py_s = y0_p - (best_cy_ds - rad)
            px_s = x0_p - (best_cx_ds - rad)
            pad_patch[py_s:py_s + patch.shape[0], px_s:px_s + patch.shape[1]] = patch
            patch = pad_patch
        p_norm = patch / max(1e-5, np.linalg.norm(patch))

        best_ang = 0.0
        best_ang_ncc = -1.0
        for ang in np.arange(0.0, 360.0, 2.0):
            # Note: scipy rotate(angle) rotates CCW in pixel coords (y-down -> clockwise visually)
            # Forward sim rotated coordinates by +angle_deg (y' = y cos - x sin, x' = y sin + x cos)
            # Testing rotate(..., angle=-ang) vs +ang: let's match template directly
            rot_tpl = rotate(tpl_full, angle=-ang, reshape=False, order=1)
            ncc = float(np.sum(p_norm * rot_tpl))
            if ncc > best_ang_ncc:
                best_ang_ncc = ncc
                best_ang = float(ang)

        # Fine angle refinement to 0.2 deg
        for ang in np.linspace(best_ang - 2.0, best_ang + 2.0, 21):
            rot_tpl = rotate(tpl_full, angle=-ang, reshape=False, order=1)
            ncc = float(np.sum(p_norm * rot_tpl))
            if ncc > best_ang_ncc:
                best_ang_ncc = ncc
                best_ang = float(ang) % 360.0

        cy_full = (best_cy_ds + 0.5) * ds
        cx_full = (best_cx_ds + 0.5) * ds

        # Also detect surviving Outer Polar Star Bullseyes on cn_ds to capture coarse perspective tilt!
        star_m = np.array(self.geom.star_centers_px(), dtype=np.float64)
        th = np.deg2rad(best_ang)
        r_star_ds = (0.44 * self.geom.w_sec * best_scale) / ds
        tpl_star = _make_star_bullseye_template(r_star_ds)
        star_rad = tpl_star.shape[0] // 2
        anchor_m = [(self.geom.center_y, self.geom.center_x)]
        anchor_c = [(cy_full, cx_full)]
        search_ds = 95  # ±760 full-res px search window to handle extreme barrel warp + perspective tilt!

        for sy_m, sx_m in star_m:
            dy_m = sy_m - self.geom.center_y
            dx_m = sx_m - self.geom.center_x
            py_ds = int(round((cy_full + best_scale * (dy_m * np.cos(th) + dx_m * np.sin(th))) / ds))
            px_ds = int(round((cx_full + best_scale * (-dy_m * np.sin(th) + dx_m * np.cos(th))) / ds))
            half_b = search_ds + star_rad + 2
            y0 = max(0, py_ds - half_b)
            y1 = min(cn_ds.shape[0], py_ds + half_b + 1)
            x0 = max(0, px_ds - half_b)
            x1 = min(cn_ds.shape[1], px_ds + half_b + 1)
            if y1 - y0 <= tpl_star.shape[0] + 4 or x1 - x0 <= tpl_star.shape[1] + 4:
                continue
            box = cn_ds[y0:y1, x0:x1]
            resp_s = fftconvolve(box, tpl_star[::-1, ::-1], mode="valid")
            box_e = np.sqrt(np.maximum(1e-5, fftconvolve(box * box, np.ones_like(tpl_star), mode="valid")))
            ncc_s = resp_s / box_e
            iy, ix = np.unravel_index(np.argmax(ncc_s), ncc_s.shape)
            sc_s = float(ncc_s[iy, ix])
            if sc_s >= 0.42:
                fy = (y0 + star_rad + iy + 0.5) * ds
                fx = (x0 + star_rad + ix + 0.5) * ds
                anchor_m.append((sy_m, sx_m))
                anchor_c.append((fy, fx))

        # Quick ds=2 local refinement of compass center within ±16 full px
        ds2 = 2
        half_c = int(round(r_comp_master * best_scale)) + 40
        y0 = max(0, int(round(cy_full)) - half_c)
        y1 = min(H, int(round(cy_full)) + half_c)
        x0 = max(0, int(round(cx_full)) - half_c)
        x1 = min(W, int(round(cx_full)) + half_c)
        hc2 = ((y1 - y0) // ds2) * ds2
        wc2 = ((x1 - x0) // ds2) * ds2
        if hc2 > 60 and wc2 > 60:
            crop2 = cam_f[y0:y0 + hc2, x0:x0 + wc2].reshape(hc2 // ds2, ds2, wc2 // ds2, ds2).mean(axis=(1, 3))
            mu2 = uniform_filter(crop2, size=max(15, int(r_comp_master / ds2) | 1))
            sd2 = np.sqrt(np.maximum(1e-4, uniform_filter(crop2 * crop2, size=max(15, int(r_comp_master / ds2) | 1)) - mu2 * mu2))
            cn2 = (crop2 - mu2) / sd2
            tpl2 = _make_compass_ring_template((r_comp_master * best_scale) / ds2)
            resp2 = fftconvolve(cn2, tpl2[::-1, ::-1], mode="same")
            pk_y2, pk_x2 = np.unravel_index(np.argmax(resp2), resp2.shape)
            cy_full = y0 + (pk_y2 + 0.5) * ds2
            cx_full = x0 + (pk_x2 + 0.5) * ds2
            anchor_c[0] = (cy_full, cx_full)

            # Fine angle refinement at ds=2 (±1.2 deg step 0.08 deg) -> < 0.05 deg accuracy!
            tpl2_full = _make_compass_full_template((r_comp_master * best_scale) / ds2)
            rad2 = tpl2_full.shape[0] // 2
            py2, px2 = int(round(pk_y2)), int(round(pk_x2))
            if py2 - rad2 >= 0 and px2 - rad2 >= 0 and py2 + rad2 + 1 <= cn2.shape[0] and px2 + rad2 + 1 <= cn2.shape[1]:
                p2 = cn2[py2 - rad2:py2 + rad2 + 1, px2 - rad2:px2 + rad2 + 1]
                p2_n = p2 / max(1e-5, np.linalg.norm(p2))
                best_ang2 = best_ang
                best_ncc2 = -1.0
                for ang in np.linspace(best_ang - 1.2, best_ang + 1.2, 31):
                    rt = rotate(tpl2_full, angle=-ang, reshape=False, order=1)
                    sc2 = float(np.sum(p2_n * rt))
                    if sc2 > best_ncc2:
                        best_ncc2 = sc2
                        best_ang2 = float(ang) % 360.0
                best_ang = best_ang2

        return cy_full, cx_full, best_scale, best_ang, np.array(anchor_m), np.array(anchor_c)

    def _track_vertex_mesh(self, cam_f: np.ndarray, cy_c: float, cx_c: float,
                           scale_est: float, angle_est: float,
                           anchor_m: np.ndarray, anchor_c: np.ndarray,
                           n_workers: int = 8) -> tuple[dict, dict]:
        """
        Stage 2: 4-Wave outward Micro-Bullseye Mesh Tracking across all ~2,700 vertices.
        Automatically learns and cancels arbitrary rotation, perspective tilt, and radial lens warp.
        """
        geom = self.geom
        center_r = geom.cfg.get("center_r", geom.cfg.get("center_s"))
        center_c = geom.cfg.get("center_c", geom.cfg.get("center_s"))
        vertices = geom.layout["vertices"]
        v_master = np.array([geom.vertex_px(vr, vc) for vr, vc in vertices], dtype=np.float64)
        v_sec_dist = np.array([
            np.hypot(vr - (center_r + 0.5), vc - (center_c + 0.5)) for vr, vc in vertices
        ])

        center_m = (geom.center_y, geom.center_x)
        norm_scale = geom.disk_radius_px

        # Initial model: only use degree-2 poly if all 6 outer star anchors + center (7 pts > 6 params) survived!
        use_poly = False
        if len(anchor_m) >= 7:
            coef_init = _fit_poly2d(anchor_m, anchor_c, center_m, norm_scale, degree=2)
            res_a = np.linalg.norm(anchor_c - _eval_poly2d(anchor_m, coef_init, center_m, norm_scale, degree=2), axis=1)
            if float(np.max(res_a)) < 35.0:
                pred = _eval_poly2d(v_master, coef_init, center_m, norm_scale, degree=2)
                use_poly = True
        if not use_poly:
            th = np.deg2rad(angle_est)
            dy_m = v_master[:, 0] - center_m[0]
            dx_m = v_master[:, 1] - center_m[1]
            pred = np.column_stack([
                cy_c + scale_est * (dy_m * np.cos(th) + dx_m * np.sin(th)),
                cx_c + scale_est * (-dy_m * np.sin(th) + dx_m * np.cos(th)),
            ])

        # Pre-build micro-bullseye templates across wide Jacobian scales [0.56..1.28] step 0.04
        scale_bins = np.arange(0.56, 1.29, 0.04)
        mb_radii_dx = geom.cfg["mb_radii_dx"]
        tpl_bank = {i: _make_micro_bullseye_template(geom.dx, float(sc), mb_radii_dx) for i, sc in enumerate(scale_bins)}
        local_scales = np.full(len(vertices), scale_est, dtype=np.float64)

        detected_yx = pred.copy()
        detected_ok = np.zeros(len(vertices), dtype=bool)
        detected_score = np.zeros(len(vertices), dtype=np.float32)

        def run_wave(mask_idx, search_r, min_ncc):
            def _worker(idx):
                b_idx = int(np.clip(round((local_scales[idx] - scale_bins[0]) / 0.04), 0, len(scale_bins) - 1))
                by, bx, sc = _detect_vertex_patch(cam_f, pred[idx, 0], pred[idx, 1], tpl_bank[b_idx], search_r=search_r)
                return idx, by, bx, sc
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for idx, by, bx, sc in ex.map(_worker, mask_idx):
                    if sc >= min_ncc:
                        detected_yx[idx] = [by, bx]
                        detected_ok[idx] = True
                        detected_score[idx] = sc

        # Expanding Waves upgrading polynomial degree 2 -> 3 -> 4 -> 5 to cancel perspective + barrel warp
        max_g = max(geom.cfg.get("grid_rows", geom.cfg.get("grid_s", 15)),
                    geom.cfg.get("grid_cols", geom.cfg.get("grid_s", 15)))
        if max_g >= 75:
            waves = [
                ((v_sec_dist >= 2.0) & (v_sec_dist <= 7.0),   38, 0.35, 2, 6.0),
                ((v_sec_dist > 7.0)  & (v_sec_dist <= 11.5),  34, 0.34, 3, 5.0),
                ((v_sec_dist > 11.5) & (v_sec_dist <= 16.5),  30, 0.33, 4, 4.0),
                ((v_sec_dist > 16.5) & (v_sec_dist <= 22.5),  28, 0.32, 5, 3.0),
                ((v_sec_dist > 22.5) & (v_sec_dist <= 29.0),  28, 0.32, 5, 2.8),
                ((v_sec_dist > 29.0) & (v_sec_dist <= 35.5),  28, 0.32, 5, 2.8),
                ((v_sec_dist > 35.5) & (v_sec_dist <= 42.5),  28, 0.31, 5, 2.8),
                ((v_sec_dist > 42.5),                         30, 0.30, 5, 2.8),
            ]
        elif max_g >= 45:
            waves = [
                ((v_sec_dist >= 2.0) & (v_sec_dist <= 7.0),   38, 0.35, 2, 6.0),
                ((v_sec_dist > 7.0)  & (v_sec_dist <= 11.5),  34, 0.34, 3, 5.0),
                ((v_sec_dist > 11.5) & (v_sec_dist <= 16.5),  30, 0.33, 4, 4.0),
                ((v_sec_dist > 16.5) & (v_sec_dist <= 22.0),  28, 0.32, 5, 3.0),
                ((v_sec_dist > 22.0) & (v_sec_dist <= 26.5),  26, 0.32, 5, 2.5),
                ((v_sec_dist > 26.5),                         26, 0.32, 5, 2.5),
            ]
        elif max_g >= 17:
            waves = [
                ((v_sec_dist >= 2.0) & (v_sec_dist <= 4.3),   34, 0.35, 2, 5.5),
                ((v_sec_dist > 4.3)  & (v_sec_dist <= 6.2),   30, 0.34, 3, 4.5),
                ((v_sec_dist > 6.2)  & (v_sec_dist <= 8.2),   28, 0.32, 4, 3.5),
                ((v_sec_dist > 8.2)  & (v_sec_dist <= 9.8),   28, 0.31, 5, 2.8),
                ((v_sec_dist > 9.8),                          30, 0.30, 5, 2.8),
            ]
        elif max_g >= 13:
            waves = [
                ((v_sec_dist >= 2.0) & (v_sec_dist <= 4.3),   34, 0.35, 2, 5.5),
                ((v_sec_dist > 4.3)  & (v_sec_dist <= 6.1),   30, 0.34, 3, 4.5),
                ((v_sec_dist > 6.1)  & (v_sec_dist <= 7.3),   28, 0.32, 4, 3.5),
                ((v_sec_dist > 7.3),                          26, 0.32, 5, 2.5),
            ]
        else:
            waves = [
                ((v_sec_dist >= 1.2) & (v_sec_dist <= 3.3),   30, 0.33, 2, 5.0),
                ((v_sec_dist > 3.3)  & (v_sec_dist <= 4.5),   28, 0.32, 3, 4.0),
                ((v_sec_dist > 4.5),                          26, 0.30, 4, 3.0),
            ]
        res = np.zeros(1)
        inliers = np.array([], dtype=int)
        for cond, sr_px, min_ncc, deg, res_lim in waves:
            idx_wave = np.where(cond)[0]
            if len(idx_wave) == 0:
                continue
            run_wave(idx_wave, search_r=sr_px, min_ncc=min_ncc)
            ok = np.where(detected_ok)[0]
            min_pts = {2: 12, 3: 18, 4: 28, 5: 44}[deg]
            if len(ok) >= min_pts:
                coef = _fit_poly2d(v_master[ok], detected_yx[ok], center_m, norm_scale, degree=deg)
                res = np.linalg.norm(detected_yx[ok] - _eval_poly2d(v_master[ok], coef, center_m, norm_scale, degree=deg), axis=1)
                thr = max(res_lim, 2.5 * float(np.median(res)))
                inliers = ok[res < thr]
                if len(inliers) >= min_pts:
                    coef = _fit_poly2d(v_master[inliers], detected_yx[inliers], center_m, norm_scale, degree=deg)
                    pred = _eval_poly2d(v_master, coef, center_m, norm_scale, degree=deg)
                    eps_m = 20.0
                    py_dy = _eval_poly2d(v_master + np.array([eps_m, 0.0]), coef, center_m, norm_scale, degree=deg)
                    py_dx = _eval_poly2d(v_master + np.array([0.0, eps_m]), coef, center_m, norm_scale, degree=deg)
                    j_y = (py_dy - pred) / eps_m
                    j_x = (py_dx - pred) / eps_m
                    det_j = np.abs(j_y[:, 0] * j_x[:, 1] - j_y[:, 1] * j_x[:, 0])
                    local_scales = np.sqrt(np.maximum(0.4, det_j))

        # Final clean polynomial pruning across all detected vertices
        ok_all = np.where(detected_ok)[0]
        f_deg = 5 if len(ok_all) >= 44 else (3 if len(ok_all) >= 18 else 2)
        coef5 = _fit_poly2d(v_master[ok_all], detected_yx[ok_all], center_m, norm_scale, degree=f_deg)
        res = np.linalg.norm(detected_yx[ok_all] - _eval_poly2d(v_master[ok_all], coef5, center_m, norm_scale, degree=f_deg), axis=1)
        bad = ok_all[res > 2.5]
        detected_ok[bad] = False
        inliers = np.where(detected_ok)[0]
        f_deg = 5 if len(inliers) >= 44 else (3 if len(inliers) >= 18 else 2)
        coef5 = _fit_poly2d(v_master[inliers], detected_yx[inliers], center_m, norm_scale, degree=f_deg)
        poly_pred = _eval_poly2d(v_master, coef5, center_m, norm_scale, degree=f_deg)

        final_yx = np.where(detected_ok[:, None], detected_yx, poly_pred)
        vertex_map = {v: (final_yx[i, 0], final_yx[i, 1], bool(detected_ok[i])) for i, v in enumerate(vertices)}
        self._poly5_model = (coef5, center_m, norm_scale, f_deg)
        rms_err = float(np.sqrt(np.mean(res[res <= 2.5] ** 2)))
        return vertex_map, {
            "stars_detected": int(len(anchor_m) - 1),
            "total_vertices": len(vertices),
            "detected_vertices": int(len(inliers)),
            "occluded_or_missed": int(len(vertices) - len(inliers)),
            "poly5_fit_rms_px": round(rms_err, 3),
        }

    def decode_image(self, cam_uint8: np.ndarray, n_workers: int = 8) -> tuple[bytes, dict]:
        """Full blind decode from damaged uint8 camera photo -> exact 2 MB bytes."""
        t0 = time.time()
        cam_f = cam_uint8.astype(np.float32) / 255.0

        t_g0 = time.time()
        cy_c, cx_c, scale_est, angle_est, anchor_m, anchor_c = self._find_compass_global(cam_f)
        t_comp = time.time() - t_g0

        t_m0 = time.time()
        vertex_map, mesh_stats = self._track_vertex_mesh(
            cam_f, cy_c, cx_c, scale_est, angle_est, anchor_m, anchor_c, n_workers=n_workers
        )
        t_mesh = time.time() - t_m0
        print(f"  [Decoder] Compass=({cy_c:.1f},{cx_c:.1f}) scale={scale_est:.4f} ang={angle_est:.2f}deg | Mesh={mesh_stats} ({t_comp+t_mesh:.1f}s)", flush=True)

        # Stage 3: Rectify & Equalize (Neural HexResCNN if provided, else Pilot 2D-DFE)
        t_eq0 = time.time()
        geom = self.geom
        gcfg = geom.cfg
        total_pkts = self.codec.total_pkts
        masks = geom.sector_masks
        data_coords = masks["data_coords"]
        pilot_bits = masks["pilot_bits"]
        N_in = self.codec.ldpc.n
        dx = geom.dx
        w_sec, h_sec = geom.w_sec, geom.h_sec
        sec_rows, sec_cols = gcfg["sector_rows"], gcfg["sector_cols"]
        pr0, pr1, pc0, pc1 = gcfg["pilot_r0"], gcfg["pilot_r1"], gcfg["pilot_c0"], gcfg["pilot_c1"]

        llrs = np.zeros((total_pkts, N_in), dtype=np.float32)
        erased_hint = np.zeros(total_pkts, dtype=bool)
        pilot_mses = np.zeros(total_pkts, dtype=np.float32)
        data_sectors = geom.layout["data_sectors"]

        if self.hexcnn_net is not None:
            import torch
            from hexcnn_codec import extract_checkerboard_samples

            pad_c = 4
            h2 = 2 * (sec_rows + 2 * pad_c)
            w2 = 2 * (sec_cols + 2 * pad_c)
            iy, ix = np.mgrid[0:h2, 0:w2].astype(np.float32)
            u_grid = (((iy * 0.5) - pad_c) / float(sec_rows)).astype(np.float32)
            v_grid = (((ix * 0.5) - pad_c) / float(sec_cols)).astype(np.float32)

            rect_patches = np.zeros((total_pkts, h2, w2), dtype=np.float32)

            coef5, center_m, norm_scale, f_deg = self._poly5_model
            u_flat = (u_grid * h_sec).ravel()
            v_flat = (v_grid * w_sec).ravel()

            def rectify_sector_2x(s_idx: int):
                sr, sc = data_sectors[s_idx]
                p00, p01 = vertex_map[(sr, sc)], vertex_map[(sr, sc + 1)]
                p10, p11 = vertex_map[(sr + 1, sc)], vertex_map[(sr + 1, sc + 1)]
                if not (p00[2] or p01[2] or p10[2] or p11[2]):
                    erased_hint[s_idx] = True
                    return
                y_tl, x_tl = geom.sector_top_left_px(sr, sc)
                pts_m = np.column_stack([y_tl + u_flat, x_tl + v_flat])
                p_cam = _eval_poly2d(pts_m, coef5, center_m, norm_scale, degree=f_deg).reshape(u_grid.shape + (2,))
                map_y = p_cam[:, :, 0].astype(np.float32)
                map_x = p_cam[:, :, 1].astype(np.float32)
                y0 = max(0, int(np.floor(map_y.min())) - 3)
                y1 = min(cam_f.shape[0], int(np.ceil(map_y.max())) + 4)
                x0 = max(0, int(np.floor(map_x.min())) - 3)
                x1 = min(cam_f.shape[1], int(np.ceil(map_x.max())) + 4)
                if y1 - y0 < 32 or x1 - x0 < 32:
                    erased_hint[s_idx] = True
                    return
                crop = cam_f[y0:y1, x0:x1]
                rect_patches[s_idx] = map_coordinates(crop, [map_y - y0, map_x - x0], order=3, mode="nearest")

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(rectify_sector_2x, range(total_pkts)))

            valid_ids = np.where(~erased_hint)[0]
            self.hexcnn_net.eval()
            with torch.no_grad():
                for start in range(0, len(valid_ids), 24):
                    b_ids = valid_ids[start:start + 24]
                    t_in = torch.from_numpy(rect_patches[b_ids, None, :, :])
                    log_2x = self.hexcnn_net(t_in)
                    log_cells = extract_checkerboard_samples(log_2x, margin_cells=pad_c)[:, 0].numpy()
                    for k_i, s_idx in enumerate(b_ids):
                        g_log = log_cells[k_i]
                        # Measure pilot BER to detect torn/muddy occluded sector centers early
                        p_hard = (g_log[pr0:pr1, pc0:pc1] > 0).astype(np.uint8)
                        p_err = float(np.mean(p_hard != pilot_bits))
                        pilot_mses[s_idx] = p_err
                        if p_err > 0.30:
                            erased_hint[s_idx] = True
                            continue
                        rx_llr = (-g_log[data_coords[:, 0], data_coords[:, 1]][:N_in]).astype(np.float32)
                        whiten_idx = 0 if gcfg.get("shared_whitening", False) else s_idx
                        whiten = sector_whitening_mask(whiten_idx, len(data_coords))[:N_in]
                        sign_flip = np.where(whiten == 1, -1.0, 1.0).astype(np.float32)
                        llrs[s_idx] = np.clip(rx_llr * sign_flip, -25.0, 25.0)
        else:
            pad = 12
            rect_h = int(np.ceil(h_sec)) + 2 * pad
            rect_w = int(np.ceil(w_sec)) + 2 * pad
            yy_r, xx_r = np.mgrid[0:rect_h, 0:rect_w].astype(np.float32)
            u_grid = ((yy_r - pad) / h_sec).astype(np.float32)
            v_grid = ((xx_r - pad) / w_sec).astype(np.float32)

            def process_sector(s_idx: int):
                sr, sc = data_sectors[s_idx]
                p00 = vertex_map[(sr, sc)]
                p01 = vertex_map[(sr, sc + 1)]
                p10 = vertex_map[(sr + 1, sc)]
                p11 = vertex_map[(sr + 1, sc + 1)]
                if not (p00[2] or p01[2] or p10[2] or p11[2]):
                    erased_hint[s_idx] = True
                    return

                map_y = (1 - u_grid) * (1 - v_grid) * p00[0] + (1 - u_grid) * v_grid * p01[0] + \
                        u_grid * (1 - v_grid) * p10[0] + u_grid * v_grid * p11[0]
                map_x = (1 - u_grid) * (1 - v_grid) * p00[1] + (1 - u_grid) * v_grid * p01[1] + \
                        u_grid * (1 - v_grid) * p10[1] + u_grid * v_grid * p11[1]

                y0 = max(0, int(np.floor(map_y.min())) - 3)
                y1 = min(cam_f.shape[0], int(np.ceil(map_y.max())) + 4)
                x0 = max(0, int(np.floor(map_x.min())) - 3)
                x1 = min(cam_f.shape[1], int(np.ceil(map_x.max())) + 4)
                if y1 - y0 < 32 or x1 - x0 < 32:
                    erased_hint[s_idx] = True
                    return

                crop = cam_f[y0:y1, x0:x1]
                rect = map_coordinates(crop, [map_y - y0, map_x - x0], order=3, mode="nearest")

                _, llr_grid, mse_p = equalize_sector_patch(
                    rect, dx=dx, origin_y=float(pad), origin_x=float(pad), pilot_bits=pilot_bits,
                    illum_win=self.illum_win, ridge1=self.ridge1, ridge2=self.ridge2, dfe_gain=self.dfe_gain,
                    sector_rows=sec_rows, sector_cols=sec_cols,
                    pilot_r0=pr0, pilot_r1=pr1, pilot_c0=pc0, pilot_c1=pc1,
                )
                pilot_mses[s_idx] = mse_p
                if mse_p > 0.72:
                    erased_hint[s_idx] = True
                    return

                rx_llr = llr_grid[data_coords[:, 0], data_coords[:, 1]][:N_in]
                whiten_idx = 0 if gcfg.get("shared_whitening", False) else s_idx
                whiten = sector_whitening_mask(whiten_idx, len(data_coords))[:N_in]
                sign_flip = np.where(whiten == 1, -1.0, 1.0).astype(np.float32)
                llrs[s_idx] = rx_llr * sign_flip

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(process_sector, range(total_pkts)))
        t_eq = time.time() - t_eq0

        del cam_f
        valid_mse = pilot_mses[~erased_hint]
        print(f"  [Decoder] Equalized {total_pkts} sectors in {t_eq:.1f}s | skipped_occluded={int(np.sum(erased_hint))} | mean_pilot_mse={float(np.mean(valid_mse)) if len(valid_mse) else 1.0:.4f}", flush=True)

        # Stage 4: Parallel LDPC + CRC-32 + Outer GF(256) MDS Recovery
        t_fec0 = time.time()
        data_bytes, fec_stats = self.codec.decode(
            llrs, batch_size=64, max_iter=32, erased_hint=erased_hint, n_workers=n_workers
        )
        t_fec = time.time() - t_fec0

        valid_mse = pilot_mses[~erased_hint]
        report = {
            "compass_est": {
                "center_yx": (round(cy_c, 1), round(cx_c, 1)),
                "scale": round(scale_est, 4),
                "angle_deg": round(angle_est, 2),
            },
            "mesh_stats": mesh_stats,
            "mean_pilot_mse": round(float(np.mean(valid_mse)) if len(valid_mse) else 1.0, 4),
            "fec_stats": fec_stats,
            "timings_sec": {
                "compass_search": round(t_comp, 2),
                "bullseye_mesh": round(t_mesh, 2),
                "sector_equalize": round(t_eq, 2),
                "ldpc_mds_decode": round(t_fec, 2),
                "total_decode": round(time.time() - t0, 2),
            },
        }
        return data_bytes, report
