"""
Compass-Free Blind Multi-Tile Phone Macro Decoder (BlindTileScanner):
Enables close-up smartphone scanning of large archival AethelRect pages (500 KB - 3.5 MB)
across multiple overlapping handheld 12 MP frames WITHOUT requiring the central Tri-Ring Compass
to be visible in every tile and WITHOUT brittle full-image panorama stitching!

Pipeline per tile photo:
  1. Multi-scale ds=2 FFT Micro-Bullseye detection + 1x sub-pixel parabolic refinement
  2. Automatic 2D orthogonal lattice basis discovery + BFS/Poly-3 grid snapping -> local (lr, lc)
  3. Poly-5 interior surface fit + 4-way 90° orientation disambiguation via deterministic 18x18 pilot matrix
  4. HexResCNN (or 2D-DFE) sector equalization -> shared unwhitening -> QC-LDPC -> CRC-32 self-identifying tile_idx
  5. Aggregate valid (tile_idx -> payload) across tiles until Cauchy MDS recovers exact byte stream.
"""

import struct
import zlib
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter, map_coordinates
from scipy.signal import fftconvolve

from fec_codec import AethelFECCodec
from geometry_lattice import AethelDiskGeometry, sector_whitening_mask
from optimize_physics import equalize_sector_patch
from decoder import (
    _make_micro_bullseye_template,
    _detect_vertex_patch,
    _fit_poly2d,
    _eval_poly2d,
)


def _rotate_uv(u: np.ndarray, v: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = k % 4
    if k == 0:
        return u, v
    if k == 1:
        return 1.0 - v, u
    if k == 2:
        return 1.0 - u, 1.0 - v
    return v, 1.0 - u


class BlindTileScanner:
    """Blind compass-free multi-tile decoder for self-identifying AethelRect packets."""

    def __init__(self, dx: float = 2.50, r_black: float = 0.62, preset: str = "500kb_rect_tile", hexcnn_net=None):
        self.geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset=preset)
        if not self.geom.cfg.get("shared_whitening", False):
            raise ValueError(f"Preset {preset!r} must enable shared_whitening=True for compass-free tile scanning.")
        self.codec = AethelFECCodec(preset=preset)
        self.hexcnn_net = hexcnn_net

    def _find_tile_vertices_and_grid(self, cam_f: np.ndarray) -> tuple[dict, float, tuple]:
        """Locate all visible Micro-Bullseye vertices, discover local lattice basis, and fit Poly-5."""
        H, W = cam_f.shape
        ds = 2
        h2, w2 = (H // ds) * ds, (W // ds) * ds
        cam_ds = cam_f[:h2, :w2].reshape(h2 // ds, ds, w2 // ds, ds).mean(axis=(1, 3))

        mu = uniform_filter(cam_ds, size=23)
        sd = np.sqrt(np.maximum(1e-4, uniform_filter(cam_ds * cam_ds, size=23) - mu * mu))
        cn = (cam_ds - mu) / sd

        mb_radii = self.geom.cfg["mb_radii_dx"]
        best_sc = 1.0
        best_metric = -1.0
        best_ncc = None

        for sc in [0.78, 0.88, 0.98, 1.08, 1.18, 1.28]:
            tpl = _make_micro_bullseye_template(self.geom.dx, sc / ds, mb_radii)
            sup = (tpl != 0).astype(np.float32)
            resp = fftconvolve(cn, tpl[::-1, ::-1], mode="same")
            norm_cn = np.sqrt(np.maximum(1e-4, fftconvolve(cn * cn, sup, mode="same")))
            ncc = resp / norm_cn
            min_sep_s = max(12, int(round(0.65 * self.geom.w_sec * sc / ds)))
            pks_s = (ncc == maximum_filter(ncc, size=min_sep_s))
            pks_s[:14, :] = pks_s[-14:, :] = pks_s[:, :14] = pks_s[:, -14:] = False
            pk_vals = np.sort(ncc[pks_s])
            pk_m = float(np.mean(pk_vals[-45:])) if len(pk_vals) >= 45 else float(np.max(ncc[14:-14, 14:-14]))
            if pk_m > best_metric:
                best_metric = pk_m
                best_sc = sc
                best_ncc = ncc

        min_sep_ds = max(12, int(round(0.65 * self.geom.w_sec * best_sc / ds)))
        local_max = (best_ncc == maximum_filter(best_ncc, size=min_sep_ds)) & (best_ncc >= 0.45)
        py_ds, px_ds = np.nonzero(local_max)
        # Keep peaks safely away from boundaries
        keep = (py_ds >= 14) & (py_ds < cam_ds.shape[0] - 14) & (px_ds >= 14) & (px_ds < cam_ds.shape[1] - 14)
        py_ds, px_ds = py_ds[keep], px_ds[keep]

        # 1x sub-pixel refinement
        tpl_1x = _make_micro_bullseye_template(self.geom.dx, best_sc, mb_radii)
        pts_yx = []
        scores = []
        for y_d, x_d in zip(py_ds, px_ds):
            ry, rx, sc_1 = _detect_vertex_patch(cam_f, float(y_d * ds + 0.5), float(x_d * ds + 0.5), tpl_1x, search_r=10)
            if sc_1 >= 0.40:
                pts_yx.append((ry, rx))
                scores.append(sc_1)

        if len(pts_yx) < 16:
            raise RuntimeError(f"Only {len(pts_yx)} bullseyes detected in tile; cannot form lattice.")
        pts = np.array(pts_yx, dtype=np.float64)
        sc_arr = np.array(scores, dtype=np.float64)

        # Estimate dominant orthogonal lattice basis vectors (e0, e1) from nearest neighbor pairs
        nom_step = self.geom.w_sec * best_sc
        d_mat = pts[:, None, :] - pts[None, :, :]
        dist_m = np.hypot(d_mat[:, :, 0], d_mat[:, :, 1])
        pair_y, pair_x = np.nonzero((dist_m > 0.78 * nom_step) & (dist_m < 1.24 * nom_step))
        vecs = d_mat[pair_y, pair_x]  # (M, 2)
        if len(vecs) < 12:
            raise RuntimeError("Insufficient nearest-neighbor bullseye pairs to lock lattice basis.")

        angs = np.mod(np.arctan2(vecs[:, 0], vecs[:, 1]), np.pi / 2.0)
        hist, edges = np.histogram(angs, bins=90, range=(0.0, np.pi / 2.0))
        theta0 = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])

        # Vector near theta0 (or theta0 + pi) -> enforce one canonical quadrant [0, pi/2) for e0
        ang_full = np.arctan2(vecs[:, 0], vecs[:, 1])
        d_th0 = np.abs(np.arctan2(np.sin(ang_full - theta0), np.cos(ang_full - theta0)))
        e0 = np.median(vecs[d_th0 < 0.22], axis=0)
        # Rotate e0 CCW in (y, x) screen coords -> e1_target = (-e0_x, e0_y)? Wait: check right-handed (y,x):
        # For e0 = (dy=260, dx=0) pointing down, e1 pointing right is (dy=0, dx=260) = (-e0[1], e0[0]) -> 260*260 - 0 > 0!
        # General: e0 = (dy, dx), right-hand perp (+90 deg): (-dx, dy)? Wait check: (dy, dx) -> (-dx, dy) if dy=0,dx=260 -> (-260, 0) pointing up ->
        # Check cross: det([e0; e1]) = dy*dy - dx*(-dx) = dy^2 + dx^2 > 0!Wait:
        # e0 = (0, 260) [theta0=0, pointing right], e1 = (-260, 0) [pointing up], cross = 0*0 - 260*(-260) = +67600 > 0, WHICH MATCHES master?!
        # NO! Master row+ is DOWN (1, 0), col+ is RIGHT (0, 1) -> det([row+; col+]) = 1*1 - 0*0 = +1! Wait: row->col is CW on screen!
        # Let's check with e0=(1,0) down, col+=(0,1) right:
        # e1 = (-e0_x, e0_y)? Wait: if e0=(0,1) right, rotated +90 deg CW on screen is DOWN (1,0): (e0_x, -e0_y)!
        # Check cross product det([e0; e1_cw]): e0_y*e1_x - e0_x*e1_y = 0*(-0) - 1*1 = -1 < 0!
        # Wait: let's check directly: e0_cw(y,x) = (e0_x, -e0_y)!
        # Check: if e0=(1,0) down -> (0,-1) left!Wait: (1,0) -> (0,-1) is CW on screen! And if e0=(0,1) right -> (1,0) down! CW on screen!
        # Look at master row+(1,0) and col+(0,1): from row+(DOWN) to col+(RIGHT) is COUNTER-CLOCKWISE (-90 deg) on screen!
        # And CCW in (y-down, x-right) is (e0_y, e0_x) -> (e0_x, -e0_y)? Test (0,1)->(1,0) CW, so CCW is (-e0_x, e0_y)!
        # Test (-e0_x, e0_y): on (1,0) [DOWN] -> (-0, 1) = (0, 1) [RIGHT]! YES!! Down -> Right!
        # On (0,1) [RIGHT] -> (-1, 0) [UP]! YES!! Right -> Up! Cross product = e0_y^2 + e0_x^2 > 0 ALWAYS!
        e1_guess = np.array([-e0[1], e0[0]], dtype=np.float64)
        ang1 = np.arctan2(e1_guess[0], e1_guess[1])
        d_th1 = np.abs(np.arctan2(np.sin(ang_full - ang1), np.cos(ang_full - ang1)))
        e1 = np.median(vecs[d_th1 < 0.22], axis=0) if np.sum(d_th1 < 0.22) >= 4 else e1_guess

        # Pick central highest-quality vertex as local grid anchor (0, 0)
        cy_t, cx_t = H * 0.5, W * 0.5
        d_ctr = np.hypot(pts[:, 0] - cy_t, pts[:, 1] - cx_t)
        seed_idx = int(np.argmin(d_ctr + 200.0 * (1.0 - sc_arr)))

        assigned = {seed_idx: (0, 0)}
        grid_to_idx = {(0, 0): seed_idx}
        queue = [seed_idx]
        snap_tol = 0.28 * np.linalg.norm(e0)

        while queue:
            u = queue.pop(0)
            lr, lc = assigned[u]
            pu = pts[u]
            for dr, dc, step_v in [(1, 0, e0), (-1, 0, -e0), (0, 1, e1), (0, -1, -e1)]:
                cand = (lr + dr, lc + dc)
                if cand in grid_to_idx:
                    continue
                pred_p = pu + step_v
                dists = np.hypot(pts[:, 0] - pred_p[0], pts[:, 1] - pred_p[1])
                nb = int(np.argmin(dists))
                if dists[nb] < snap_tol and nb not in assigned:
                    assigned[nb] = cand
                    grid_to_idx[cand] = nb
                    queue.append(nb)

        # Iterative Poly-2 -> Poly-3 -> Poly-5 snap across ALL detected vertices to cover outer barrel edges
        l_pts = np.array([[lr * self.geom.h_sec, lc * self.geom.w_sec] for lr, lc in assigned.values()], dtype=np.float64)
        c_pts = np.array([pts[i] for i in assigned.keys()], dtype=np.float64)
        center_l = (0.0, 0.0)
        norm_l = max(H, W) * 0.5 / best_sc

        deg = 3 if len(c_pts) >= 24 else 2
        coef = _fit_poly2d(l_pts, c_pts, center_l, norm_l, degree=deg)
        # Re-snap any missed vertices using extrapolated Poly-3
        min_r = min(r for r, _ in grid_to_idx) - 2
        max_r = max(r for r, _ in grid_to_idx) + 2
        min_c = min(c for _, c in grid_to_idx) - 2
        max_c = max(c for _, c in grid_to_idx) + 2
        cand_rc = [(r, c) for r in range(min_r, max_r + 1) for c in range(min_c, max_c + 1) if (r, c) not in grid_to_idx]
        if cand_rc:
            cand_m = np.array([[r * self.geom.h_sec, c * self.geom.w_sec] for r, c in cand_rc], dtype=np.float64)
            cand_p = _eval_poly2d(cand_m, coef, center_l, norm_l, degree=deg)
            for (r, c), cp in zip(cand_rc, cand_p):
                if 10 < cp[0] < H - 10 and 10 < cp[1] < W - 10:
                    dists = np.hypot(pts[:, 0] - cp[0], pts[:, 1] - cp[1])
                    nb = int(np.argmin(dists))
                    if dists[nb] < 0.22 * np.linalg.norm(e0) and nb not in assigned:
                        assigned[nb] = (r, c)
                        grid_to_idx[(r, c)] = nb

        l_pts = np.array([[lr * self.geom.h_sec, lc * self.geom.w_sec] for lr, lc in assigned.values()], dtype=np.float64)
        c_pts = np.array([pts[i] for i in assigned.keys()], dtype=np.float64)
        f_deg = 5 if len(c_pts) >= 48 else (3 if len(c_pts) >= 20 else 2)
        coef_f = _fit_poly2d(l_pts, c_pts, center_l, norm_l, degree=f_deg)
        res = np.linalg.norm(c_pts - _eval_poly2d(l_pts, coef_f, center_l, norm_l, degree=f_deg), axis=1)
        inl = res < 2.2
        if int(np.sum(inl)) >= 20:
            l_pts = l_pts[inl]
            c_pts = c_pts[inl]
            f_deg = 5 if len(c_pts) >= 48 else 3
            coef_f = _fit_poly2d(l_pts, c_pts, center_l, norm_l, degree=f_deg)
            res = np.linalg.norm(c_pts - _eval_poly2d(l_pts, coef_f, center_l, norm_l, degree=f_deg), axis=1)
        rms = float(np.sqrt(np.mean(res ** 2)))

        # Complete candidate local sectors where all 4 projected corners sit cleanly inside camera image
        r_vals = [r for r, _ in assigned.values()]
        c_vals = [c for _, c in assigned.values()]
        local_sectors = []
        for r in range(min(r_vals), max(r_vals)):
            for c in range(min(c_vals), max(c_vals)):
                # Verify all 4 corners fit cleanly inside image bounds
                corners_m = np.array([
                    [r * self.geom.h_sec, c * self.geom.w_sec],
                    [r * self.geom.h_sec, (c + 1) * self.geom.w_sec],
                    [(r + 1) * self.geom.h_sec, c * self.geom.w_sec],
                    [(r + 1) * self.geom.h_sec, (c + 1) * self.geom.w_sec],
                ], dtype=np.float64)
                corners_p = _eval_poly2d(corners_m, coef_f, center_l, norm_l, degree=f_deg)
                if np.all((corners_p[:, 0] >= 12) & (corners_p[:, 0] <= H - 12) & (corners_p[:, 1] >= 12) & (corners_p[:, 1] <= W - 12)):
                    # Must also have at least 2 directly observed corner bullseyes to stay crisp!
                    obs = sum(1 for dc_r in (0, 1) for dc_c in (0, 1) if (r + dc_r, c + dc_c) in grid_to_idx)
                    if obs >= 2:
                        local_sectors.append((r, c))

        return {"n_vertices": len(c_pts), "poly_rms_px": round(rms, 3), "n_sectors": len(local_sectors)}, best_sc, (local_sectors, coef_f, center_l, norm_l, f_deg)

    def _resolve_4way_rotation(self, cam_f: np.ndarray, local_sectors: list, poly_model: tuple) -> int:
        """Correlate deterministic 18x18 (or 8x8) pilot patch across 4 90° orientations -> pick true k."""
        coef_f, center_l, norm_l, f_deg = poly_model
        gcfg = self.geom.cfg
        sec_rows, sec_cols = gcfg["sector_rows"], gcfg["sector_cols"]
        pr0, pr1, pc0, pc1 = gcfg["pilot_r0"], gcfg["pilot_r1"], gcfg["pilot_c0"], gcfg["pilot_c1"]
        pilot_signed = 2.0 * self.geom.sector_masks["pilot_bits"].astype(np.float32) - 1.0  # -1=black, +1=white

        # Sample up to 9 central candidate sectors
        if not local_sectors:
            return 0
        arr_rc = np.array(local_sectors)
        d_m = np.hypot(arr_rc[:, 0] - np.mean(arr_rc[:, 0]), arr_rc[:, 1] - np.mean(arr_rc[:, 1]))
        probe_secs = [local_sectors[i] for i in np.argsort(d_m)[:9]]

        rr, cc = np.mgrid[pr0:pr1, pc0:pc1].astype(np.float32)
        u_p = rr / float(sec_rows)
        # Note hex odd-row +0.5*dx shift
        v_p = (cc + (rr % 2) * 0.5) / float(sec_cols)

        scores_k = []
        for k in range(4):
            ur, vr = _rotate_uv(u_p, v_p, k)
            corrs = []
            for r, c in probe_secs:
                pts_m = np.column_stack([
                    ((r + ur) * self.geom.h_sec).ravel(),
                    ((c + vr) * self.geom.w_sec).ravel(),
                ])
                p_cam = _eval_poly2d(pts_m, coef_f, center_l, norm_l, degree=f_deg)
                vals = map_coordinates(cam_f, [p_cam[:, 0], p_cam[:, 1]], order=1, mode="nearest").reshape(rr.shape)
                vn = (vals - float(np.mean(vals))) / max(1e-4, float(np.std(vals)))
                corrs.append(float(np.mean(vn * pilot_signed)))
            # Take top 3 median so occluded/compass sector can't skew
            scores_k.append(float(np.median(np.sort(corrs)[-3:])))
        return int(np.argmax(scores_k))

    def scan_tile(self, cam_uint8: np.ndarray, collected_pkts: dict[int, bytes], n_workers: int = 8) -> dict:
        """Scan one blind close-up frame and pour all CRC-verified (pkt_id -> payload) into collected_pkts."""
        t0 = time.time()
        cam_f = cam_uint8.astype(np.float32) / 255.0
        mesh_info, sc_est, (local_secs, coef_f, center_l, norm_l, f_deg) = self._find_tile_vertices_and_grid(cam_f)
        k_rot = self._resolve_4way_rotation(cam_f, local_secs, (coef_f, center_l, norm_l, f_deg))

        gcfg = self.geom.cfg
        sec_rows, sec_cols = gcfg["sector_rows"], gcfg["sector_cols"]
        pr0, pr1, pc0, pc1 = gcfg["pilot_r0"], gcfg["pilot_r1"], gcfg["pilot_c0"], gcfg["pilot_c1"]
        data_coords = self.geom.sector_masks["data_coords"]
        pilot_bits = self.geom.sector_masks["pilot_bits"]
        N_in = self.codec.ldpc.n
        whiten = sector_whitening_mask(0, len(data_coords))[:N_in]
        sign_flip = np.where(whiten == 1, -1.0, 1.0).astype(np.float32)

        n_loc = len(local_secs)
        llrs_tile = np.zeros((n_loc, N_in), dtype=np.float32)
        valid_mask = np.ones(n_loc, dtype=bool)

        if self.hexcnn_net is not None and n_loc > 0:
            import torch
            from hexcnn_codec import extract_checkerboard_samples

            pad_c = 4
            h2, w2 = 2 * (sec_rows + 2 * pad_c), 2 * (sec_cols + 2 * pad_c)
            iy, ix = np.mgrid[0:h2, 0:w2].astype(np.float32)
            u_grid = ((iy * 0.5) - pad_c) / float(sec_rows)
            v_grid = ((ix * 0.5) - pad_c) / float(sec_cols)
            ur_g, vr_g = _rotate_uv(u_grid, v_grid, k_rot)

            rect_patches = np.zeros((n_loc, h2, w2), dtype=np.float32)

            def rectify_local(idx: int):
                r, c = local_secs[idx]
                pts_m = np.column_stack([
                    ((r + ur_g) * self.geom.h_sec).ravel(),
                    ((c + vr_g) * self.geom.w_sec).ravel(),
                ])
                p_cam = _eval_poly2d(pts_m, coef_f, center_l, norm_l, degree=f_deg).reshape(h2, w2, 2)
                my, mx = p_cam[:, :, 0].astype(np.float32), p_cam[:, :, 1].astype(np.float32)
                y0 = max(0, int(np.floor(my.min())) - 3)
                y1 = min(cam_f.shape[0], int(np.ceil(my.max())) + 4)
                x0 = max(0, int(np.floor(mx.min())) - 3)
                x1 = min(cam_f.shape[1], int(np.ceil(mx.max())) + 4)
                if y1 - y0 < 32 or x1 - x0 < 32:
                    valid_mask[idx] = False
                    return
                rect_patches[idx] = map_coordinates(cam_f[y0:y1, x0:x1], [my - y0, mx - x0], order=3, mode="nearest")

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(rectify_local, range(n_loc)))

            cand_ids = np.where(valid_mask)[0]
            self.hexcnn_net.eval()
            with torch.no_grad():
                for start in range(0, len(cand_ids), 24):
                    b_ids = cand_ids[start:start + 24]
                    log_2x = self.hexcnn_net(torch.from_numpy(rect_patches[b_ids, None]))
                    log_cells = extract_checkerboard_samples(log_2x, margin_cells=pad_c)[:, 0].numpy()
                    for k_i, l_idx in enumerate(b_ids):
                        g_log = log_cells[k_i]
                        if float(np.mean((g_log[pr0:pr1, pc0:pc1] > 0) != pilot_bits)) > 0.30:
                            valid_mask[l_idx] = False
                            continue
                        rx_llr = (-g_log[data_coords[:, 0], data_coords[:, 1]][:N_in]).astype(np.float32)
                        llrs_tile[l_idx] = np.clip(rx_llr * sign_flip, -25.0, 25.0)
        elif n_loc > 0:
            # Closed-form 2D-DFE fallback
            pad = 12
            rh = int(np.ceil(self.geom.h_sec)) + 2 * pad
            rw = int(np.ceil(self.geom.w_sec)) + 2 * pad
            yr, xr = np.mgrid[0:rh, 0:rw].astype(np.float32)
            u_g = (yr - pad) / self.geom.h_sec
            v_g = (xr - pad) / self.geom.w_sec
            ur_g, vr_g = _rotate_uv(u_g, v_g, k_rot)

            def process_dfe(idx: int):
                r, c = local_secs[idx]
                pts_m = np.column_stack([
                    ((r + ur_g) * self.geom.h_sec).ravel(),
                    ((c + vr_g) * self.geom.w_sec).ravel(),
                ])
                p_cam = _eval_poly2d(pts_m, coef_f, center_l, norm_l, degree=f_deg).reshape(rh, rw, 2)
                my, mx = p_cam[:, :, 0].astype(np.float32), p_cam[:, :, 1].astype(np.float32)
                y0, y1 = max(0, int(np.floor(my.min())) - 3), min(cam_f.shape[0], int(np.ceil(my.max())) + 4)
                x0, x1 = max(0, int(np.floor(mx.min())) - 3), min(cam_f.shape[1], int(np.ceil(mx.max())) + 4)
                if y1 - y0 < 32 or x1 - x0 < 32:
                    valid_mask[idx] = False
                    return
                rect = map_coordinates(cam_f[y0:y1, x0:x1], [my - y0, mx - x0], order=3, mode="nearest")
                _, llr_g, mse_p = equalize_sector_patch(
                    rect, dx=self.geom.dx, origin_y=float(pad), origin_x=float(pad), pilot_bits=pilot_bits,
                    illum_win=15, ridge1=1.05, ridge2=9.46, dfe_gain=1.57,
                    sector_rows=sec_rows, sector_cols=sec_cols, pilot_r0=pr0, pilot_r1=pr1, pilot_c0=pc0, pilot_c1=pc1,
                )
                if mse_p > 0.72:
                    valid_mask[idx] = False
                    return
                llrs_tile[idx] = llr_g[data_coords[:, 0], data_coords[:, 1]][:N_in] * sign_flip

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                list(ex.map(process_dfe, range(n_loc)))

        # LDPC decode + CRC-32 validation -> collect verified tile_idx packets
        valid_ids = np.where(valid_mask)[0]
        crc_ok = 0
        new_unique = 0
        if len(valid_ids) > 0:
            dec_u = self.codec.ldpc.decode_llr_batch(llrs_tile[valid_ids], max_iter=28)
            frame_bits = self.codec.frame_bits
            dec_bytes = np.packbits(dec_u[:, :frame_bits], axis=1)
            for row_b in dec_bytes:
                raw = row_b.tobytes()
                body = raw[:-4]
                crc_rx = struct.unpack(">I", raw[-4:])[0]
                if (zlib.crc32(body) & 0xFFFFFFFF) == crc_rx:
                    pkt_id = struct.unpack(">H", body[:2])[0]
                    if pkt_id < self.codec.total_pkts:
                        crc_ok += 1
                        if pkt_id not in collected_pkts:
                            collected_pkts[pkt_id] = body[2:]
                            new_unique += 1

        return {
            "scale_est": round(sc_est, 3),
            "rot_quadrant": k_rot * 90,
            "mesh": mesh_info,
            "local_sectors_tried": int(len(valid_ids)),
            "crc_passed_in_tile": crc_ok,
            "new_unique_pkts": new_unique,
            "total_collected": len(collected_pkts),
            "time_sec": round(time.time() - t0, 2),
        }

    def reconstruct_from_bag(self, collected_pkts: dict[int, bytes]) -> tuple[bytes, dict]:
        """Reconstruct full payload from accumulated tile_idx dictionary using outer Cauchy MDS."""
        num_s = self.codec.num_stripes
        k_out = self.codec.k_out
        n_out = self.codec.n_out
        p_b = self.codec.payload_bytes_per_pkt
        total_data = self.codec.total_data_pkts

        out_data = np.zeros((total_data, p_b), dtype=np.uint8)
        per_stripe_have = []
        for s in range(num_s):
            pkts_s = np.zeros((n_out, p_b), dtype=np.uint8)
            valid_s = np.zeros(n_out, dtype=bool)
            for j in range(n_out):
                t_idx = j * num_s + s
                if t_idx in collected_pkts:
                    pkts_s[j] = np.frombuffer(collected_pkts[t_idx], dtype=np.uint8)
                    valid_s[j] = True
            have_s = int(np.sum(valid_s))
            per_stripe_have.append(have_s)
            if have_s < k_out:
                raise RuntimeError(f"Stripe {s} needs {k_out} unique packets, only captured {have_s} across scanned tiles.")
            decoded_s = self.codec.mds.decode_stripe(pkts_s, valid_s)
            out_data[s::num_s] = decoded_s

        return out_data.tobytes(), {
            "total_packets": self.codec.total_pkts,
            "collected_unique": len(collected_pkts),
            "min_stripe_packets": min(per_stripe_have),
            "max_stripe_packets": max(per_stripe_have),
            "required_per_stripe": k_out,
        }
