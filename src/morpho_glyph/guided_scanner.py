"""
Closed-Loop Shape-Aware Guided Camera Acquisition & Decoder Handoff (`GuidedMorphoSystem`)
Implements the complete user-guided end-to-end pipeline:

  1. OVERVIEW SHAPE SCOUT (`detect_shape_and_plan`):
     - User aims phone from far overview distance; system automatically detects the code's
       2D lattice geometry (S_H x S_W sectors) and measures pixels-per-shape (`glyph_cam_px`).
     - Decides automatically whether:
         * `SINGLE_SHOT`: shapes are already crisp (>= 5.6 px/shape, e.g. 28 KB card) -> decodes immediately!
         * `MULTI_SHOT_GUIDED`: shapes are too small in overview (e.g. 250 KB book sheet at ~2.6 px/shape)
           -> computes exact zoom-in distance multiplier (`move 2.3x closer`), optimal target sweep
           grid (e.g. 3 x 3 targets), and guides user step by step.

  2. REAL-TIME VIEWFINDER GATE & AR GUIDANCE LOOP (`GuidedCaptureController`):
     - Checks candidate frames BEFORE expensive decoding: rejects frames that are too far
       (< 5.4 px/shape -> prompts "MOVE CLOSER") or too zoomed in (> 9.5 px/shape -> prompts "MOVE BACK").
     - Uses BlindMorphoTileScanner on accepted close-up frames -> recovers CRC-32 self-identifying
       packets -> maps decoded packet coordinates `(sr, sc)` back onto the overview progress map ->
       steers user to the exact remaining uncovered cluster centroid -> STOPS EARLY as soon as all
       Cauchy MDS stripes reach >= K_OUT packets!

  3. FINAL DECODER HANDOFF (`handoff_and_decode`):
     - Reconstructs exact byte payload + verifies SHA-256 -> returns complete file & telemetry.
"""

import io
import sys
import time
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter, maximum_filter, map_coordinates
from scipy.signal import fftconvolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT / "aethel_disk") not in sys.path:
    sys.path.insert(0, str(SRC_ROOT / "aethel_disk"))
if str(SRC_ROOT / "morpho_glyph") not in sys.path:
    sys.path.insert(0, str(SRC_ROOT / "morpho_glyph"))

from neural_glyph_codec import MorphoGlyphNet
from morpho_decoder import _make_micro_eyespot_tpl, _detect_eyespot, _fit_poly, _eval_poly
from run_tile_sweep_test import capture_closeup_12mp_tile
from run_morpho_multishot_250kb import (
    G_SEC, CAM_SZ, P_SCALE, SEC_CAM_PX, SEC_PRT_PX, MARGIN_PRT,
    MorphoRect250KBFEC, BlindMorphoTileScanner, build_morpho_rect_mask,
    render_morpho_rect_250kb, TOTAL_PKTS as PKTS_250KB, K_OUT as K_OUT_250,
    NUM_STRIPES as STRIPES_250, PAYLOAD_BYTES as PAYLOAD_250, S_H as SH_250, S_W as SW_250,
)
from run_morpho_28kb_realworld import (
    MorphoRectScalableFEC, render_morpho_rect, simulate_realworld_camera,
    blind_decode_morpho_photo, PAYLOAD_BYTES as PAYLOAD_28,
)


def _find_grid_extent_from_eyespot_fft(cam_u8: np.ndarray, step_scales: list[float]) -> dict:
    """Fast shape scout: locates Micro-Eyespot lattice spacing, grid bounds (S_H x S_W), and glyph pixel size."""
    cam_f = cam_u8.astype(np.float32) / 255.0
    H, W = cam_f.shape

    # Evaluate on 2x downsampled working buffer (handles scales 0.36..1.50 cleanly)
    ds = 2
    h2, w2 = (H // ds) * ds, (W // ds) * ds
    cam_ds = cam_f[:h2, :w2].reshape(h2 // ds, ds, w2 // ds, ds).mean(axis=(1, 3))
    mu = uniform_filter(cam_ds, size=21)
    sd = np.sqrt(np.maximum(1e-4, uniform_filter(cam_ds * cam_ds, size=21) - mu * mu))
    cn = (cam_ds - mu) / sd

    best_sc, best_metric, best_ncc = 1.0, -1.0, None
    for sc in step_scales:
        # Adaptive template down to far-overview scales (~0.40x nominal -> ~6 px eye radius at 1x, 3 px at ds=2)
        tpl = _make_micro_eyespot_tpl(max(0.18, sc / ds))
        sup = (tpl != 0).astype(np.float32)
        resp = fftconvolve(cn, tpl[::-1, ::-1], mode="same")
        norm_cn = np.sqrt(np.maximum(1e-4, fftconvolve(cn * cn, sup, mode="same")))
        ncc = resp / norm_cn
        min_sep_s = max(9, int(round(0.65 * SEC_CAM_PX * sc / ds)))
        pks_s = (ncc == maximum_filter(ncc, size=min_sep_s))
        pks_s[:8, :] = pks_s[-8:, :] = pks_s[:, :8] = pks_s[:, -8:] = False
        pk_vals = np.sort(ncc[pks_s])
        top_n = min(len(pk_vals), 40)
        pk_m = float(np.mean(pk_vals[-top_n:])) if top_n >= 8 else -1.0
        if pk_m > best_metric:
            best_metric, best_sc, best_ncc = pk_m, sc, ncc

    if best_ncc is None or best_metric < 0.28:
        raise RuntimeError(f"Shape detection failed (peak NCC={best_metric:.3f}). Move phone closer or improve framing.")

    min_sep_ds = max(9, int(round(0.65 * SEC_CAM_PX * best_sc / ds)))
    local_max = (best_ncc == maximum_filter(best_ncc, size=min_sep_ds)) & (best_ncc >= 0.28)
    py_ds, px_ds = np.nonzero(local_max)
    keep = (py_ds >= 6) & (py_ds < cam_ds.shape[0] - 6) & (px_ds >= 6) & (px_ds < cam_ds.shape[1] - 6)
    pts = np.column_stack([py_ds[keep] * ds + 0.5, px_ds[keep] * ds + 0.5]).astype(np.float64)

    # Pairwise orthogonal lattice step -> actual measured cam px per sector & per 4-bit glyph!
    nom_step = SEC_CAM_PX * best_sc
    d_mat = pts[:, None, :] - pts[None, :, :]
    dist_m = np.hypot(d_mat[:, :, 0], d_mat[:, :, 1])
    py, px = np.nonzero((dist_m > 0.72 * nom_step) & (dist_m < 1.28 * nom_step))
    vecs = d_mat[py, px]
    angs = np.mod(np.arctan2(vecs[:, 0], vecs[:, 1]), np.pi / 2.0)
    hist, edges = np.histogram(angs, bins=90, range=(0.0, np.pi / 2.0))
    theta0 = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])

    ang_f = np.arctan2(vecs[:, 0], vecs[:, 1])
    e0 = np.median(vecs[np.abs(np.arctan2(np.sin(ang_f - theta0), np.cos(ang_f - theta0))) < 0.25], axis=0)
    e1_g = np.array([-e0[1], e0[0]], dtype=np.float64)
    ang1 = np.arctan2(e1_g[0], e1_g[1])
    d_th1 = np.abs(np.arctan2(np.sin(ang_f - ang1), np.cos(ang_f - ang1)))
    e1 = np.median(vecs[d_th1 < 0.25], axis=0) if np.sum(d_th1 < 0.25) >= 4 else e1_g

    sector_cam_px = float(0.5 * (np.linalg.norm(e0) + np.linalg.norm(e1)))
    glyph_cam_px = sector_cam_px / float(G_SEC)

    # Grow connected BFS lattice from centermost anchor to ignore any spurious noise peaks outside sheet
    d_ctr = np.hypot(pts[:, 0] - H * 0.5, pts[:, 1] - W * 0.5)
    seed_i = int(np.argmin(d_ctr))
    assigned = {seed_i: (0, 0)}
    grid_map = {(0, 0): seed_i}
    q = [seed_i]
    tol = 0.34 * sector_cam_px
    while q:
        u = q.pop(0)
        lr, lc = assigned[u]
        pu = pts[u]
        for dr, dc, sv in [(1, 0, e0), (-1, 0, -e0), (0, 1, e1), (0, -1, -e1)]:
            cand = (lr + dr, lc + dc)
            if cand in grid_map:
                continue
            dists = np.hypot(pts[:, 0] - (pu[0] + sv[0]), pts[:, 1] - (pu[1] + sv[1]))
            nb = int(np.argmin(dists))
            if dists[nb] < tol and nb not in assigned:
                assigned[nb] = cand
                grid_map[cand] = nb
                q.append(nb)

    coords = np.array(list(assigned.values()), dtype=int)
    valid_pts = pts[list(assigned.keys())]
    span_r = int(coords[:, 0].max() - coords[:, 0].min())
    span_c = int(coords[:, 1].max() - coords[:, 1].min())
    s_h, s_w = min(span_r, span_c), max(span_r, span_c)

    return {
        "image_hw": [H, W],
        "n_vertices_seen": int(len(valid_pts)),
        "pts_yx": valid_pts,
        "coords_rc": coords,
        "bbox_cam_yx": [
            [float(valid_pts[:, 0].min()), float(valid_pts[:, 1].min())],
            [float(valid_pts[:, 0].max()), float(valid_pts[:, 1].max())],
        ],
        "measured_sector_cam_px": round(sector_cam_px, 2),
        "measured_glyph_cam_px": round(glyph_cam_px, 3),
        "estimated_sectors_h": int(s_h),
        "estimated_sectors_w": int(s_w),
        "estimated_total_sectors": int(s_h * s_w),
        "peak_ncc": round(best_metric, 3),
    }


def detect_shape_and_plan(overview_u8: np.ndarray, sensor_hw: tuple[int, int] = (3000, 4000)) -> dict:
    """
    Stage 1: Inspect the user's overview photo, detect the code's grid geometry & physical glyph size,
    and decide automatically whether 1 shot suffices or how many close-ups at what distance are needed.
    """
    t0 = time.time()
    scout = _find_grid_extent_from_eyespot_fft(
        overview_u8,
        step_scales=[0.36, 0.44, 0.54, 0.68, 0.85, 1.05, 1.25],
    )
    g_px = scout["measured_glyph_cam_px"]
    s_h = scout["estimated_sectors_h"]
    s_w = scout["estimated_sectors_w"]
    total_sec = s_h * s_w
    est_kb = round(total_sec * 0.72 * PAYLOAD_250 / 1024.0, 1)

    target_glyph_px = 6.0  # MorphoGlyphNet's verified sweet spot (6x6 cam px/shape)
    H_s, W_s = sensor_hw

    if g_px >= 5.5:
        plan = {
            "mode": "SINGLE_SHOT",
            "shots_needed": 1,
            "zoom_multiplier": 1.0,
            "target_glyph_cam_px": round(g_px, 2),
            "guidance_grid": [1, 1],
            "target_centers_norm": [(0.5, 0.5)],
            "user_instruction": (
                f"Shape locked ({s_h}x{s_w} sectors, ~{est_kb} KB). Distance is already crisp "
                f"({g_px:.1f} px/shape >= 5.5) -> 1 shot is enough! Decoding directly."
            ),
        }
    else:
        zoom_factor = target_glyph_px / max(0.5, g_px)
        target_sec_px = G_SEC * target_glyph_px  # ~180 cam px/sector
        # Safe unclipped usable sectors per close-up frame (~80% usable FOV leaving edge safety)
        vis_r = max(4.0, (H_s / target_sec_px) * 0.80)
        vis_c = max(4.0, (W_s / target_sec_px) * 0.80)
        step_r = max(1.0, vis_r * 0.68)  # >= 32% overlap between consecutive sweeps!
        step_c = max(1.0, vis_c * 0.68)
        n_rows = int(np.ceil(max(1.0, s_h - vis_r) / step_r)) + 1
        n_cols = int(np.ceil(max(1.0, s_w - vis_c) / step_c)) + 1
        centers = []
        r_vals = np.linspace(0.24, 0.76, n_rows) if n_rows > 1 else [0.5]
        c_vals = np.linspace(0.24, 0.76, n_cols) if n_cols > 1 else [0.5]
        for rn in r_vals:
            for cn in c_vals:
                centers.append((round(float(rn), 3), round(float(cn), 3)))

        plan = {
            "mode": "MULTI_SHOT_GUIDED",
            "shots_needed": int(n_rows * n_cols),
            "zoom_multiplier": round(float(zoom_factor), 2),
            "target_glyph_cam_px": target_glyph_px,
            "guidance_grid": [n_rows, n_cols],
            "target_centers_norm": centers,
            "user_instruction": (
                f"Shape locked ({s_h}x{s_w} sectors, ~{est_kb} KB). Glyphs are currently "
                f"{g_px:.2f} px (need ~6.0 px): Move camera {zoom_factor:.1f}x CLOSER "
                f"and take up to {n_rows}x{n_cols} = {n_rows*n_cols} guided overlapping close-ups!"
            ),
        }

    return {
        "scout": {
            "n_vertices_seen": scout["n_vertices_seen"],
            "bbox_cam_yx": scout["bbox_cam_yx"],
            "measured_sector_cam_px": scout["measured_sector_cam_px"],
            "measured_glyph_cam_px": scout["measured_glyph_cam_px"],
            "estimated_grid": [s_h, s_w],
            "estimated_payload_kb": est_kb,
            "time_sec": round(time.time() - t0, 2),
        },
        "plan": plan,
    }


class GuidedCaptureController:
    """
    Stage 2: Closed-loop phone viewfinder controller.
    Validates each shot's distance BEFORE heavy decoding, tracks collected packet map `(S_H x S_W)`,
    stops early as soon as MDS recovery is guaranteed, and points user to uncovered zones!
    """

    def __init__(self, net: MorphoGlyphNet, fec: MorphoRect250KBFEC, mask: dict, s_h: int, s_w: int):
        self.net = net
        self.fec = fec
        self.mask = mask
        self.s_h = s_h
        self.s_w = s_w
        self.scanner = BlindMorphoTileScanner(net=net, fec=fec, mask=mask)
        self.collected_pkts: dict[int, np.ndarray] = {}
        self.coverage_map = np.zeros((s_h, s_w), dtype=bool)
        self.history = []

    def check_distance_gate(self, frame_u8: np.ndarray) -> tuple[bool, float, str]:
        """Fast 0.5s viewfinder check: tells user MOVE_CLOSER / MOVE_BACK / DISTANCE_OK before decoding."""
        # Fast center 1200x1600 crop check -> runs in ~0.4s even on 12 MP frames!
        H, W = frame_u8.shape
        y0, y1 = max(0, H // 2 - 600), min(H, H // 2 + 600)
        x0, x1 = max(0, W // 2 - 800), min(W, W // 2 + 800)
        scout = _find_grid_extent_from_eyespot_fft(
            frame_u8[y0:y1, x0:x1],
            step_scales=[0.52, 0.68, 0.85, 1.00, 1.15, 1.35],
        )
        g_px = scout["measured_glyph_cam_px"]
        if g_px < 5.3:
            need_z = 6.0 / g_px
            return False, g_px, f"REJECTED (TOO_FAR): {g_px:.1f} px/shape < 5.3 -> Move {need_z:.1f}x CLOSER!"
        if g_px > 9.5:
            return False, g_px, f"REJECTED (TOO_CLOSE): {g_px:.1f} px/shape > 9.5 -> Move slightly BACK to fit more sectors!"
        return True, g_px, f"DISTANCE_OK ({g_px:.1f} px/shape)"

    def min_stripe_packets(self) -> int:
        counts = [0] * STRIPES_250
        for pid in self.collected_pkts:
            counts[pid % STRIPES_250] += 1
        return min(counts)

    def is_ready_for_handoff(self) -> bool:
        return self.min_stripe_packets() >= K_OUT_250

    def next_missing_target_norm(self) -> tuple[float, float, int]:
        """Find the exact camera aim center covering the maximum number of remaining uncovered sectors!"""
        active = np.zeros((self.s_h, self.s_w), dtype=np.float32)
        rem_cnt = 0
        for pid in range(PKTS_250KB):
            if pid not in self.collected_pkts:
                active[pid // self.s_w, pid % self.s_w] = 1.0
                rem_cnt += 1
        if rem_cnt == 0:
            return 0.5, 0.5, 0
        # Convolve with close-up FOV footprint (~14 rows x 19 cols of complete usable sectors)
        fov_r, fov_c = min(self.s_h, 14), min(self.s_w, 19)
        density = uniform_filter(active, size=(fov_r, fov_c), mode="constant")
        best_r, best_c = np.unravel_index(np.argmax(density), density.shape)
        return round(float((best_r + 0.5) / self.s_h), 3), round(float((best_c + 0.5) / self.s_w), 3), rem_cnt

    def process_candidate_frame(self, frame_u8: np.ndarray, shot_label: str) -> dict:
        """Validate distance -> decode tile -> update global sheet heatmap -> return next user guidance."""
        t0 = time.time()
        ok_dist, g_px, dist_msg = self.check_distance_gate(frame_u8)
        if not ok_dist:
            rec = {
                "shot": shot_label,
                "status": "REJECTED_DISTANCE",
                "glyph_cam_px": round(g_px, 2),
                "message": dist_msg,
                "total_collected": len(self.collected_pkts),
                "min_stripe_pkts": self.min_stripe_packets(),
                "time_sec": round(time.time() - t0, 2),
            }
            self.history.append(rec)
            return rec

        rep = self.scanner.scan_tile(frame_u8, self.collected_pkts)
        for pid in self.collected_pkts:
            self.coverage_map[pid // self.s_w, pid % self.s_w] = True

        ready = self.is_ready_for_handoff()
        nr, nc, rem_cnt = self.next_missing_target_norm()
        min_st = self.min_stripe_packets()

        if ready:
            guide = (
                f"CAPTURE COMPLETE! All {STRIPES_250} stripes >= {K_OUT_250} pkts "
                f"({len(self.collected_pkts)}/{PKTS_250KB} collected) -> Sending to Final Decoder!"
            )
        else:
            ns_need = K_OUT_250 - min_st
            yr_dir = "TOP" if nr < 0.38 else ("BOTTOM" if nr > 0.62 else "MID")
            xc_dir = "LEFT" if nc < 0.38 else ("RIGHT" if nc > 0.62 else "CENTER")
            guide = (
                f"ACCEPTED (+{rep['new_unique_pkts']} new, min stripe {min_st}/{K_OUT_250}). "
                f"Pan to {yr_dir}-{xc_dir} ({nr:.2f}, {nc:.2f}) [{ns_need} stripe deficit left]"
            )

        rec = {
            "shot": shot_label,
            "status": "ACCEPTED_COMPLETE" if ready else "ACCEPTED_CONTINUE",
            "glyph_cam_px": round(g_px, 2),
            "rot_quadrant": rep["rot_quadrant"],
            "pilot_acc": rep["pilot_bit_acc"],
            "crc_passed": rep["crc_passed_in_tile"],
            "new_unique_pkts": rep["new_unique_pkts"],
            "total_collected": len(self.collected_pkts),
            "min_stripe_pkts": min_st,
            "next_target_norm_yx": [nr, nc],
            "message": guide,
            "time_sec": round(time.time() - t0, 2),
        }
        self.history.append(rec)
        return rec

    def handoff_and_decode(self) -> tuple[bytes, dict]:
        """Stage 3: Hand accumulated packet bag to Final Cauchy MDS Decoder for exact file recovery."""
        return self.fec.reconstruct_from_bag(self.collected_pkts)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = repo_root / "weights" / "morpho_weights_16ary.pt"
    net = MorphoGlyphNet(n_bits=4, cam_sz=CAM_SZ, p_scale=P_SCALE)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    net.eval()
    bw_glyphs_16 = net.get_glyph_bank_uint8()
    mask = build_morpho_rect_mask()

    # --------------------------------------------------------------------------
    # Scenario 1: Auto-Route SMALL/MEDIUM 28 KB Card -> Overview Decides SINGLE_SHOT!
    # --------------------------------------------------------------------------
    print("\n=== [Guided Demo 1] Scanning 28 KB Card from Normal Distance ===", flush=True)
    fec_28 = MorphoRectScalableFEC(num_stripes=3, k_out=37, p_out=10)
    orig_28 = np.random.default_rng(2026991).bytes(fec_28.total_data_pkts * PAYLOAD_28)
    sha_28 = hashlib.sha256(orig_28).hexdigest()
    master_28 = render_morpho_rect(fec_28.encode(orig_28), bw_glyphs_16, mask, s_h=11, s_w=13, total_pkts=fec_28.total_pkts, margin_prt=120)
    overview_28 = simulate_realworld_camera(
        master_28, cam_hw=(3000, 3500), ink_bleed=0.45, blur_cam=1.55,
        angle_deg=-6.0, persp_xy=(0.032, -0.025), lens_k1=0.070, jpeg_q=84, add_damage=False, seed=701,
    )
    plan_28 = detect_shape_and_plan(overview_28, sensor_hw=(3000, 3500))
    print(f"  Overview Scout Decision: {plan_28['plan']['mode']} | {plan_28['plan']['user_instruction']}", flush=True)
    assert plan_28["plan"]["mode"] == "SINGLE_SHOT"
    rec_28, dec_28_rep = blind_decode_morpho_photo(overview_28, net, fec_28, mask)
    err_28 = int(np.sum(np.unpackbits(np.frombuffer(orig_28, np.uint8) ^ np.frombuffer(rec_28, np.uint8))))
    assert hashlib.sha256(rec_28).hexdigest() == sha_28 and err_28 == 0
    print(f"  -> Instant Handoff Decoded {len(rec_28):,} B (CRC {dec_28_rep['fec_stats']['unique_pkts']}/{fec_28.total_pkts}) | 0 bit errors!", flush=True)

    # --------------------------------------------------------------------------
    # Scenario 2: Auto-Route LARGE 250 KB Sheet -> Far Overview -> Guided Close-Up Sweep!
    # --------------------------------------------------------------------------
    print("\n=== [Guided Demo 2] Scanning 250 KB Large Sheet (Far Overview -> Guided Close-Ups -> Early-Stop Decode) ===", flush=True)
    fec_250 = MorphoRect250KBFEC()
    n_bytes_250 = K_OUT_250 * STRIPES_250 * PAYLOAD_250  # 256,000 B = 250.00 KB exact!
    orig_250 = np.random.default_rng(2026992).bytes(n_bytes_250)
    sha_250 = hashlib.sha256(orig_250).hexdigest()
    master_250 = render_morpho_rect_250kb(fec_250.encode(orig_250), bw_glyphs_16, mask)
    Hm, Wm = master_250.shape

    # Simulate far overview shot showing the ENTIRE 11,760 x 16,080 sheet in one 3,000 x 4,000 camera frame
    blurred_250 = master_250.astype(np.float32) / 255.0
    del master_250
    min_nb = np.minimum.reduce([
        blurred_250, np.roll(blurred_250, 1, 0), np.roll(blurred_250, -1, 0),
        np.roll(blurred_250, 1, 1), np.roll(blurred_250, -1, 1),
    ])
    blurred_250 = gaussian_filter(0.65 * blurred_250 + 0.35 * min_nb, sigma=1.18 * P_SCALE, mode="reflect")

    overview_250 = capture_closeup_12mp_tile(
        blurred_250, (Hm * 0.5, Wm * 0.5), sensor_hw=(3000, 4000),
        scale=0.22, angle_deg=-4.2, persp_xy=(0.025, -0.020), lens_k1=0.050, jpeg_q=88, seed=800,
    )
    plan_250 = detect_shape_and_plan(overview_250, sensor_hw=(3000, 4000))
    print(f"  Overview Scout Decision: {plan_250['plan']['mode']} | {plan_250['plan']['user_instruction']}", flush=True)
    assert plan_250["plan"]["mode"] == "MULTI_SHOT_GUIDED"

    ctrl = GuidedCaptureController(net=net, fec=fec_250, mask=mask, s_h=SH_250, s_w=SW_250)

    # First show closed-loop REJECTION when user stops too far (3.8 px/shape)!
    too_far_frame = capture_closeup_12mp_tile(
        blurred_250, (Hm * 0.5, Wm * 0.5), sensor_hw=(3000, 4000),
        scale=0.32, angle_deg=2.0, persp_xy=(0.02, -0.01), lens_k1=0.05, jpeg_q=88, seed=801,
    )
    rej_rep = ctrl.process_candidate_frame(too_far_frame, shot_label="Shot 0 (Too Far)")
    print(f"  [{rej_rep['shot']}] -> {rej_rep['message']} ({rej_rep['time_sec']}s)", flush=True)
    assert rej_rep["status"] == "REJECTED_DISTANCE"

    # Closed-loop capture: user follows GuidedCaptureController's live pan target on EVERY shot & stops early!
    rng_g = np.random.default_rng(2026777)
    accepted_thumbs = []
    rn, cn = plan_250["plan"]["target_centers_norm"][0]
    max_shots = max(12, plan_250["plan"]["shots_needed"] + 3)
    for idx in range(max_shots):
        cy_m = float(np.clip(rn * Hm, 2850.0, Hm - 2850.0))
        cx_m = float(np.clip(cn * Wm, 3850.0, Wm - 3850.0))
        ang = float(rng_g.uniform(-4.0, 4.0))
        if idx == 2:
            ang += 90.0  # Test rotated user orientation during guided capture!
        sc = float(rng_g.uniform(0.495, 0.515))  # ~6.0 px/shape matching zoom guidance!
        frame = capture_closeup_12mp_tile(
            blurred_250, (cy_m, cx_m), sensor_hw=(3000, 4000), scale=sc,
            angle_deg=ang, persp_xy=(0.028, -0.022), lens_k1=0.060, jpeg_q=88, seed=810 + idx,
        )
        rep_s = ctrl.process_candidate_frame(frame, shot_label=f"Guided Shot {idx+1}")
        print(
            f"  [{rep_s['shot']} @ ({rn:.2f},{cn:.2f}) | rot={rep_s.get('rot_quadrant',0)} deg] -> "
            f"{rep_s['message']} | total={rep_s['total_collected']}/{PKTS_250KB} ({rep_s['time_sec']}s)",
            flush=True,
        )
        if idx == 0:
            accepted_thumbs.append(frame[::8, ::8].copy())
        if rep_s["status"] == "ACCEPTED_COMPLETE":
            print(f"  *** EARLY STOP after {idx+1}/{plan_250['plan']['shots_needed']} planned shots — sufficient packets verified! ***", flush=True)
            break
        rn, cn = rep_s["next_target_norm_yx"]

    del blurred_250
    rec_250, mds_250 = ctrl.handoff_and_decode()
    err_250 = int(np.sum(np.unpackbits(np.frombuffer(orig_250, np.uint8) ^ np.frombuffer(rec_250, np.uint8))))
    assert hashlib.sha256(rec_250).hexdigest() == sha_250 and err_250 == 0
    print(f"  -> Final Decoder Recovery: {len(rec_250):,} B (250.00 KB) | {mds_250} | Bit errors: {err_250} / {n_bytes_250*8:,}!", flush=True)

    # Save telemetry JSON
    summary = {
        "system": "GuidedMorphoSystem (Shape Detect -> Auto Zoom/Shot Plan -> Live Viewfinder Gate -> Decoder Handoff)",
        "demo_1_auto_single_shot_28kb": {
            "scout": plan_28["scout"],
            "plan": plan_28["plan"],
            "decode_stats": dec_28_rep,
            "bit_errors": err_28,
            "sha256_exact": True,
        },
        "demo_2_auto_multishot_250kb": {
            "scout": plan_250["scout"],
            "plan": plan_250["plan"],
            "steps_history": ctrl.history,
            "mds_handoff": mds_250,
            "bit_errors": err_250,
            "sha256_exact": True,
        },
    }
    json_path = results_dir / "guided_morpho_system_verified.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4-Panel Guided Workflow Visualization
    fig = plt.figure(figsize=(18.0, 5.2), dpi=145)
    fig.patch.set_facecolor("#0f1117")
    gs = fig.add_gridspec(1, 4, wspace=0.18)
    ax1, ax2, ax3, ax4 = [fig.add_subplot(gs[0, i]) for i in range(4)]

    # Panel 1: Far Overview Scout with Detected Grid & "Move Closer" HUD
    ax1.imshow(overview_250[::6, ::6], cmap="gray", vmin=0, vmax=255)
    bb = plan_250["scout"]["bbox_cam_yx"]
    y0_p, x0_p = bb[0][0] / 6.0, bb[0][1] / 6.0
    h_p, w_p = (bb[1][0] - bb[0][0]) / 6.0, (bb[1][1] - bb[0][1]) / 6.0
    ax1.add_patch(Rectangle((x0_p, y0_p), w_p, h_p, fill=False, edgecolor="#38bdf8", linewidth=2.0))
    ax1.set_title(
        f"1. Overview Shape Scout ({plan_250['scout']['estimated_grid'][0]}x{plan_250['scout']['estimated_grid'][1]})\n"
        f"{plan_250['scout']['measured_glyph_cam_px']:.1f}px/shape -> Move {plan_250['plan']['zoom_multiplier']}x Closer!",
        color="#38bdf8", fontsize=9.0, fontweight="bold",
    )
    ax1.axis("off")

    # Panel 2: Distance Gate Rejection ("Too Far") vs Accepted Close-Up
    ax2.imshow(too_far_frame[::8, ::8], cmap="gray", vmin=0, vmax=255)
    ax2.set_title(
        f"2. Live Distance Gate Feedback\n"
        f"REJECTED: {rej_rep['glyph_cam_px']}px < 5.3px (Move Closer!)",
        color="#f87171", fontsize=9.0, fontweight="bold",
    )
    ax2.axis("off")

    # Panel 3: Accepted Guided Close-Up & Real-Time Coverage Map
    cov_rgb = np.zeros((SH_250, SW_250, 3), dtype=np.float32)
    cov_rgb[:, :, 0] = 0.75
    cov_rgb[:, :, 1] = 0.18
    cov_rgb[:, :, 2] = 0.22
    cov_rgb[ctrl.coverage_map] = [0.13, 0.77, 0.37]  # Green covered sectors
    ax3.imshow(cov_rgb, interpolation="nearest")
    ax3.set_title(
        f"3. Guided Sheet Coverage Map\n"
        f"Collected: {len(ctrl.collected_pkts)}/{PKTS_250KB} ({sum(r['status'].startswith('ACCEPTED') for r in ctrl.history)} Shots)",
        color="#86efac", fontsize=9.0, fontweight="bold",
    )
    ax3.set_xlabel("Sheet Columns (44 Sectors)", color="#cbd5e1", fontsize=8.0)
    ax3.set_ylabel("Sheet Rows (32)", color="#cbd5e1", fontsize=8.0)
    ax3.tick_params(colors="#94a3b8", labelsize=7.5)

    # Panel 4: Closed-Loop Step Progression to Decoder Handoff
    ax4.set_facecolor("#161b22")
    acc_steps = [r for r in ctrl.history if r["status"].startswith("ACCEPTED")]
    xs_s = np.arange(1, len(acc_steps) + 1)
    ys_tot = [r["total_collected"] for r in acc_steps]
    ys_min = [r["min_stripe_pkts"] for r in acc_steps]
    ax4.plot(xs_s, ys_tot, "o-", color="#38bdf8", lw=2.2, label="Total Unique Pkts")
    ax4_t = ax4.twinx()
    ax4_t.plot(xs_s, ys_min, "s--", color="#22c55e", lw=2.0, label="Min Stripe Pkts")
    ax4_t.axhline(K_OUT_250, color="#fbbf24", linestyle=":", lw=1.8, label=f"Need {K_OUT_250}/stripe")
    ax4.set_title(
        f"4. Early-Stop & Decoder Handoff\n"
        f"250.00 KB Recovered (0/{n_bytes_250*8:,} Bit Err)",
        color="#f8fafc", fontsize=9.0, fontweight="bold",
    )
    ax4.set_xlabel("Accepted Guided Close-Up Shot #", color="#cbd5e1", fontsize=8.0)
    ax4.set_ylabel("Total Packets", color="#38bdf8", fontsize=8.0)
    ax4_t.set_ylabel("Min Stripe Pkts", color="#22c55e", fontsize=8.0)
    ax4.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax4_t.tick_params(colors="#86efac", labelsize=7.5)
    ax4.grid(True, color="#30363d", linestyle="--", alpha=0.5)
    for sp in list(ax4.spines.values()) + list(ax4_t.spines.values()):
        sp.set_color("#30363d")

    fig.suptitle(
        "Shape-Aware Guided Capture System: Auto Overview Detect -> Distance & Target Guidance -> Zero-Error Decoder Handoff",
        color="#f8fafc", fontsize=11.4, fontweight="bold", y=0.985,
    )
    out_fig = fig_dir / "guided_morpho_system_overview.png"
    fig.savefig(out_fig, bbox_inches="tight", dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved Guided Overview: {out_fig}", flush=True)
    print(f"Saved JSON: {json_path}", flush=True)


if __name__ == "__main__":
    main()
