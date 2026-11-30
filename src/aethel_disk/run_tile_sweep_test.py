"""
End-to-End Verification of Compass-Free Tile-by-Tile Close-Up Phone Scanning (500.00 KB = 173.4x Max QR):
  1. Encodes 512,000 incompressible bytes (500.00 KB exact) onto 23 x 31 rectangular AethelRect ("500kb_rect_tile", 6,376 x 8,500 px).
  2. Applies ink bleed (0.35) + Gaussian blur (1.18) across the printed book page.
  3. Captures 9 overlapping 3,000 x 4,000 (12.00 MP) handheld smartphone close-up JPEG Q=88 photos
     (3 x 3 scan grid, independent rotation including a 90° rotated frame, perspective keystone, barrel k1=0.06,
      diagonal shadows, noise — 8 of 9 photos contain NO central Polar Compass!).
  4. Runs BlindTileScanner (compass-free Micro-Bullseye FFT + 4-way pilot orientation + Poly-5 + HexResCNN + CRC-32)
     across all 9 photos independently -> accumulates unique pkt_id frames -> Cauchy MDS reconstructs exact 500.00 KB!
"""

import io
import json
import time
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fec_codec import AethelFECCodec, FEC_PRESETS
from geometry_lattice import AethelDiskGeometry
from hexcnn_codec import train_or_load_hexcnn
from tile_sweep import BlindTileScanner


def capture_closeup_12mp_tile(
    blurred_master: np.ndarray,
    center_yx: tuple[float, float],
    sensor_hw: tuple[int, int] = (3000, 4000),
    scale: float = 1.04,
    angle_deg: float = 3.5,
    persp_xy: tuple[float, float] = (0.032, -0.025),
    lens_k1: float = 0.060,
    shadow_strength: float = 0.52,
    jpeg_q: int = 88,
    seed: int = 100,
) -> np.ndarray:
    """Simulate a single handheld 12.00 MP (3,000 x 4,000) close-up phone JPEG photo of a local region."""
    Hm, Wm = blurred_master.shape
    Hc, Wc = sensor_hw
    cy_m, cx_m = center_yx
    cy_c, cx_c = Hc * 0.5, Wc * 0.5
    R_ref = max(Hc, Wc) * 0.5
    rng = np.random.default_rng(seed)

    th = np.deg2rad(angle_deg)
    ca, sa = np.cos(th) * scale, np.sin(th) * scale
    M = np.array([
        [ca, -sa, 0.0],
        [sa,  ca, 0.0],
        [persp_xy[0], persp_xy[1], 1.0],
    ], dtype=np.float64)
    M_inv = np.linalg.inv(M).astype(np.float32)

    cam = np.empty((Hc, Wc), dtype=np.uint8)
    for y0 in range(0, Hc, 1024):
        y1 = min(Hc, y0 + 1024)
        yy_c, xx_c = np.mgrid[y0:y1, 0:Wc].astype(np.float32)
        u_c = (xx_c - np.float32(cx_c)) / np.float32(R_ref)
        v_c = (yy_c - np.float32(cy_c)) / np.float32(R_ref)

        k1 = np.float32(lens_k1)
        r2_c = u_c * u_c + v_c * v_c
        s = np.float32(1.0) / (np.float32(1.0) + k1 * r2_c)
        for _ in range(3):
            s = np.float32(1.0) / (np.float32(1.0) + k1 * r2_c * s * s)
        u_p, v_p = u_c * s, v_c * s

        denom = M_inv[2, 0] * u_p + M_inv[2, 1] * v_p + M_inv[2, 2]
        inv_d = np.float32(1.0) / denom
        u_m = (M_inv[0, 0] * u_p + M_inv[0, 1] * v_p + M_inv[0, 2]) * inv_d
        v_m = (M_inv[1, 0] * u_p + M_inv[1, 1] * v_p + M_inv[1, 2]) * inv_d

        ym = v_m * np.float32(R_ref) + np.float32(cy_m)
        xm = u_m * np.float32(R_ref) + np.float32(cx_m)
        warped = map_coordinates(blurred_master, [ym, xm], order=1, mode="constant", cval=0.95)

        yn, xn = yy_c / np.float32(Hc), xx_c / np.float32(Wc)
        illum = np.float32(0.70) + np.float32(0.22) * np.sin(np.float32(3.1) * xn + np.float32(1.8) * yn + np.float32(seed % 5))
        shadow = np.where((np.float32(0.65) * xn + np.float32(0.75) * yn) > np.float32(0.95), np.float32(shadow_strength), np.float32(1.0))
        lit = np.float32(0.06) + illum * shadow * warped + rng.standard_normal(warped.shape, dtype=np.float32) * np.float32(0.022)
        cam[y0:y1] = np.clip(np.round(lit * 255.0), 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(cam).convert("RGB").save(buf, format="JPEG", quality=jpeg_q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    hexcnn_net = train_or_load_hexcnn(repo_root / "weights" / "aethel_hexcnn_dx255.pt")
    preset = "500kb_rect_tile"
    dx, r_black = 2.50, 0.62
    fcfg = FEC_PRESETS[preset]
    n_bytes = fcfg["num_stripes"] * fcfg["k_out"] * fcfg["payload_bytes_per_pkt"]  # 512,000 B = 500.00 KB exact

    orig_data = np.random.default_rng(2026500).bytes(n_bytes)
    orig_sha = hashlib.sha256(orig_data).hexdigest()
    print(f"\n=== AethelRect-MultiTile 500.00 KB (173.4x Max QR) 9-Photo Phone Sweep ===", flush=True)
    print(f"Payload: {n_bytes:,} bytes ({n_bytes*8:,} bits) | SHA-256: {orig_sha}", flush=True)

    t0 = time.time()
    coded_bits = AethelFECCodec(preset=preset).encode(orig_data)
    geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset=preset)
    master_bw = geom.render(coded_bits)
    Hm, Wm = master_bw.shape
    print(f"Rendered Master Page: {master_bw.shape} | sectors={geom.cfg['total_pkts']} | enc+render={time.time()-t0:.2f}s", flush=True)

    # Stage 1 & 2 physical print + camera optical blur on full page once
    blurred = master_bw.astype(np.float32) / 255.0
    del master_bw
    min_nb = np.minimum.reduce([blurred, np.roll(blurred, 1, 0), np.roll(blurred, -1, 0), np.roll(blurred, 1, 1), np.roll(blurred, -1, 1)])
    blurred = gaussian_filter(0.65 * blurred + 0.35 * min_nb, sigma=1.18, mode="reflect")

    # Capture 3 x 3 overlapping 12.00 MP (3,000 x 4,000) close-up phone JPEGs (Q=88)
    # Only center shot (4) sees compass; the other 8 shots have ZERO central compass!
    cy_list = [1480.0, Hm * 0.5, Hm - 1480.0]
    cx_list = [1980.0, Wm * 0.5, Wm - 1980.0]
    scanner = BlindTileScanner(dx=dx, r_black=r_black, preset=preset, hexcnn_net=hexcnn_net)

    collected_pkts = {}
    tile_reports = []
    tile_thumbs = []
    rng_pose = np.random.default_rng(20269)

    t_scan0 = time.time()
    tile_idx = 0
    for r_i, cy_t in enumerate(cy_list):
        for c_i, cx_t in enumerate(cx_list):
            ang = float(rng_pose.uniform(-4.5, 4.5))
            if tile_idx == 2:
                ang += 90.0  # Intentionally rotate tile 2 by 90 deg to test blind 4-way orientation solver!
            px = float(rng_pose.uniform(-0.035, 0.035))
            py = float(rng_pose.uniform(-0.028, 0.028))
            sc = float(rng_pose.uniform(1.01, 1.07))
            photo = capture_closeup_12mp_tile(
                blurred, (cy_t, cx_t), scale=sc, angle_deg=ang, persp_xy=(px, py),
                lens_k1=0.06, jpeg_q=88, seed=1000 + tile_idx
            )
            rep = scanner.scan_tile(photo, collected_pkts, n_workers=8)
            rep["tile_num"] = tile_idx
            rep["true_angle_deg"] = round(ang, 1)
            rep["has_compass"] = (r_i == 1 and c_i == 1)
            tile_reports.append(rep)
            # Save small preview of first 4 corner tiles
            tile_thumbs.append(photo[::8, ::8].copy())
            print(
                f"  [Tile {tile_idx}/8 | compass={rep['has_compass']} | rot={rep['rot_quadrant']}° (true {round(ang,1)}°)] "
                f"vtx={rep['mesh']['n_vertices']} rms={rep['mesh']['poly_rms_px']}px | "
                f"CRC={rep['crc_passed_in_tile']}/{rep['local_sectors_tried']} | "
                f"new={rep['new_unique_pkts']} -> total={rep['total_collected']}/{geom.cfg['total_pkts']} ({rep['time_sec']}s)",
                flush=True,
            )
            tile_idx += 1

    del blurred
    rec_data, mds_rep = scanner.reconstruct_from_bag(collected_pkts)
    t_total = time.time() - t_scan0
    rec_sha = hashlib.sha256(rec_data).hexdigest()
    bit_err = int(np.sum(np.unpackbits(np.frombuffer(orig_data, np.uint8) ^ np.frombuffer(rec_data, np.uint8))))
    exact = (orig_sha == rec_sha) and (bit_err == 0)

    print(f"\n=== 500.00 KB MULTI-TILE SWEEP RESULT ===", flush=True)
    print(f"MDS Stats: {mds_rep} | Total Scan Time: {t_total:.2f}s", flush=True)
    print(f"Bit errors: {bit_err} / {n_bytes*8:,} | SHA-256 Exact: {exact}", flush=True)
    assert exact, f"Tile sweep FAILED with {bit_err} bit errors!"

    # Save visual summary: 2 corner compass-free tiles + packet collection curve
    fig = plt.figure(figsize=(15.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.3], wspace=0.18)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax1.imshow(tile_thumbs[0], cmap="gray", vmin=0, vmax=255)
    ax1.set_title(f"1. Tile #0 (NO Compass Visible!)\nCRC: {tile_reports[0]['crc_passed_in_tile']}/{tile_reports[0]['local_sectors_tried']} | RMS: {tile_reports[0]['mesh']['poly_rms_px']}px", color="#f8fafc", fontsize=9.8, fontweight="bold")
    ax1.axis("off")

    ax2.imshow(tile_thumbs[2], cmap="gray", vmin=0, vmax=255)
    ax2.set_title(f"2. Tile #2 (90° Flipped, NO Compass)\nDetected Rot: {tile_reports[2]['rot_quadrant']}° | CRC: {tile_reports[2]['crc_passed_in_tile']}/{tile_reports[2]['local_sectors_tried']}", color="#f8fafc", fontsize=9.8, fontweight="bold")
    ax2.axis("off")

    ax3.set_facecolor("#161b26")
    ax3.tick_params(colors="#e2e8f0", labelsize=9)
    for sp in ax3.spines.values():
        sp.set_color("#334155")
    t_nums = [r["tile_num"] + 1 for r in tile_reports]
    cum_pkts = [r["total_collected"] for r in tile_reports]
    ax3.plot(t_nums, cum_pkts, "o-", color="#00d4aa", lw=2.5, markersize=7, label="Unique CRC-Verified Packets Collected")
    ax3.axhline(500, color="#38bdf8", ls="--", lw=1.8, label="Min Required Data Threshold (500 pkts)")
    ax3.axhline(690, color="#94a3b8", ls=":", lw=1.4, label="Total Encoded Sectors (690 pkts)")
    ax3.set_title("3. Streaming Tile Aggregation -> Exact 500.00 KB\n(0 / 4,096,000 Bit Errors, 173.4x Max QR)", color="#f8fafc", fontsize=9.8, fontweight="bold")
    ax3.set_xlabel("Close-Up 12 MP Phone Photos Captured (3x3 Sweep)", color="#e2e8f0", fontweight="bold")
    ax3.set_ylabel("Unique Packets Collected", color="#e2e8f0", fontweight="bold")
    ax3.grid(True, alpha=0.22, color="#94a3b8")
    ax3.legend(loc="lower right", facecolor="#0f1117", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.0)

    fig.savefig(fig_dir / "tile_sweep_500kb_overview.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    out_json = {
        "preset": preset,
        "payload_bytes": n_bytes,
        "payload_kb": 500.0,
        "qr_ratio": round(n_bytes / 2953.0, 1),
        "master_shape": [Hm, Wm],
        "tiles_captured": len(tile_reports),
        "tile_reports": tile_reports,
        "mds_stats": mds_rep,
        "total_decode_time_sec": round(t_total, 2),
        "bit_errors": bit_err,
        "exact_match": exact,
        "sha256": orig_sha,
    }
    (results_dir / "tile_sweep_500kb_verified.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"Saved multi-tile sweep proof to {fig_dir / 'tile_sweep_500kb_overview.png'}", flush=True)


if __name__ == "__main__":
    main()
