"""
Full End-to-End 50.00 KB (51,200 incompressible bytes = 17.3x Max QR!) AethelDisk Simulation & Verification.
Uses a spacious 15x15 sector mandala (dx=2.95, GRID_S=15, 172 sectors, 1 Cauchy MDS stripe 128+44)
tuned for consumer 12-15 MP camera capture, clear geometric legibility, and 25.6% sector-erasure resilience.
"""

import json
import time
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fec_codec import AethelFECCodec
from geometry_lattice import AethelDiskGeometry
from channel_sim import PhysicalChannelSimulator
from decoder import BlindAethelDecoder


def save_50kb_visuals(
    master_bw: np.ndarray,
    cam_damaged: np.ndarray,
    geom: AethelDiskGeometry,
    decode_report: dict,
    sim_report: dict,
    artifact_dir: Path,
    exact_match: bool,
):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    H, W = master_bw.shape
    total_pkts = decode_report["fec_stats"]["total_packets"]

    # 1. Standalone 1:1 pure B&W master image (1-bit PNG, zero gray resampling!)
    out_master = artifact_dir / "aethel_50kb_master.png"
    Image.fromarray(master_bw).convert("1").save(out_master)

    # Downsampled full views for 4-panel overview (area-averaged 4x)
    ds = 4
    hs, ws = (H // ds) * ds, (W // ds) * ds
    m_ds = master_bw[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))
    c_ds = cam_damaged[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))

    # Crisp 1:1 macro crop cleanly inside active sectors + vertex bullseyes
    cy_p = int(geom.center_y - 2.0 * geom.h_sec)
    cx_p = int(geom.center_x + 2.0 * geom.w_sec)
    crop_m = master_bw[cy_p - 160:cy_p + 160, cx_p - 160:cx_p + 160]
    crop_c = cam_damaged[H // 2 - 200:H // 2 + 120, W // 2 + 180:W // 2 + 500]

    fig, axes = plt.subplots(2, 2, figsize=(15, 14), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    panels = [
        (axes[0, 0], m_ds, f"1. Pure B&W AethelDisk-50KB ({H}x{W} px, 1-bit Ink Only)\n50.00 KB Payload (17.34x Max QR) | Crisp 15x15 Mandala + Polar Compass"),
        (axes[0, 1], crop_m, "2. 1:1 Macro Zoom (320x320 px): Clean Hex Spore Lattice & Bullseyes\nClear Sector Structure | Zero QR Finder Squares"),
        (axes[1, 0], c_ds, f"3. Damaged Camera Capture (Physical Channel Simulator)\nRot {sim_report['angle_deg']}°, Tilt+Lens Warp k1={sim_report['lens_k1']}, Blur σ={sim_report['blur_sigma']}, Occlusion={sim_report['actual_disk_occlusion_pct']}%"),
        (axes[1, 1], crop_c, f"4. Damaged Macro View + Blind Recovery Verified\nCRC Passed: {decode_report['fec_stats']['crc_passed']}/{total_pkts} | MDS Fixed: {decode_report['fec_stats']['crc_failed_erased']} | SHA256 Exact: {exact_match}"),
    ]
    for ax, img_arr, title in panels:
        ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, color="#f0f4f8", fontsize=11, fontweight="bold", pad=10)
        ax.axis("off")

    plt.tight_layout(pad=2.0)
    fig.savefig(artifact_dir / "aethel_50kb_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main(r_black: float = 0.56, dx: float = 2.95):
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    artifact_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    illum_win = 15
    ridge1 = 1.05
    ridge2 = 9.46
    dfe_gain = 1.57

    payload_bytes = 50 * 1024  # 51,200 bytes = 50.00 KB exact
    rng_data = np.random.default_rng(2026112950)
    orig_data = rng_data.bytes(payload_bytes)
    orig_sha = hashlib.sha256(orig_data).hexdigest()
    print(f"=== AethelDisk 50.00 KB End-to-End Verification ===")
    print(f"Generated {payload_bytes:,} incompressible bytes ({payload_bytes*8:,} bits, 17.34x Max QR) | SHA-256: {orig_sha}")

    t0 = time.time()
    codec = AethelFECCodec(preset="50kb")
    coded_bits = codec.encode(orig_data)
    t_fec_enc = time.time() - t0

    t1 = time.time()
    geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset="50kb")
    master_bw = geom.render(coded_bits)
    t_render = time.time() - t1
    unique_colors = np.unique(master_bw)
    assert np.array_equal(unique_colors, np.array([0, 255], dtype=np.uint8)), f"Not pure B&W! Got {unique_colors}"
    H, W = master_bw.shape
    print(f"Rendered Pure B&W AethelDisk-50KB: shape={master_bw.shape}, dx={dx}, r_black={r_black}, "
          f"sectors={codec.total_pkts}, vertices={len(geom.layout['vertices'])}, fec_enc={t_fec_enc:.2f}s, render={t_render:.2f}s", flush=True)

    t2 = time.time()
    sim = PhysicalChannelSimulator(
        ink_bleed=0.35,
        blur_sigma=1.22,
        angle_deg=14.0,
        persp_x=0.058,
        persp_y=-0.042,
        lens_k1=0.085,
        scale=0.92,
        noise_std=0.025,
        shadow_strength=0.45,
        occlusion_fraction=0.14,
        seed=202650,
    )
    cam_damaged, sim_report = sim.simulate(master_bw)
    t_sim = time.time() - t2
    print(f"Physical Channel Simulation finished in {t_sim:.2f}s | Report: {sim_report}", flush=True)

    print("Running 100% Blind AethelDecoder (50 KB preset)...", flush=True)
    decoder = BlindAethelDecoder(
        dx=dx, illum_win=illum_win, ridge1=ridge1, ridge2=ridge2, dfe_gain=dfe_gain,
        ldpc_m_b=None, preset="50kb", r_black=r_black
    )
    rec_data, dec_report = decoder.decode_image(cam_damaged, n_workers=8)
    rec_sha = hashlib.sha256(rec_data).hexdigest()

    orig_arr = np.frombuffer(orig_data, dtype=np.uint8)
    rec_arr = np.frombuffer(rec_data, dtype=np.uint8)
    byte_diffs = int(np.sum(orig_arr != rec_arr))
    bit_diffs = int(np.sum(np.unpackbits(orig_arr ^ rec_arr)))
    exact_match = (orig_sha == rec_sha) and (bit_diffs == 0)

    print(f"\n=== 50 KB DECODER REPORT ===", flush=True)
    print(json.dumps(dec_report, indent=2), flush=True)
    print(f"Original  SHA-256: {orig_sha}", flush=True)
    print(f"Recovered SHA-256: {rec_sha}", flush=True)
    print(f"Bit errors: {bit_diffs} / {payload_bytes*8:,} | Exact match: {exact_match}", flush=True)

    summary = {
        "payload_bytes": payload_bytes,
        "payload_bits": payload_bytes * 8,
        "capacity_vs_max_qr_ratio": round(payload_bytes / 2953.0, 2),
        "master_shape": [H, W],
        "dx": dx,
        "r_black": r_black,
        "strictly_binary_bw_ink": True,
        "orig_sha256": orig_sha,
        "recovered_sha256": rec_sha,
        "byte_errors": byte_diffs,
        "bit_errors": bit_diffs,
        "exact_match": exact_match,
        "sim_report": sim_report,
        "decode_report": dec_report,
        "encode_time_sec": round(t_fec_enc + t_render, 2),
        "sim_time_sec": round(t_sim, 2),
    }
    (results_dir / "aethel_50kb_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_50kb_visuals(
        master_bw=master_bw,
        cam_damaged=cam_damaged,
        geom=geom,
        decode_report=dec_report,
        sim_report=sim_report,
        artifact_dir=artifact_dir,
        exact_match=exact_match,
    )
    print(f"Saved 50 KB artifacts to {artifact_dir}")
    assert exact_match, f"FAILED: {bit_diffs} bit errors!"


if __name__ == "__main__":
    main()
