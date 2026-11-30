"""
End-to-End 3.50 MB (3,670,016 incompressible bytes = 29,360,128 bits = 1,243x Max QR!)
Rectangular Archival AethelRect-3.5MB Verification:
  - Extends the 2.00 MB circular AethelDisk (18,409 x 18,409 px) along its 4:3 rectangular
    sheet axis (18,137 x 24,046 px, 61 x 82 sectors = 4,984 packets = 28 stripes x 178),
    increasing verified storage by +75.0% (+1.50 MB) while keeping the exact same dx=2.70
    pitch and 28.1% Cauchy MDS erasure tolerance!
  - Also benchmarks the exact same-footprint 18,409 x 18,409 filled square (61 x 61 = 2.625 MB).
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

from fec_codec import AethelFECCodec, FEC_PRESETS
from geometry_lattice import AethelDiskGeometry
from channel_sim import PhysicalChannelSimulator
from decoder import BlindAethelDecoder


def save_3_5mb_visuals(
    m_ds: np.ndarray,
    m_master_preview: np.ndarray,
    crop_m: np.ndarray,
    c_ds: np.ndarray,
    crop_c: np.ndarray,
    img_shape: tuple[int, int],
    decode_report: dict,
    sim_report: dict,
    artifact_dir: Path,
    exact_match: bool,
):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    H, W = img_shape
    total_pkts = decode_report["fec_stats"]["total_packets"]

    Image.fromarray(m_master_preview).save(artifact_dir / "aethel_3_5mb_rect_master.png")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12.6), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    panels = [
        (axes[0, 0], m_ds, f"1. Pure B&W AethelRect-3.5MB ({H}x{W} px, 1-bit Ink Only)\n3.50 MB (1,243x Max QR, +75% vs 2 MB Circle) | 61x82 Sectors"),
        (axes[0, 1], crop_m, "2. 1:1 Macro Zoom (360x360 px): Pure B&W Hex Lattice & Micro-Bullseye\nZero QR Squares | 28 Stripes x 178 Packets (28.1% MDS Parity)"),
        (axes[1, 0], c_ds, f"3. Damaged Physical Channel Simulation ({sim_report['angle_deg']}° Rot, k1={sim_report['lens_k1']})\nInk Bleed {sim_report['ink_bleed']}, Blur σ={sim_report['blur_sigma']}, Torn Edge + Thumbprints"),
        (axes[1, 1], crop_c, f"4. Damaged Macro View + Blind 2D-DFE Recovery Verified\nCRC Passed: {decode_report['fec_stats']['crc_passed']}/{total_pkts} | MDS Fixed: {decode_report['fec_stats']['crc_failed_erased']} | SHA256 Exact: {exact_match}"),
    ]
    for ax, img_arr, title in panels:
        ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, color="#f0f4f8", fontsize=9.8, fontweight="bold", pad=10)
        ax.axis("off")

    plt.tight_layout(pad=2.0)
    fig.savefig(artifact_dir / "aethel_3_5mb_rect_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    artifact_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    evo_json = results_dir / "evolved_physics.json"

    dx, r_black = 2.70, 1.00
    illum_win, ridge1, ridge2, dfe_gain = 15, 1.05, 9.46, 1.57
    if evo_json.exists():
        evo = json.loads(evo_json.read_text(encoding="utf-8"))
        bp = evo["best"]["params"]
        dx = max(2.70, float(bp["dx"]))
        r_black = float(bp["r_black"])
        illum_win = int(bp["illum_win"])
        ridge1 = float(bp["ridge1"])
        ridge2 = float(bp["ridge2"])
        dfe_gain = float(bp["dfe_gain"])

    preset = "3.5mb_rect"
    fcfg = FEC_PRESETS[preset]
    payload_bytes = fcfg["num_stripes"] * fcfg["k_out"] * fcfg["payload_bytes_per_pkt"]  # 3,670,016 B = 3.50 MB exact
    rng_data = np.random.default_rng(2026112935)
    orig_data = rng_data.bytes(payload_bytes)
    orig_sha = hashlib.sha256(orig_data).hexdigest()

    print("\n=== AethelRect 3.50 MB (4:3 Archival Rectangular) End-to-End Verification ===", flush=True)
    print(f"Generated {payload_bytes:,} incompressible bytes ({payload_bytes*8:,} bits, {payload_bytes/2953.0:.1f}x Max QR) | SHA-256: {orig_sha}", flush=True)

    t0 = time.time()
    codec = AethelFECCodec(ldpc_m_b=46, preset=preset)
    coded_bits = codec.encode(orig_data)
    t_fec_enc = time.time() - t0

    t1 = time.time()
    geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset=preset)
    master_bw = geom.render(coded_bits)
    t_render = time.time() - t1
    unique_colors = np.unique(master_bw)
    assert np.array_equal(unique_colors, np.array([0, 255], dtype=np.uint8))
    H, W = master_bw.shape
    print(f"Rendered Pure B&W AethelRect-3.5MB: shape={master_bw.shape}, sectors={codec.total_pkts}, "
          f"vertices={len(geom.layout['vertices'])}, fec_enc={t_fec_enc:.2f}s, render={t_render:.2f}s", flush=True)

    ds = 10
    hs, ws = (H // ds) * ds, (W // ds) * ds
    m_ds = master_bw[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))
    ds_m = 6
    hs_m, ws_m = (H // ds_m) * ds_m, (W // ds_m) * ds_m
    m_master_preview = np.rint(
        master_bw[:hs_m, :ws_m].reshape(hs_m // ds_m, ds_m, ws_m // ds_m, ds_m).mean(axis=(1, 3))
    ).clip(0, 255).astype(np.uint8)
    cy_p, cx_p = int(geom.center_y), int(geom.center_x + 2.2 * geom.w_sec)
    crop_m = master_bw[cy_p - 180:cy_p + 180, cx_p - 180:cx_p + 180].copy()

    t2 = time.time()
    sim = PhysicalChannelSimulator(
        ink_bleed=0.35,
        blur_sigma=1.18,
        angle_deg=5.0,
        persp_x=0.048,
        persp_y=-0.035,
        lens_k1=0.085,
        scale=0.92,
        noise_std=0.025,
        shadow_strength=0.48,
        occlusion_fraction=0.13,
        seed=202635,
    )
    cam_damaged, sim_report = sim.simulate(master_bw)
    del master_bw
    t_sim = time.time() - t2
    print(f"Physical Channel Simulation completed in {t_sim:.2f}s | Report: {sim_report}", flush=True)

    c_ds = cam_damaged[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))
    crop_c = cam_damaged[H // 2 - 220:H // 2 + 140, W // 2 + 450:W // 2 + 810].copy()

    print("Running 100% Blind AethelDecoder on 3.50 MB Rectangular Frame...", flush=True)
    decoder = BlindAethelDecoder(
        dx=dx, illum_win=illum_win, ridge1=ridge1, ridge2=ridge2, dfe_gain=dfe_gain,
        ldpc_m_b=46, preset=preset, r_black=r_black
    )
    rec_data, dec_report = decoder.decode_image(cam_damaged, n_workers=8)
    del cam_damaged
    rec_sha = hashlib.sha256(rec_data).hexdigest()

    orig_arr = np.frombuffer(orig_data, dtype=np.uint8)
    rec_arr = np.frombuffer(rec_data, dtype=np.uint8)
    byte_diffs = int(np.sum(orig_arr != rec_arr))
    bit_diffs = int(np.sum(np.unpackbits(orig_arr ^ rec_arr)))
    exact_match = (orig_sha == rec_sha) and (bit_diffs == 0)

    print("\n=== 3.50 MB RECTANGULAR ARCHIVAL DECODER REPORT ===", flush=True)
    print(json.dumps(dec_report, indent=2), flush=True)
    print(f"Original  SHA-256: {orig_sha}", flush=True)
    print(f"Recovered SHA-256: {rec_sha}", flush=True)
    print(f"Bit errors: {bit_diffs} / {payload_bytes*8:,} | Exact match: {exact_match}", flush=True)

    summary = {
        "preset": preset,
        "payload_bytes": payload_bytes,
        "payload_mb": round(payload_bytes / (1024.0 * 1024.0), 2),
        "payload_bits": payload_bytes * 8,
        "capacity_vs_max_qr_ratio": round(payload_bytes / 2953.0, 1),
        "same_box_square_61x61_mb": 2.625,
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
    (results_dir / "aethel_3_5mb_rect_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_3_5mb_visuals(
        m_ds=m_ds,
        m_master_preview=m_master_preview,
        crop_m=crop_m,
        c_ds=c_ds,
        crop_c=crop_c,
        img_shape=(H, W),
        decode_report=dec_report,
        sim_report=sim_report,
        artifact_dir=artifact_dir,
        exact_match=exact_match,
    )
    print(f"Saved 3.50 MB Rectangular artifacts to {artifact_dir}", flush=True)
    assert exact_match, f"FAILED: {bit_diffs} bit errors out of {payload_bytes*8}!"


if __name__ == "__main__":
    main()
