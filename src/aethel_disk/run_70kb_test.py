"""
End-to-End 70.00 KB (71,680 incompressible bytes = 24.27x Max QR!) Hybrid AethelDisk + Neural HexResCNN Verification.
Packs +40% MORE user payload inside the SAME 12 MP circular footprint (~4,240 px, 15x15 mandala) as AethelDisk-50KB
by replacing the handcrafted linear 2D-DFE equalizer with a Joint Neural Residual CNN (HexResCNN).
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
from hexcnn_codec import train_or_load_hexcnn
from decoder import BlindAethelDecoder


def save_methods_comparison_plot(cmp_json: Path, out_png: Path):
    if not cmp_json.exists():
        return
    rows = json.loads(cmp_json.read_text(encoding="utf-8"))
    labels = [f"{r['method']}@{r['dx_cam']}" for r in rows]
    kbs = [r["est_12mp_net_kb"] for r in rows]
    b122 = [r["eval"]["blur_1.22"]["ldpc_ber"] * 100.0 for r in rows]
    b145 = [r["eval"]["blur_1.45"]["ldpc_ber"] * 100.0 for r in rows]
    raw145 = [r["eval"]["blur_1.45"]["raw_ber"] * 100.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b26")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    y = np.arange(len(rows))
    colors = ["#38bdf8" if "Baseline" in l else "#00d4aa" if "HexResCNN_1bit" in l else "#f59e0b" if "2bit_pam" in l else "#c084fc" for l in labels]

    ax1.barh(y, kbs, color=colors, height=0.65, alpha=0.92)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, color="#f1f5f9", fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Est. 12 MP Net Capacity (KB after LDPC + 25.6% MDS)", color="#e2e8f0", fontweight="bold")
    ax1.set_title("1. Net Payload Capacity in Same 12 MP Circular Aperture", color="#f8fafc", fontweight="bold", pad=10)
    ax1.grid(axis="x", alpha=0.2, color="#94a3b8")
    for yi, kb in zip(y, kbs):
        ax1.text(kb + 1.2, yi, f"{kb:.1f} KB", va="center", color="#f8fafc", fontsize=8.5, fontweight="bold")

    w = 0.36
    ax2.barh(y - w / 2, raw145, height=w, color="#94a3b8", alpha=0.75, label="Raw Channel BER (%) @ blur=1.45")
    ax2.barh(y + w / 2, b145, height=w, color="#f43f5e", alpha=0.9, label="Post-LDPC BER (%) @ blur=1.45 (0.0 = Clean)")
    for yi, ld145 in zip(y, b145):
        tag = "0.00% PASS" if ld145 == 0.0 else f"{ld145:.1f}% FAIL"
        t_col = "#00d4aa" if ld145 == 0.0 else "#fda4af"
        ax2.text(max(raw145[yi], ld145) + 0.6, yi, tag, va="center", color=t_col, fontsize=8.5, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.invert_yaxis()
    ax2.set_xlabel("Bit Error Rate (%) under Step-Shadow + Blur=1.45 px", color="#e2e8f0", fontweight="bold")
    ax2.set_title("2. Reliability Comparison (HexResCNN 1-bit Wins at 68-70 KB)", color="#f8fafc", fontweight="bold", pad=10)
    ax2.set_xlim(0, max(raw145) + 8.5)
    ax2.grid(axis="x", alpha=0.2, color="#94a3b8")
    ax2.legend(loc="lower right", facecolor="#0f1117", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    plt.tight_layout(pad=1.8)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_70kb_visuals(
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

    Image.fromarray(master_bw).convert("1").save(artifact_dir / "aethel_70kb_master.png")

    ds = 4
    hs, ws = (H // ds) * ds, (W // ds) * ds
    m_ds = master_bw[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))
    c_ds = cam_damaged[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))

    cy_p = int(geom.center_y - 2.0 * geom.h_sec)
    cx_p = int(geom.center_x + 2.0 * geom.w_sec)
    crop_m = master_bw[cy_p - 160:cy_p + 160, cx_p - 160:cx_p + 160]
    crop_c = cam_damaged[H // 2 - 200:H // 2 + 120, W // 2 + 180:W // 2 + 500]

    fig, axes = plt.subplots(2, 2, figsize=(15, 14), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    panels = [
        (axes[0, 0], m_ds, f"1. Hybrid AethelDisk-70KB + HexResCNN ({H}x{W} px, 1-bit Ink Only)\n70.00 KB Payload (24.27x Max QR, +40% Density vs 50 KB) | 15x15 Mandala"),
        (axes[0, 1], crop_m, "2. 1:1 Macro Zoom (320x320 px): Tight Hex Spore Lattice (dx=2.55)\nDecoded via Neural 2x Checkerboard HexResCNN"),
        (axes[1, 0], c_ds, f"3. Damaged Camera Capture (Physical Channel Simulator)\nRot {sim_report['angle_deg']}°, Tilt+Lens Warp k1={sim_report['lens_k1']}, Blur σ={sim_report['blur_sigma']}, Occlusion={sim_report['actual_disk_occlusion_pct']}%"),
        (axes[1, 1], crop_c, f"4. Damaged Macro View + Hybrid HexResCNN Blind Recovery\nCRC Passed: {decode_report['fec_stats']['crc_passed']}/{total_pkts} | MDS Fixed: {decode_report['fec_stats']['crc_failed_erased']} | SHA256 Exact: {exact_match}"),
    ]
    for ax, img_arr, title in panels:
        ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, color="#f0f4f8", fontsize=11, fontweight="bold", pad=10)
        ax.axis("off")

    plt.tight_layout(pad=2.0)
    fig.savefig(artifact_dir / "aethel_70kb_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main(retrain: bool = False, dx: float = 2.55, r_black: float = 0.62):
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    artifact_dir = repo_root / "figures"
    weights_path = repo_root / "weights" / "aethel_hexcnn_dx255.pt"
    results_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    hexcnn_net = train_or_load_hexcnn(
        weights_path=weights_path,
        dx_range=(2.42, 2.72),
        r_black=r_black,
        steps=500,
        force_retrain=retrain,
    )

    payload_bytes = 70 * 1024  # 71,680 bytes = 70.00 KB exact
    rng_data = np.random.default_rng(2026112970)
    orig_data = rng_data.bytes(payload_bytes)
    orig_sha = hashlib.sha256(orig_data).hexdigest()
    print(f"\n=== AethelDisk 70.00 KB (Hybrid HexResCNN) End-to-End Verification ===", flush=True)
    print(f"Generated {payload_bytes:,} incompressible bytes ({payload_bytes*8:,} bits, 24.27x Max QR) | SHA-256: {orig_sha}", flush=True)

    t0 = time.time()
    codec = AethelFECCodec(preset="70kb")
    coded_bits = codec.encode(orig_data)
    t_fec_enc = time.time() - t0

    t1 = time.time()
    geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset="70kb")
    master_bw = geom.render(coded_bits)
    t_render = time.time() - t1
    unique_colors = np.unique(master_bw)
    assert np.array_equal(unique_colors, np.array([0, 255], dtype=np.uint8))
    H, W = master_bw.shape
    print(f"Rendered Pure B&W AethelDisk-70KB: shape={master_bw.shape}, dx={dx}, r_black={r_black}, "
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
        seed=202670,
    )
    cam_damaged, sim_report = sim.simulate(master_bw)
    t_sim = time.time() - t2
    print(f"Physical Channel Simulation finished in {t_sim:.2f}s | Report: {sim_report}", flush=True)

    print("Running 100% Blind Hybrid AethelDecoder (HexResCNN + QC-LDPC + Cauchy MDS)...", flush=True)
    decoder = BlindAethelDecoder(
        dx=dx, ldpc_m_b=None, preset="70kb", r_black=r_black, hexcnn_net=hexcnn_net
    )
    rec_data, dec_report = decoder.decode_image(cam_damaged, n_workers=8)
    rec_sha = hashlib.sha256(rec_data).hexdigest()

    orig_arr = np.frombuffer(orig_data, dtype=np.uint8)
    rec_arr = np.frombuffer(rec_data, dtype=np.uint8)
    byte_diffs = int(np.sum(orig_arr != rec_arr))
    bit_diffs = int(np.sum(np.unpackbits(orig_arr ^ rec_arr)))
    exact_match = (orig_sha == rec_sha) and (bit_diffs == 0)

    print(f"\n=== 70 KB HYBRID HEXCNN DECODER REPORT ===", flush=True)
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
        "equalizer": "HexResCNN_2x_checkerboard",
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
    (results_dir / "aethel_70kb_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_70kb_visuals(
        master_bw=master_bw,
        cam_damaged=cam_damaged,
        geom=geom,
        decode_report=dec_report,
        sim_report=sim_report,
        artifact_dir=artifact_dir,
        exact_match=exact_match,
    )
    save_methods_comparison_plot(results_dir / "methods_comparison.json", artifact_dir / "methods_density_comparison.png")
    print(f"Saved 70 KB & benchmark comparison artifacts to {artifact_dir}")
    assert exact_match, f"FAILED: {bit_diffs} bit errors out of {payload_bytes*8}!"


if __name__ == "__main__":
    main()
