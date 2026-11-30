"""
Full End-to-End 2 MB (2,097,152 random incompressible bytes) AethelDisk Simulation & Verification!
1. Loads Rule-3 evolved parameters (or uses optimal dx=2.50, r_black=1.0, illum_win=15, etc.)
2. Generates exact 2 MB random incompressible payload + computes SHA-256
3. Encodes via Cauchy-MDS + CRC-32 + QC-IRA-LDPC + renders pure 1-bit B&W (0/255) Circular Hexagonal Mandala
4. Passes full master image through Physical Channel Simulator ("বাস্তবতা সিমুলেটর"):
   - Printer ink bleed + Gaussian blur
   - Tilted camera perspective + radial barrel lens distortion + 11.5 deg rotation
   - Uneven lighting + raised glare + razor-sharp diagonal shadow + sensor noise
   - Random Occlusion (torn paper corner + 3 thumbprint/smudge blobs covering ~13% of disk)
5. Runs 100% BLIND Decoder on damaged photo
6. Verifies bit-exact 2,097,152-byte reconstruction (0 / 16,777,216 bit errors, exact SHA-256 match)
7. Saves full visual artifacts & Rule-3 loss chart into the conversation artifact directory!
"""

import os
import json
import time
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fec_codec import AethelFECCodec, TOTAL_PKTS
from geometry_lattice import AethelDiskGeometry
from channel_sim import PhysicalChannelSimulator
from decoder import BlindAethelDecoder


def save_overview_visuals(
    m_ds: np.ndarray,
    m_master_preview: np.ndarray,
    crop_m: np.ndarray,
    c_ds: np.ndarray,
    crop_c: np.ndarray,
    img_shape: tuple[int, int],
    decode_report: dict,
    sim_report: dict,
    evo_json: Path,
    artifact_dir: Path,
    exact_match: bool,
):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    H, W = img_shape

    fig, axes = plt.subplots(2, 2, figsize=(15, 14), dpi=140)
    fig.patch.set_facecolor("#0f1117")

    panels = [
        (axes[0, 0], m_ds, f"1. Pure B&W Master AethelDisk ({H}x{W} px, 1-bit Ink Only)\n2.00 MB Payload | Circular Hexagonal Mandala + Polar Compass"),
        (axes[0, 1], crop_m, "2. Macro Zoom (360x360 px): Pure B&W Hex Honeycomb & Micro-Bullseye\nZero QR Squares | Isotropic Hex Packing + Local Pilot Grid"),
        (axes[1, 0], c_ds, f"3. Damaged Camera Capture (Physical Channel Simulator)\nRot {sim_report['angle_deg']}°, Tilt+Lens Warp k1={sim_report['lens_k1']}, Blur σ={sim_report['blur_sigma']}, Occlusion={sim_report['actual_disk_occlusion_pct']}%"),
        (axes[1, 1], crop_c, f"4. Damaged Macro View + Blind Recovery Verified\nCRC Passed: {decode_report['fec_stats']['crc_passed']}/{TOTAL_PKTS} | MDS Erased Fixed: {decode_report['fec_stats']['crc_failed_erased']} | SHA256 Exact: {exact_match}"),
    ]

    for ax, img_arr, title in panels:
        ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, color="#f0f4f8", fontsize=11, fontweight="bold", pad=10)
        ax.axis("off")

    plt.tight_layout(pad=2.0)
    out_overview = artifact_dir / "aethel_2mb_overview.png"
    fig.savefig(out_overview, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Save crisp standalone full-resolution macro patch (pure B&W 1:1 pixel proof) and standalone master disk preview
    Image.fromarray(crop_m).save(artifact_dir / "aethel_bw_macro_1to1.png")
    Image.fromarray(m_master_preview).save(artifact_dir / "aethel_disk_master.png")

    # Plot Rule-3 Evolutionary Optimization Loss Curve if available
    if evo_json.exists():
        evo = json.loads(evo_json.read_text(encoding="utf-8"))
        hist = evo["history"]
        gens = [h["generation"] for h in hist]
        best_l = [h["best_loss"] for h in hist]
        mean_l = [h["mean_loss"] for h in hist]
        raw_b = [h["best_raw_ber"] * 100.0 for h in hist]

        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
        ax1.plot(gens, best_l, "o-", color="#00d4aa", lw=2.2, label="Best Loss L(θ)")
        ax1.plot(gens, mean_l, "--", color="#64748b", lw=1.5, label="Population Mean Loss")
        ax1.set_title("Rule 3: Evolutionary Loss Minimization", fontweight="bold")
        ax1.set_xlabel("Generation")
        ax1.set_ylabel("Loss L(θ)")
        ax1.grid(alpha=0.25)
        ax1.legend()

        ax2.plot(gens, raw_b, "s-", color="#38bdf8", lw=2.2, label="Raw Pre-LDPC BER (%)")
        ax2.axhline(4.5, color="#f43f5e", ls=":", lw=1.5, label="LDPC Waterfall Limit (~4.5%)")
        ax2.set_title("Physical Channel Raw Bit Error Rate vs LDPC Limit", fontweight="bold")
        ax2.set_xlabel("Generation")
        ax2.set_ylabel("Raw BER (%)")
        ax2.grid(alpha=0.25)
        ax2.legend()

        plt.tight_layout()
        fig2.savefig(artifact_dir / "rule3_optimization_curve.png")
        plt.close(fig2)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    scratch_out = repo_root / "results"
    artifact_dir = repo_root / "figures"
    scratch_out.mkdir(parents=True, exist_ok=True)
    evo_json = scratch_out / "evolved_physics.json"

    # Use evolved equalizer parameters; dx=2.70 provides ample double-warp & perspective foreshortening margin
    dx = 2.70
    r_black = 1.00
    illum_win = 15
    ridge1 = 1.05
    ridge2 = 9.46
    dfe_gain = 1.57
    if evo_json.exists():
        evo = json.loads(evo_json.read_text(encoding="utf-8"))
        bp = evo["best"]["params"]
        dx = max(2.70, float(bp["dx"]))
        r_black = float(bp["r_black"])
        illum_win = int(bp["illum_win"])
        ridge1 = float(bp["ridge1"])
        ridge2 = float(bp["ridge2"])
        dfe_gain = float(bp["dfe_gain"])

    print(f"=== AethelDisk Full 2 MB End-to-End Simulation ===")
    print(f"Config: dx={dx}, r_black={r_black}, illum_win={illum_win}, ridge1={ridge1}, ridge2={ridge2}, dfe_gain={dfe_gain}")

    # 1. Generate exact 2 MB (2,097,152 bytes) of cryptographic random incompressible data
    payload_bytes = 2 * 1024 * 1024
    rng_data = np.random.default_rng(2026112901)
    orig_data = rng_data.bytes(payload_bytes)
    orig_sha = hashlib.sha256(orig_data).hexdigest()
    print(f"Generated {payload_bytes:,} incompressible bytes ({payload_bytes*8:,} bits) | SHA-256: {orig_sha}")

    # 2. Encode FEC + Render Pure B&W AethelDisk
    t0 = time.time()
    codec = AethelFECCodec(ldpc_m_b=46)
    coded_bits = codec.encode_2mb(orig_data)
    t_fec_enc = time.time() - t0

    t1 = time.time()
    geom = AethelDiskGeometry(dx=dx, r_black=r_black)
    master_bw = geom.render(coded_bits)
    t_render = time.time() - t1

    unique_colors = np.unique(master_bw)
    assert np.array_equal(unique_colors, np.array([0, 255], dtype=np.uint8)), f"Not pure B&W! Got {unique_colors}"
    print(f"Rendered pure 1-bit B&W AethelDisk: shape={master_bw.shape}, unique_colors={unique_colors.tolist()}, "
          f"fec_enc={t_fec_enc:.2f}s, render={t_render:.2f}s", flush=True)

    # Save visual preview crops of master BEFORE freeing RAM
    H, W = master_bw.shape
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

    # 3. Pass through Physical Channel Simulator ("বাস্তবতা সিমুলেটর")
    t2 = time.time()
    sim = PhysicalChannelSimulator(
        ink_bleed=0.35,
        blur_sigma=1.18,
        angle_deg=11.5,
        persp_x=0.055,
        persp_y=-0.040,
        lens_k1=0.085,
        scale=0.96,
        noise_std=0.025,
        shadow_strength=0.48,
        occlusion_fraction=0.13,
        seed=2026,
    )
    cam_damaged, sim_report = sim.simulate(master_bw)
    del master_bw  # Free 270 MB before decoding
    t_sim = time.time() - t2
    print(f"Physical Channel Simulation completed in {t_sim:.2f}s | Report: {sim_report}", flush=True)

    c_ds = cam_damaged[:hs, :ws].reshape(hs // ds, ds, ws // ds, ds).mean(axis=(1, 3))
    crop_c = cam_damaged[H // 2 - 220:H // 2 + 140, W // 2 + 450:W // 2 + 810].copy()

    # 4. Run 100% BLIND Decoder on damaged photo
    print("Running 100% Blind AethelDecoder...", flush=True)
    decoder = BlindAethelDecoder(
        dx=dx, illum_win=illum_win, ridge1=ridge1, ridge2=ridge2, dfe_gain=dfe_gain, ldpc_m_b=46
    )
    rec_data, dec_report = decoder.decode_image(cam_damaged, n_workers=8)
    del cam_damaged
    rec_sha = hashlib.sha256(rec_data).hexdigest()

    # 5. Bit-by-bit Verification
    orig_arr = np.frombuffer(orig_data, dtype=np.uint8)
    rec_arr = np.frombuffer(rec_data, dtype=np.uint8)
    byte_diffs = int(np.sum(orig_arr != rec_arr))
    bit_diffs = int(np.sum(np.unpackbits(orig_arr ^ rec_arr)))
    exact_match = (orig_sha == rec_sha) and (bit_diffs == 0)

    print(f"\n=== DECODER REPORT ===", flush=True)
    print(json.dumps(dec_report, indent=2), flush=True)
    print(f"\n=== VERIFICATION RESULT ===", flush=True)
    print(f"Original  SHA-256: {orig_sha}", flush=True)
    print(f"Recovered SHA-256: {rec_sha}", flush=True)
    print(f"Byte errors: {byte_diffs} / {payload_bytes:,}", flush=True)
    print(f"Bit errors : {bit_diffs} / {payload_bytes*8:,}", flush=True)
    print(f"100% BIT-EXACT RECOVERY: {exact_match}", flush=True)

    # Save full diagnostic JSON & visual proofs
    summary = {
        "payload_bytes": payload_bytes,
        "payload_bits": payload_bytes * 8,
        "master_shape": [H, W],
        "strictly_binary_bw_ink": True,
        "unique_pixel_values": unique_colors.tolist(),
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
    (scratch_out / "full_2mb_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_overview_visuals(
        m_ds=m_ds,
        m_master_preview=m_master_preview,
        crop_m=crop_m,
        c_ds=c_ds,
        crop_c=crop_c,
        img_shape=(H, W),
        decode_report=dec_report,
        sim_report=sim_report,
        evo_json=evo_json,
        artifact_dir=artifact_dir,
        exact_match=exact_match,
    )
    print(f"Saved artifacts to {artifact_dir}")
    assert exact_match, f"FAILED: {bit_diffs} bit errors out of {payload_bytes*8}!"


if __name__ == "__main__":
    main()
