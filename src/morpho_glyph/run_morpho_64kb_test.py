"""
Full End-to-End 48.00 KB (16.6x Max QR!) MorphoGlyph 12 MP Smartphone Camera Simulation & Proof:
1. Trains / loads MorphoGlyphNet (16 Neural-Invented B&W organic fingerprint/wing glyphs + PatchCNN)
2. Encodes 49,152 incompressible random bytes (48.00 KB, 393,216 bits) + SHA-256
3. Renders strictly 1-bit B&W (0 / 255) Twin-Wing Butterfly Bio-Emblem (6000 x 7728 printer px)
4. Runs 12 MP Phone Camera Simulator (3000 x 3864 = 11.59 MP, blur sigma=1.25, ink bleed=0.35,
   14 deg rot, perspective tilt, barrel warp k1=0.085, diagonal shadow, mud splatters + torn wing tip!)
5. Blindly decodes using Neural CNN + QC-IRA-LDPC + GF(2^8) Cauchy MDS
6. Verifies 0 / 393,216 bit errors & exact SHA-256 match, saving visual artifacts!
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

from neural_glyph_codec import train_or_load_morpho_net
from morpho_fec import MorphoFECCodec, TOTAL_PKTS, TOTAL_DATA_PKTS, PAYLOAD_BYTES
from butterfly_geometry import ButterflyGeometry
from phone_channel_sim import PhoneCameraSimulator
from morpho_decoder import BlindMorphoDecoder


def save_morpho_visuals(
    master_prt: np.ndarray,
    cam_damaged: np.ndarray,
    glyph_bank: np.ndarray,
    geom: ButterflyGeometry,
    sim_report: dict,
    dec_report: dict,
    artifact_dir: Path,
    exact_match: bool,
):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    # 1. Standalone crisp 2x downsampled master butterfly (3000 x 3864)
    Image.fromarray(master_prt[::2, ::2]).save(artifact_dir / "morpho_butterfly_master.png")

    # 2. Enlarged 4x4 grid of all 16 AI-invented pure B&W glyphs!
    fig_g, axes_g = plt.subplots(4, 4, figsize=(8, 8), dpi=140)
    fig_g.patch.set_facecolor("#0f1117")
    for idx, ax in enumerate(axes_g.flat):
        ax.imshow(glyph_bank[idx], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Glyph #{idx:02d} ({idx:04b})", color="#e2e8f0", fontsize=9, pad=3)
        ax.axis("off")
    fig_g.suptitle(
        "16 Neural-Invented Pure B&W Bio-Glyphs (12x12 ink px = 4 bits/symbol)\n"
        "Non-binary curved motifs evolved directly against blur, ink bleed & deep shadow",
        color="#f8fafc", fontsize=11, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig_g.savefig(artifact_dir / "morpho_16_neural_alphabet.png", facecolor=fig_g.get_facecolor())
    plt.close(fig_g)

    # 3. 4-Panel Overview Comparison
    m_view = master_prt[::4, ::4]
    c_view = cam_damaged[::2, ::2]

    cy_m = int(geom.center_cam_y * 2 - 220)
    cx_m = int(geom.center_cam_x * 2 + 1200)
    crop_m = master_prt[cy_m - 150:cy_m + 150, cx_m - 150:cx_m + 150]

    cy_c, cx_c = cam_damaged.shape[0] // 2 - 120, cam_damaged.shape[1] // 2 - 620
    crop_c = cam_damaged[cy_c - 150:cy_c + 150, cx_c - 150:cx_c + 150]

    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    panels = [
        (axes[0, 0], m_view, f"1. MorphoGlyph Pure B&W Butterfly ({master_prt.shape[1]}x{master_prt.shape[0]} px)\n40.00 KB Payload (13.9x Max QR) | Zero QR Squares"),
        (axes[0, 1], crop_m, "2. Macro Zoom (300x300 printer px): 16-ary Neural Bio-Glyphs\nEach 12x12 organic curve motif encodes 4 bits + wing eyespot"),
        (axes[1, 0], c_view, f"3. 12 MP Phone Capture ({cam_damaged.shape[1]}x{cam_damaged.shape[0]} = {sim_report['megapixels']} MP)\nRot {sim_report['angle_deg']}°, Lens Warp k1={sim_report['lens_k1']}, Blur σ={sim_report['blur_sigma_cam']}, Mud+Tear={sim_report['approx_wing_occlusion_pct']}%"),
        (axes[1, 1], crop_c, f"4. Damaged Phone Macro + Blind Neural CNN Recovery\nCRC Passed: {dec_report['fec_stats']['crc_passed']}/{TOTAL_PKTS} | MDS Fixed: {dec_report['fec_stats']['crc_failed_erased']} | SHA-256 Exact: {exact_match}"),
    ]
    for ax, arr, title in panels:
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.axis("off")

    plt.tight_layout(pad=1.8)
    fig.savefig(artifact_dir / "morpho_40kb_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def main(retrain: bool = False):
    repo_root = Path(__file__).resolve().parents[2]
    weights_path = repo_root / "weights" / "morpho_weights_16ary.pt"
    results_dir = repo_root / "results"
    artifact_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train or load 16-ary Neural Codec
    net = train_or_load_morpho_net(weights_path, steps=1200, force_retrain=retrain)
    glyph_bank = net.get_glyph_bank_uint8()

    # 2. Generate 48.00 KB (49,152 bytes = 16.6x Max QR) incompressible random data
    payload_len = TOTAL_DATA_PKTS * PAYLOAD_BYTES
    orig_data = np.random.default_rng(2026112902).bytes(payload_len)
    orig_sha = hashlib.sha256(orig_data).hexdigest()
    print(f"Generated {payload_len:,} incompressible bytes ({payload_len*8:,} bits, {payload_len/2953:.1f}x Max QR) | SHA-256: {orig_sha}", flush=True)

    # 3. Encode & Render Pure B&W Butterfly
    t0 = time.time()
    fec = MorphoFECCodec()
    coded_bits = fec.encode_payload(orig_data)
    geom = ButterflyGeometry()
    master_prt = geom.render(coded_bits, glyph_bank)
    t_enc = time.time() - t0
    u_colors = np.unique(master_prt)
    assert np.array_equal(u_colors, np.array([0, 255], dtype=np.uint8)), f"Not pure B&W: {u_colors}"
    print(f"Rendered Pure B&W Butterfly: shape={master_prt.shape}, colors={u_colors.tolist()}, time={t_enc:.2f}s", flush=True)

    # 4. Simulate 12 MP Smartphone Camera Photo + Mud + Tear + Blur + Shadow
    t1 = time.time()
    sim = PhoneCameraSimulator(
        ink_bleed=0.35,
        blur_sigma_cam=1.25,
        angle_deg=14.0,
        persp_x=0.058,
        persp_y=-0.042,
        lens_k1=0.085,
        scale=0.94,
        noise_std=0.025,
        shadow_strength=0.45,
        seed=2026,
    )
    cam_damaged, sim_report = sim.simulate(master_prt, p_scale=2)
    t_sim = time.time() - t1
    print(f"12 MP Phone Simulator finished in {t_sim:.2f}s | {sim_report}", flush=True)

    # 5. Blind Neural + FEC Decode
    decoder = BlindMorphoDecoder(net)
    rec_data, dec_report = decoder.decode_photo(cam_damaged)
    rec_sha = hashlib.sha256(rec_data).hexdigest()

    orig_arr = np.frombuffer(orig_data, dtype=np.uint8)
    rec_arr = np.frombuffer(rec_data, dtype=np.uint8)
    byte_err = int(np.sum(orig_arr != rec_arr))
    bit_err = int(np.sum(np.unpackbits(orig_arr ^ rec_arr)))
    exact = (orig_sha == rec_sha) and (bit_err == 0)

    print("\n=== MORPHOGLYPH DECODER REPORT ===", flush=True)
    print(json.dumps(dec_report, indent=2), flush=True)
    print(f"\nOriginal  SHA-256: {orig_sha}", flush=True)
    print(f"Recovered SHA-256: {rec_sha}", flush=True)
    print(f"Bit errors: {bit_err} / {payload_len*8:,} | Exact match: {exact}", flush=True)

    summary = {
        "payload_bytes": payload_len,
        "qr_max_capacity_bytes": 2953,
        "capacity_vs_max_qr_ratio": round(payload_len / 2953, 2),
        "printer_shape": list(master_prt.shape),
        "strictly_binary_bw_ink": True,
        "orig_sha256": orig_sha,
        "recovered_sha256": rec_sha,
        "byte_errors": byte_err,
        "bit_errors": bit_err,
        "exact_match": exact,
        "sim_report": sim_report,
        "decode_report": dec_report,
        "encode_time_sec": round(t_enc, 2),
        "sim_time_sec": round(t_sim, 2),
    }
    (results_dir / "morpho_40kb_verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_morpho_visuals(
        master_prt=master_prt,
        cam_damaged=cam_damaged,
        glyph_bank=glyph_bank,
        geom=geom,
        sim_report=sim_report,
        dec_report=dec_report,
        artifact_dir=artifact_dir,
        exact_match=exact,
    )
    print(f"Saved MorphoGlyph visual artifacts to {artifact_dir}", flush=True)
    assert exact, f"FAILED: {bit_err} bit errors!"


if __name__ == "__main__":
    main()
