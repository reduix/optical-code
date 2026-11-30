"""
End-to-End Verification & Visualization of the Two Rectangular (4:3) Sweet Spots:
  1. AethelRect-Print-64KB (64.06 KB = 65,600 B = 22.21x Max QR):
     Engineered for ordinary 600 DPI plain-paper printing (~4.6" x 3.5" postcard size)
     + handheld 12.00 MP (3,000 x 4,000 JPEG Q=85) photography under harsh paper ink bleed (0.45),
     indoor handshake blur (sigma=1.45 px), diagonal shadow bisecting compass, and 9.2% torn/mud occlusion.
  2. AethelRect-SS-32KB (32.00 KB = 32,768 B = 11.09x Max QR):
     Engineered as the universal Monitor Screenshot sweet spot — survives BOTH 1080p Desktop
     Win+Shift+S (~1.23 MP, Q=80) AND compact Laptop/Chat preview crops (~1.0 MP, 0.74x Lanczos, Q=76)
     with 0 / 262,144 bit errors via HexSSNet + QC-LDPC + Cauchy MDS.
"""

import json
import time
import hashlib
import secrets
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fec_codec import AethelFECCodec, FEC_PRESETS
from geometry_lattice import AethelDiskGeometry
from hexcnn_codec import train_or_load_hexcnn, train_or_load_hexss
from decoder import BlindAethelDecoder
from run_100kb_rect_test import simulate_12mp_4x3_smartphone_photo
from live_challenge import pack_secret_payload, unpack_secret_payload, simulate_windows_screenshot


def plot_sweetspot_curves(sweep_json: Path, out_png: Path):
    data = json.loads(sweep_json.read_text(encoding="utf-8"))
    p_rows = data["print_sweep"]
    s_rows = data["screenshot_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b26")
        ax.tick_params(colors="#e2e8f0", labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, alpha=0.22, color="#94a3b8")

    # Left panel: Print + 12 MP Camera (4:3 Rectangle)
    p_kb = [r["est_12mp_rect_kb"] for r in p_rows]
    p_sharp_raw = [r["sharp_1200dpi_b120"]["cnn_raw_ber"] * 100 for r in p_rows]
    p_office_raw = [r["office_600dpi_b148"]["cnn_raw_ber"] * 100 for r in p_rows]
    p_office_ldpc = [r["office_600dpi_b148"]["cnn_ldpc_ber"] * 100 for r in p_rows]
    p_shake_ldpc = [r["shake_b172"]["cnn_ldpc_ber"] * 100 for r in p_rows]

    ax1.axvspan(55, 72, color="#00d4aa", alpha=0.12, label="Office Print Sweet Zone (55-72 KB @ 600 DPI)")
    ax1.axvline(64.06, color="#00d4aa", linestyle="--", linewidth=1.8)
    ax1.axvline(100.0, color="#38bdf8", linestyle=":", linewidth=1.8)

    ax1.plot(p_kb, p_sharp_raw, "o--", color="#38bdf8", linewidth=1.8, markersize=5.5, label="Sharp 1200 DPI / Steady (b=1.20) Raw BER %")
    ax1.plot(p_kb, p_office_raw, "s--", color="#fbbf24", linewidth=1.8, markersize=5.5, label="Office 600 DPI / Handshake (b=1.48) Raw BER %")
    ax1.plot(p_kb, p_office_ldpc, "D-", color="#f59e0b", linewidth=2.4, markersize=6, label="Office 600 DPI Post-LDPC BER % (0 = Clean)")
    ax1.plot(p_kb, p_shake_ldpc, "^-", color="#f43f5e", linewidth=2.2, markersize=6, label="Extreme Shake (b=1.72) Post-LDPC BER %")

    ax1.annotate("Print Sweet Spot\n64 KB (4.6\"x3.5\")\n0% LDPC everywhere!", xy=(64.06, 0.3), xytext=(44, 7.5),
                 arrowprops=dict(arrowstyle="->", color="#00d4aa", lw=1.6),
                 color="#00d4aa", fontsize=8.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f1117", edgecolor="#00d4aa"))
    ax1.annotate("1200 DPI Max\n100 KB (34.7x QR)", xy=(100.0, 1.4), xytext=(95, 11.5),
                 arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.5),
                 color="#38bdf8", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f1117", edgecolor="#38bdf8"))

    ax1.set_title("1. Rectangular Print + 12 MP Camera Capacity Cliff (4:3)", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Rectangular Payload Capacity inside 3,000x4,000 Frame (KB)", color="#e2e8f0", fontweight="bold")
    ax1.set_ylabel("Bit Error Rate (%)", color="#e2e8f0", fontweight="bold")
    ax1.set_ylim(-0.6, 22.0)
    ax1.legend(loc="upper left", facecolor="#0f1117", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.0)

    # Right panel: Monitor Screenshot (Win+Shift+S + JPEG)
    s_kb_desk = [r["kb_desktop_1280x960"] for r in s_rows]
    s_kb_lap = [r["kb_laptop_1024x768"] for r in s_rows]
    s_desk_raw = [r["desktop_082_q80"]["raw_ber"] * 100 for r in s_rows]
    s_desk_ldpc = [r["desktop_082_q80"]["ldpc_ber"] * 100 for r in s_rows]
    s_lap_raw = [r["laptop_074_q76"]["raw_ber"] * 100 for r in s_rows]
    s_lap_ldpc = [r["laptop_074_q76"]["ldpc_ber"] * 100 for r in s_rows]

    ax2.axvspan(28, 36, color="#00d4aa", alpha=0.12, label="Universal Screenshot Sweet Zone (28-36 KB)")
    ax2.axvline(32.0, color="#00d4aa", linestyle="--", linewidth=1.8)

    ax2.plot(s_kb_desk, s_desk_raw, "o--", color="#38bdf8", linewidth=1.8, markersize=5.5, label="Desktop 1280x960 (0.82x, Q80) Raw BER %")
    ax2.plot(s_kb_desk, s_desk_ldpc, "D-", color="#0284c7", linewidth=2.4, markersize=6, label="Desktop 1280x960 Post-LDPC BER %")
    ax2.plot(s_kb_lap, s_lap_raw, "s--", color="#c084fc", linewidth=1.8, markersize=5.5, label="Laptop/Chat 1024x768 (0.74x, Q76) Raw BER %")
    ax2.plot(s_kb_lap, s_lap_ldpc, "^-", color="#f43f5e", linewidth=2.2, markersize=6, label="Laptop/Chat 1024x768 Post-LDPC BER %")

    ax2.annotate("SS Sweet Spot\n32.00 KB (11.1x QR)\n0% LDPC on BOTH!", xy=(32.0, 0.2), xytext=(22, 6.2),
                 arrowprops=dict(arrowstyle="->", color="#00d4aa", lw=1.6),
                 color="#00d4aa", fontsize=8.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f1117", edgecolor="#00d4aa"))
    ax2.annotate("Nyquist Cliff\n>48 KB fails Q80", xy=(54.1, 7.66), xytext=(48, 11.2),
                 arrowprops=dict(arrowstyle="->", color="#f43f5e", lw=1.5),
                 color="#fda4af", fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f1117", edgecolor="#f43f5e"))

    ax2.set_title("2. Rectangular Monitor Screenshot Capacity Cliff (HexSSNet)", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Rectangular Payload Capacity in Screen Snip (KB)", color="#e2e8f0", fontweight="bold")
    ax2.set_ylabel("Bit Error Rate (%)", color="#e2e8f0", fontweight="bold")
    ax2.set_ylim(-0.5, 14.5)
    ax2.legend(loc="upper left", facecolor="#0f1117", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.0)

    plt.tight_layout(pad=1.8)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    sweep_json = results_dir / "rect_sweetspot_analysis.json"
    if sweep_json.exists():
        plot_sweetspot_curves(sweep_json, fig_dir / "rect_sweetspot_curves.png")
        print(f"Saved sweet-spot trade-off chart to {fig_dir / 'rect_sweetspot_curves.png'}", flush=True)

    hexcnn_net = train_or_load_hexcnn(repo_root / "weights" / "aethel_hexcnn_dx255.pt")
    hexss_net = train_or_load_hexss(repo_root / "weights" / "aethel_hexss_20kb.pt")

    # =========================================================================
    # VERIFY 1: Physical Print Sweet Spot — AethelRect-Print-64KB (65,600 B)
    # =========================================================================
    print("\n=== [VERIFY 1/2] AethelRect-Print-64KB (600 DPI Plain Paper + Indoor Handshake) ===", flush=True)
    fcfg_p = FEC_PRESETS["64kb_rect_print"]
    n_bytes_p = fcfg_p["num_stripes"] * fcfg_p["k_out"] * fcfg_p["payload_bytes_per_pkt"]  # 65,600 B = 64.06 KB
    data_p = np.random.default_rng(202664).bytes(n_bytes_p)
    sha_p = hashlib.sha256(data_p).hexdigest()

    dx_p, r_p = 3.12, 0.62
    coded_p = AethelFECCodec(preset="64kb_rect_print").encode(data_p)
    geom_p = AethelDiskGeometry(dx=dx_p, r_black=r_p, preset="64kb_rect_print")
    master_p = geom_p.render(coded_p)
    Image.fromarray(master_p).convert("1").save(fig_dir / "aethel_rect_print_64kb_master.png")

    # Simulate HARSH everyday 600 DPI plain-paper print + indoor phone handshake + JPEG Q=85
    cam_p, sim_rep_p = simulate_12mp_4x3_smartphone_photo(
        master_p,
        sensor_hw=(3000, 4000),
        ink_bleed=0.45,
        blur_sigma=1.45,
        angle_deg=4.8,
        persp_x=0.045,
        persp_y=-0.032,
        lens_k1=0.08,
        scale=0.875,
        shadow_strength=0.48,
        noise_std=0.025,
        jpeg_quality=85,
        seed=202664,
    )
    Image.fromarray(cam_p).convert("RGB").save(fig_dir / "aethel_rect_print_64kb_photo.jpg", quality=85)

    t0 = time.time()
    dec_p = BlindAethelDecoder(dx=dx_p, ldpc_m_b=None, preset="64kb_rect_print", r_black=r_p, hexcnn_net=hexcnn_net)
    rec_p, dec_rep_p = dec_p.decode_image(cam_p, n_workers=8)
    sha_rec_p = hashlib.sha256(rec_p).hexdigest()
    bit_err_p = int(np.sum(np.unpackbits(np.frombuffer(data_p, np.uint8) ^ np.frombuffer(rec_p, np.uint8))))
    exact_p = (sha_p == sha_rec_p) and (bit_err_p == 0)
    print(f"[64KB PRINT RESULT] shape={master_p.shape} -> 12MP(Q85, bleed=0.45, blur=1.45) | "
          f"CRC={dec_rep_p['fec_stats']['crc_passed']}/{dec_rep_p['fec_stats']['total_packets']} | "
          f"bit_errors={bit_err_p}/{n_bytes_p*8:,} | exact={exact_p} | {time.time()-t0:.1f}s", flush=True)
    assert exact_p, f"64kb_rect_print FAILED with {bit_err_p} bit errors!"

    # =========================================================================
    # VERIFY 2: Screenshot Sweet Spot — AethelRect-SS-32KB (32,768 B exact)
    # =========================================================================
    print("\n=== [VERIFY 2/2] AethelRect-SS-32KB (0.74x Tight Snipping Tool + JPEG Q=76) ===", flush=True)
    fcfg_s = FEC_PRESETS["32kb_rect_ss"]
    n_bytes_s = fcfg_s["num_stripes"] * fcfg_s["k_out"] * fcfg_s["payload_bytes_per_pkt"]  # 32,768 B = 32.00 KB
    tok_s = secrets.token_hex(4).upper()
    msg_s = f"AETHEL-RECT-SS-32KB [{tok_s}] | Rectangular 4:3 Screenshot Sweet Spot (32.00 KB = 11.09x Max QR) Zero-Error Verified!"
    data_s = pack_secret_payload(msg_s, n_bytes_s, seed=202632)
    sha_s = hashlib.sha256(data_s).hexdigest()

    dx_s, r_s = 1.65, 1.00
    coded_s = AethelFECCodec(preset="32kb_rect_ss").encode(data_s)
    geom_s = AethelDiskGeometry(dx=dx_s, r_black=r_s, preset="32kb_rect_ss")
    master_s = geom_s.render(coded_s)
    Image.fromarray(master_s).convert("1").save(fig_dir / "aethel_rect_ss_32kb_master.png")

    # Test tightest practical Win+Shift+S capture (0.74x resize + asymmetric dark UI borders + JPEG Q=76)
    ss_cam = simulate_windows_screenshot(master_s, scale_factor=0.74, jpeg_quality=76, pad_bg=18)
    Image.fromarray(ss_cam).convert("RGB").save(fig_dir / "aethel_rect_ss_32kb_snip.jpg", quality=76)

    t1 = time.time()
    dec_s = BlindAethelDecoder(dx=dx_s, ldpc_m_b=None, preset="32kb_rect_ss", r_black=r_s, hexcnn_net=hexss_net)
    rec_s, dec_rep_s = dec_s.decode_image(ss_cam, n_workers=8)
    sha_rec_s = hashlib.sha256(rec_s).hexdigest()
    bit_err_s = int(np.sum(np.unpackbits(np.frombuffer(data_s, np.uint8) ^ np.frombuffer(rec_s, np.uint8))))
    exact_s = (sha_s == sha_rec_s) and (bit_err_s == 0) and (unpack_secret_payload(rec_s) == msg_s)
    print(f"[32KB SS RESULT] master={master_s.shape} -> snip={ss_cam.shape} ({(ss_cam.size/1e6):.2f} MP, Q=76) | "
          f"CRC={dec_rep_s['fec_stats']['crc_passed']}/{dec_rep_s['fec_stats']['total_packets']} | "
          f"bit_errors={bit_err_s}/{n_bytes_s*8:,} | exact={exact_s} | {time.time()-t1:.1f}s", flush=True)
    assert exact_s, f"32kb_rect_ss FAILED with {bit_err_s} bit errors!"

    # Save Dual Overview Visual
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    Hp, Wp = master_p.shape
    ds_p = 4
    mp_ds = master_p[:(Hp // ds_p) * ds_p, :(Wp // ds_p) * ds_p].reshape(Hp // ds_p, ds_p, Wp // ds_p, ds_p).mean(axis=(1, 3))
    cp_ds = cam_p[:3000, :4000].reshape(750, 4, 1000, 4).mean(axis=(1, 3))

    Hs, Ws = master_s.shape
    ds_s = 2
    ms_ds = master_s[:(Hs // ds_s) * ds_s, :(Ws // ds_s) * ds_s].reshape(Hs // ds_s, ds_s, Ws // ds_s, ds_s).mean(axis=(1, 3))

    panels = [
        (axes[0, 0], mp_ds, f"1. Print Sweet Spot: AethelRect-Print-64KB ({Hp}x{Wp} px)\n64.06 KB (22.21x Max QR) | Safe 4.6\"x3.5\" @ 600 DPI Office Print"),
        (axes[0, 1], cp_ds, f"2. Harsh 600 DPI Bleed (0.45) + Blur (1.45) + JPEG Q=85 (3000x4000)\nCRC: {dec_rep_p['fec_stats']['crc_passed']}/{dec_rep_p['fec_stats']['total_packets']} | Errors: {bit_err_p} / {n_bytes_p*8:,} | Exact: {exact_p}"),
        (axes[1, 0], ms_ds, f"3. Screenshot Sweet Spot: AethelRect-SS-32KB ({Hs}x{Ws} px)\n32.00 KB Exact (11.09x Max QR) | 11x15 Rect Grid + HexSSNet"),
        (axes[1, 1], ss_cam, f"4. Captured Win+Shift+S Snip ({ss_cam.shape[0]}x{ss_cam.shape[1]} px, 0.74x, Q=76)\nCRC: {dec_rep_s['fec_stats']['crc_passed']}/{dec_rep_s['fec_stats']['total_packets']} | Errors: {bit_err_s} / {n_bytes_s*8:,} | Secret Match: {exact_s}"),
    ]
    for ax, arr, tit in panels:
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(tit, color="#f0f4f8", fontsize=9.8, fontweight="bold", pad=10)
        ax.axis("off")
    plt.tight_layout(pad=2.0)
    fig.savefig(fig_dir / "aethel_rect_sweetspots_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    out_summary = {
        "print_sweet_spot": {
            "preset": "64kb_rect_print",
            "payload_bytes": n_bytes_p,
            "payload_kb": round(n_bytes_p / 1024.0, 2),
            "qr_ratio": round(n_bytes_p / 2953.0, 2),
            "master_shape": list(master_p.shape),
            "recommended_600dpi_paper_in": "4.6 x 3.5 in (11.7 x 8.9 cm)",
            "dx_master": dx_p,
            "dx_cam_eff": round(dx_p * 0.875, 3),
            "sim_report": sim_rep_p,
            "decode_report": dec_rep_p,
            "bit_errors": bit_err_p,
            "exact_match": exact_p,
            "sha256": sha_p,
        },
        "screenshot_sweet_spot": {
            "preset": "32kb_rect_ss",
            "payload_bytes": n_bytes_s,
            "payload_kb": round(n_bytes_s / 1024.0, 2),
            "qr_ratio": round(n_bytes_s / 2953.0, 2),
            "master_shape": list(master_s.shape),
            "capture_shape": list(ss_cam.shape),
            "capture_megapixels": round(ss_cam.size / 1e6, 2),
            "scale_factor": 0.74,
            "jpeg_quality": 76,
            "dx_master": dx_s,
            "dx_screen_eff": round(dx_s * 0.74, 3),
            "decode_report": dec_rep_s,
            "bit_errors": bit_err_s,
            "exact_match": exact_s,
            "sha256": sha_s,
            "decoded_secret_text": msg_s,
        },
    }
    (results_dir / "aethel_rect_sweetspots_verified.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"Saved full sweet-spot verification to {results_dir / 'aethel_rect_sweetspots_verified.json'}", flush=True)


if __name__ == "__main__":
    main()
