"""
End-to-End Verification of AethelRect-ChatSS-12KB (12.00 KB = 12,288 B = 4.16x Max QR):
Specifically sized so that even if a user opens it fullscreen in Windows Photos (90% zoom)
on a 1920x1080 monitor WITH toolbars & dark sidebars and uploads the uncropped 16:9 screenshot
to a chat app that downscales wide images to 1,024 x 576 px (0.59 MP JPEG Q=76),
the inner data cells remain at ~1.22 screen pixels wide and decode with 0 / 98,304 bit errors!
"""

import io
import json
import time
import hashlib
import secrets
from pathlib import Path
import numpy as np
from PIL import Image

from fec_codec import AethelFECCodec, FEC_PRESETS
from geometry_lattice import AethelDiskGeometry
from hexcnn_codec import train_or_load_hexss
from decoder import BlindAethelDecoder
from live_challenge import pack_secret_payload, unpack_secret_payload


def simulate_win_photos_chat_upload(master_bw: np.ndarray, jpeg_q: int = 76) -> np.ndarray:
    """
    Simulate:
      1. Opening master PNG at 90% zoom inside fullscreen 1920x1080 Windows Photos (with top/bottom bars)
      2. Taking an uncropped 16:9 screenshot
      3. Uploading via chat platform that caps width at 1,024 px (1,024 x 576) RGB JPEG Q=76.
    """
    Hm, Wm = master_bw.shape
    # Step 1: 1920x1080 dark canvas (#1e1e1e / #141414 bars), 90% viewport height = ~980 px max
    screen = np.full((1080, 1920), 22, dtype=np.uint8)
    screen[:48, :] = 32   # Top Windows Photos title/toolbar
    screen[-48:, :] = 32  # Bottom Windows Photos zoom bar
    target_h = 980
    scale_win = min(target_h / Hm, 1800 / Wm)
    nw_w, nh_w = int(round(Wm * scale_win)), int(round(Hm * scale_win))
    im_win = Image.fromarray(master_bw).convert("L").resize((nw_w, nh_w), Image.Resampling.LANCZOS)
    y0 = 48 + (984 - nh_w) // 2
    x0 = (1920 - nw_w) // 2
    screen[y0:y0 + nh_w, x0:x0 + nw_w] = np.asarray(im_win, dtype=np.uint8)

    # Step 2: Chat platform downscales full 16:9 screen to exact 1,024 x 576 RGB JPEG Q=76
    im_chat = Image.fromarray(screen).resize((1024, 576), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im_chat.convert("RGB").save(buf, format="JPEG", quality=jpeg_q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    fig_dir = repo_root / "figures"
    results_dir = repo_root / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    hexss_net = train_or_load_hexss(repo_root / "weights" / "aethel_hexss_20kb.pt")
    preset = "12kb_chat_ss"
    dx, r_black = 1.68, 1.00
    fcfg = FEC_PRESETS[preset]
    n_bytes = fcfg["num_stripes"] * fcfg["k_out"] * fcfg["payload_bytes_per_pkt"]  # 12,288 B = 12.00 KB exact

    tok = secrets.token_hex(4).upper()
    secret_msg = f"AETHEL-CHAT-SS-12KB [{tok}] | Survived Uncropped 16:9 WinPhotos -> 1024x576 Chat JPEG Q=76!"
    payload = pack_secret_payload(secret_msg, n_bytes, seed=202612)
    orig_sha = hashlib.sha256(payload).hexdigest()

    coded = AethelFECCodec(preset=preset).encode(payload)
    geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset=preset)
    master_bw = geom.render(coded)

    out_master = fig_dir / "aethel_rect_chat_12kb_live.png"
    out_chat_jpg = fig_dir / "aethel_rect_chat_12kb_1024x576_ss.jpg"
    Image.fromarray(master_bw).convert("1").save(out_master)

    chat_ss = simulate_win_photos_chat_upload(master_bw, jpeg_q=76)
    Image.fromarray(chat_ss).convert("RGB").save(out_chat_jpg, quality=76)

    t0 = time.time()
    dec = BlindAethelDecoder(dx=dx, ldpc_m_b=None, preset=preset, r_black=r_black, hexcnn_net=hexss_net)
    rec_data, rep = dec.decode_image(chat_ss, n_workers=8)
    rec_sha = hashlib.sha256(rec_data).hexdigest()
    bit_err = int(np.sum(np.unpackbits(np.frombuffer(payload, np.uint8) ^ np.frombuffer(rec_data, np.uint8))))
    dec_msg = unpack_secret_payload(rec_data)
    exact = (rec_sha == orig_sha) and (bit_err == 0) and (dec_msg == secret_msg)

    print(f"\n[12KB CHAT SS RESULT] master={master_bw.shape} -> uncropped 1024x576 chat JPEG Q=76 | "
          f"CRC={rep['fec_stats']['crc_passed']}/{rep['fec_stats']['total_packets']} | "
          f"pilot_mse={rep['mean_pilot_mse']} | bit_errors={bit_err}/{n_bytes*8:,} | exact={exact} | {time.time()-t0:.2f}s", flush=True)
    assert exact, f"FAILED 12kb_chat_ss: {bit_err} bit errors"

    summary = {
        "preset": preset,
        "payload_bytes": n_bytes,
        "payload_kb": 12.0,
        "qr_ratio": round(n_bytes / 2953.0, 2),
        "master_shape": list(master_bw.shape),
        "simulated_upload_shape": list(chat_ss.shape),
        "jpeg_quality": 76,
        "dx": dx,
        "decode_report": rep,
        "bit_errors": bit_err,
        "exact_match": exact,
        "sha256": orig_sha,
        "decoded_secret_text": dec_msg,
    }
    (results_dir / "aethel_rect_chat_12kb_verified.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
