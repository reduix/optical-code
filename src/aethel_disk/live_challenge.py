"""
Live Screenshot Verification & Challenge Suite for Hybrid AethelDisk + HexResCNN:
1. Generates a self-contained UTF-8 secret message + cryptographic padding for:
   - Full 12 MP 70.00 KB HexResCNN Challenge (aethel_70kb_live.png, 4217x4217 px, dx=2.55, 24.27x Max QR)
   - Monitor Snipping-Tool 3.05 KB HexResCNN Challenge (aethel_ss_live.png, 1142x1142 px, dx=2.75, sized for ~900px screen captures)
2. Verifies BOTH against real PIL monitor downscaling + asymmetric UI cropping + JPEG compression (Q=80/88)
   using 100% blind `decode_from_image(...)` BEFORE releasing images!
3. Also provides `blind_decode_file(img_path, preset)` to recover UTF-8 secret text + SHA-256 from any uploaded screenshot.
"""

import io
import json
import struct
import hashlib
import secrets
from pathlib import Path
import numpy as np
from PIL import Image

from fec_codec import AethelFECCodec, FEC_PRESETS
from geometry_lattice import AethelDiskGeometry
from hexcnn_codec import train_or_load_hexcnn, train_or_load_hexss
from decoder import BlindAethelDecoder


def pack_secret_payload(secret_text: str, total_bytes: int, seed: int) -> bytes:
    msg_bytes = secret_text.encode("utf-8")
    hdr = struct.pack(">4sI", b"ATHL", len(msg_bytes))
    rem = total_bytes - len(hdr) - len(msg_bytes)
    assert rem >= 0, f"Message too long ({len(msg_bytes)}B) for preset ({total_bytes}B)"
    rng = np.random.default_rng(seed)
    return hdr + msg_bytes + rng.bytes(rem)


def unpack_secret_payload(data: bytes) -> str | None:
    if len(data) < 8 or data[:4] != b"ATHL":
        return None
    msg_len = struct.unpack(">I", data[4:8])[0]
    if 8 + msg_len > len(data):
        return None
    return data[8:8 + msg_len].decode("utf-8", errors="replace")


def simulate_windows_screenshot(img_bw: np.ndarray, scale_factor: float = 0.82,
                                jpeg_quality: int = 80, pad_bg: int = 18) -> np.ndarray:
    """Simulate opening PNG on monitor, resizing slightly (Win DPI/fit), Win+Shift+S cropping, and chat JPEG upload."""
    H, W = img_bw.shape
    nh, nw = int(round(H * scale_factor)), int(round(W * scale_factor))
    pil_res = Image.fromarray(img_bw).convert("L").resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.asarray(pil_res, dtype=np.uint8)
    # Asymmetric Win+Shift+S capture border (dark mode background)
    ph_t, ph_b, pw_l, pw_r = 24, 38, 19, 31
    framed = np.full((nh + ph_t + ph_b, nw + pw_l + pw_r), pad_bg, dtype=np.uint8)
    framed[ph_t:ph_t + nh, pw_l:pw_l + nw] = arr

    buf = io.BytesIO()
    Image.fromarray(framed).convert("RGB").save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)


def _decode_morpho_file(img_u8: np.ndarray, preset: str, repo_root: Path) -> dict:
    """Blindly decode a real camera/print photo of MorphoRect-7KB or MorphoRect-28KB."""
    import sys
    import torch
    mg_dir = str(repo_root / "src" / "morpho_glyph")
    if mg_dir not in sys.path:
        sys.path.insert(0, mg_dir)
    from neural_glyph_codec import MorphoGlyphNet
    from run_morpho_28kb_realworld import MorphoRectScalableFEC, build_morpho_rect_mask, CAM_SZ, P_SCALE
    from fast_morpho_decoder import prepare_fast_jit_decoder, fast_blind_decode_morpho_photo

    ckpt_path = repo_root / "weights" / "morpho_weights_16ary.pt"
    net = MorphoGlyphNet(n_bits=4, cam_sz=CAM_SZ, p_scale=P_SCALE)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    net.eval()
    jit_dec = prepare_fast_jit_decoder(net)
    mask = build_morpho_rect_mask()
    fec = MorphoRectScalableFEC(1, 29, 7) if preset == "morpho_7kb" else MorphoRectScalableFEC(3, 37, 10)
    data, report = fast_blind_decode_morpho_photo(img_u8, net, fec, mask, max_ldpc_iter=35, jit_dec=jit_dec)
    H, W = img_u8.shape
    return {
        "preset": preset,
        "image_shape": [H, W],
        "payload_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "decoded_secret_text": unpack_secret_payload(data),
        "report": report,
    }


def blind_decode_file(image_path: Path, preset: str | None = None) -> dict:
    repo_root = Path(__file__).resolve().parents[2]
    img_u8 = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    H, W = img_u8.shape
    if preset in ("morpho_7kb", "morpho_28kb"):
        return _decode_morpho_file(img_u8, preset, repo_root)

    hexcnn_net = train_or_load_hexcnn(repo_root / "weights" / "aethel_hexcnn_dx255.pt")
    hexss_net = train_or_load_hexss(repo_root / "weights" / "aethel_hexss_20kb.pt")

    # Try matching presets cleanly (or auto-detect by image resolution / compass search)
    candidates = [preset] if preset else (["12kb_chat_ss", "32kb_rect_print", "32kb_rect_ss", "20kb_ss", "3kb_ss", "64kb_rect_print", "70kb", "100kb_rect"] if max(H, W) < 2200 else ["100kb_rect", "64kb_rect_print", "32kb_rect_print", "70kb", "50kb", "32kb_rect_ss", "12kb_chat_ss", "20kb_ss", "3kb_ss"])
    dx_map = {"100kb_rect": 2.50, "64kb_rect_print": 3.12, "32kb_rect_print": 3.55, "32kb_rect_ss": 1.65, "12kb_chat_ss": 1.68, "70kb": 2.55, "50kb": 2.95, "20kb_ss": 1.60, "3kb_ss": 2.75, "2mb": 2.70, "3.5mb_rect": 2.70}
    r_map = {"100kb_rect": 0.62, "64kb_rect_print": 0.62, "32kb_rect_print": 0.62, "32kb_rect_ss": 1.00, "12kb_chat_ss": 1.00, "70kb": 0.62, "50kb": 0.56, "20kb_ss": 1.00, "3kb_ss": 0.60, "2mb": 1.0, "3.5mb_rect": 1.0}

    last_err = None
    for pr in candidates:
        try:
            geom_preset = "32kb_rect_ss" if pr == "32kb_rect_print" else pr
            if pr in ("100kb_rect", "64kb_rect_print", "32kb_rect_print", "70kb", "3kb_ss"):
                use_cnn = hexcnn_net
            elif pr in ("32kb_rect_ss", "12kb_chat_ss", "20kb_ss"):
                use_cnn = hexss_net
            else:
                use_cnn = None
            dec = BlindAethelDecoder(
                dx=dx_map[pr], ldpc_m_b=None, preset=geom_preset, r_black=r_map[pr], hexcnn_net=use_cnn
            )
            data, report = dec.decode_image(img_u8, n_workers=8)
            sha = hashlib.sha256(data).hexdigest()
            msg = unpack_secret_payload(data)
            return {
                "preset": pr,
                "image_shape": [H, W],
                "payload_bytes": len(data),
                "sha256": sha,
                "decoded_secret_text": msg,
                "report": report,
            }
        except Exception as exc:
            last_err = f"{pr}: {exc}"
            continue
    raise RuntimeError(f"Could not decode {image_path}: {last_err}")


def create_challenges(artifact_dir: Path | None = None):
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    weights_path = repo_root / "weights" / "aethel_hexcnn_dx255.pt"
    hexcnn_net = train_or_load_hexcnn(weights_path=weights_path, dx_range=(2.42, 2.72), r_black=0.62, steps=500)
    hexss_net = train_or_load_hexss(weights_path=repo_root / "weights" / "aethel_hexss_20kb.pt", dx_range=(1.52, 1.68), r_black=1.0, steps=340)

    # Generate unpredictable runtime nonce so recovery genuinely comes from pixel decoding!
    tok_ss = secrets.token_hex(4).upper()
    tok_20 = secrets.token_hex(4).upper()
    tok_70 = secrets.token_hex(4).upper()
    msg_ss = f"AETHEL-SS-VERIFIED [{tok_ss}] | বাংলা + English OK! Pure 1-bit B&W HexResCNN@2.35 — 3.05 KB survived Snipping Tool + JPEG!"
    msg_20 = f"AETHEL-20KB-SS-WIN [{tok_20}] | 20.00 KB (6.94x Max QR!) Recovered Live from 1 MP Snipping Tool JPEG!"
    msg_70 = f"AETHEL-70KB-PROVEN [{tok_70}] | Full 71,680 Bytes (24.27x Max QR) via Hybrid HexResCNN + Poly-5 Rectification!"

    specs = [
        ("20kb_ss", 1.60, 1.00, msg_20, 202603, fig_dir / "aethel_20kb_ss_live.png", 0.78, 78, hexss_net),
        ("3kb_ss",  2.75, 0.60, msg_ss, 202601, fig_dir / "aethel_ss_live.png",      0.84, 80, hexcnn_net),
        ("70kb",    2.55, 0.62, msg_70, 202602, fig_dir / "aethel_70kb_live.png",    0.92, 88, hexcnn_net),
    ]

    manifest = {}
    for preset, dx, r_blk, secret_msg, seed, out_png, test_scale, jpg_q, net_use in specs:
        fcfg = FEC_PRESETS[preset]
        total_b = fcfg["num_stripes"] * fcfg["k_out"] * fcfg["payload_bytes_per_pkt"]
        payload = pack_secret_payload(secret_msg, total_b, seed=seed)
        orig_sha = hashlib.sha256(payload).hexdigest()

        coded = AethelFECCodec(preset=preset).encode(payload)
        master_bw = AethelDiskGeometry(dx=dx, r_black=r_blk, preset=preset).render(coded)
        Image.fromarray(master_bw).convert("1").save(out_png)
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(master_bw).convert("1").save(artifact_dir / out_png.name)

        # Verify against simulated Windows Snipping Tool + JPEG compression BEFORE finishing!
        sim_ss = simulate_windows_screenshot(master_bw, scale_factor=test_scale, jpeg_quality=jpg_q)
        dec = BlindAethelDecoder(dx=dx, ldpc_m_b=None, preset=preset, r_black=r_blk, hexcnn_net=net_use)
        rec_data, rep = dec.decode_image(sim_ss, n_workers=8)
        rec_sha = hashlib.sha256(rec_data).hexdigest()
        bit_err = int(np.sum(np.unpackbits(np.frombuffer(payload, np.uint8) ^ np.frombuffer(rec_data, np.uint8))))
        assert rec_sha == orig_sha and bit_err == 0, f"Screenshot verification failed on {preset}: {bit_err} bit errors!"
        assert unpack_secret_payload(rec_data) == secret_msg

        manifest[preset] = {
            "png_file": str(out_png),
            "master_shape": list(master_bw.shape),
            "payload_bytes": total_b,
            "sha256": orig_sha,
            "verified_jpeg_q": jpg_q,
            "verified_scale": test_scale,
            "verified_bit_errors": bit_err,
            "crc_passed": rep["fec_stats"]["crc_passed"],
            "total_packets": rep["fec_stats"]["total_packets"],
        }
        print(f"[CHALLENGE READY: {preset}] shape={master_bw.shape} | payload={total_b}B | "
              f"sim_JPG(scale={test_scale}, Q={jpg_q}) CRC={rep['fec_stats']['crc_passed']}/{rep['fec_stats']['total_packets']} "
              f"| bit_errors={bit_err} | SHA256={orig_sha}", flush=True)

    (results_dir / "live_challenge_hashes.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", default=None)
    args = ap.parse_args()
    create_challenges(Path(args.artifact_dir) if args.artifact_dir else None)
