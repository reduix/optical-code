"""
Unified CLI Entrypoint for Bio-Optical Codes (AethelDisk + MorphoGlyph).
Run end-to-end simulations, Rule-3 evolutionary physics optimization, or 12 MP phone verification.
"""

import sys
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def run_aethel_2mb():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_full_2mb_test
    run_full_2mb_test.main()


def run_aethel_3_5mb_rect():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_3_5mb_rect_test
    run_3_5mb_rect_test.main()


def run_aethel_50kb():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_50kb_test
    run_50kb_test.main()


def run_aethel_70kb(retrain: bool = False):
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_70kb_test
    run_70kb_test.main(retrain=retrain)


def run_aethel_100kb_rect(retrain: bool = False):
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_100kb_rect_test
    run_100kb_rect_test.main(retrain=retrain)


def run_aethel_rect_sweetspots():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_rect_sweetspots_test
    run_rect_sweetspots_test.main()


def run_aethel_tile_sweep():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_tile_sweep_test
    run_tile_sweep_test.main()


def run_aethel_pdf_book():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import pdf_vector_book
    pdf_vector_book.main()


def run_decode_image(image_path: str, preset: str | None = None):
    import json
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import live_challenge
    res = live_challenge.blind_decode_file(Path(image_path), preset=preset)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def run_aethel_optimize():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import optimize_physics
    optimize_physics.run_evolutionary_search(REPO_ROOT / "results", generations=8, pop_size=8)


def run_morpho_40kb(retrain: bool = False):
    sys.path.insert(0, str(REPO_ROOT / "src" / "morpho_glyph"))
    import run_morpho_64kb_test
    run_morpho_64kb_test.main(retrain=retrain)


def run_morpho_multishot():
    sys.path.insert(0, str(REPO_ROOT / "src" / "morpho_glyph"))
    import run_morpho_multishot_250kb
    run_morpho_multishot_250kb.main()


def run_morpho_28kb_realworld():
    sys.path.insert(0, str(REPO_ROOT / "src" / "morpho_glyph"))
    import run_morpho_28kb_realworld
    run_morpho_28kb_realworld.main()


def run_morpho_guided():
    sys.path.insert(0, str(REPO_ROOT / "src" / "morpho_glyph"))
    import guided_scanner
    guided_scanner.main()


def run_reviewer_benchmarks():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import run_reviewer_benchmarks
    run_reviewer_benchmarks.main()


def run_print_pack():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import generate_print_pack
    generate_print_pack.main()


def run_vector_pdf():
    sys.path.insert(0, str(REPO_ROOT / "src" / "aethel_disk"))
    import vector_pdf_codec
    vector_pdf_codec.main()


def main():
    parser = argparse.ArgumentParser(
        description="Bio-Optical Codes: Non-QR Pure Black & White High-Capacity Optical Storage"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("aethel-2mb", help="Run full 2.00 MB AethelDisk encode -> physical sim -> blind decode test")
    sub.add_parser("aethel-3.5mb-rect", help="Run full 3.50 MB Archival AethelRect (4:3 61x82) end-to-end verification")
    sub.add_parser("aethel-50kb", help="Run 50.00 KB crisp 15x15 AethelDisk smartphone-scale verification")
    p_70 = sub.add_parser("aethel-70kb", help="Run 70.00 KB Hybrid AethelDisk + Neural HexResCNN verification")
    p_70.add_argument("--retrain", action="store_true", help="Retrain HexResCNN PyTorch weights from scratch")
    p_100r = sub.add_parser("aethel-100kb-rect", help="Run 100.00 KB AethelRect 4:3 (3000x4000 12 MP) full-sensor verification")
    p_100r.add_argument("--retrain", action="store_true", help="Retrain HexResCNN PyTorch weights from scratch")
    sub.add_parser("aethel-rect-sweetspots", help="Run 64 KB Print + 32 KB Screenshot rectangular sweet-spot verification & plots")
    sub.add_parser("aethel-tile-sweep", help="Run 500.00 KB compass-free 9-tile 12 MP phone close-up sweep test")
    sub.add_parser("aethel-pdf-book", help="Generate & decode archival 500 KB / 3.50 MB optical PDF book pages")
    sub.add_parser("aethel-optimize", help="Run Rule-3 evolutionary physics & equalizer optimization")
    p_morpho = sub.add_parser("morpho-40kb", help="Run 40.00 KB MorphoGlyph Butterfly 12 MP phone-camera test")
    p_morpho.add_argument("--retrain", action="store_true", help="Retrain MorphoGlyphNet PyTorch weights from scratch")
    sub.add_parser("morpho-multishot", help="Run 250.00 KB 4-bit/shape compass-free 9-tile 12 MP phone sweep test")
    sub.add_parser("morpho-28kb-realworld", help="Generate & verify MorphoRect-28KB (Primary Real-World 4-bit Standard) on 600 DPI Print & WhatsApp Q65")
    sub.add_parser("morpho-guided", help="Run Shape-Aware Guided Capture System (Overview Detect -> Distance & Target Guidance -> Decoder Handoff)")
    sub.add_parser("reviewer-benchmarks", help="Run Optar/PaperBack/JAB baselines, N=50 multi-seed CI stats, JIT latency profile & 25-gen Rule-3 ablation")
    sub.add_parser("print-pack", help="Generate & verify printable 600/300 DPI master PNGs + aligned A4 sheets/PDF")
    sub.add_parser("vector-pdf", help="Generate infinite-zoom true vector PDF (3.50 MB 1-bit + 1.00 MB 4-bit) & run zoom + stream recovery")
    p_dec = sub.add_parser("decode-image", help="Blindly decode a user PNG/JPG screenshot or real camera photo")
    p_dec.add_argument("image_path", help="Path to PNG/JPG image, screenshot, or printed camera capture")
    p_dec.add_argument("--preset", default=None, choices=["morpho_7kb", "morpho_28kb", "32kb_rect_print", "64kb_rect_print", "100kb_rect", "32kb_rect_ss", "12kb_chat_ss", "20kb_ss", "3kb_ss", "70kb", "50kb", "2mb", "3.5mb_rect"], help="Optional explicit preset")

    args = parser.parse_args()
    if args.command == "aethel-2mb":
        run_aethel_2mb()
    elif args.command == "aethel-3.5mb-rect":
        run_aethel_3_5mb_rect()
    elif args.command == "aethel-50kb":
        run_aethel_50kb()
    elif args.command == "aethel-70kb":
        run_aethel_70kb(retrain=args.retrain)
    elif args.command == "aethel-100kb-rect":
        run_aethel_100kb_rect(retrain=args.retrain)
    elif args.command == "aethel-rect-sweetspots":
        run_aethel_rect_sweetspots()
    elif args.command == "aethel-tile-sweep":
        run_aethel_tile_sweep()
    elif args.command == "aethel-pdf-book":
        run_aethel_pdf_book()
    elif args.command == "aethel-optimize":
        run_aethel_optimize()
    elif args.command == "morpho-40kb":
        run_morpho_40kb(retrain=args.retrain)
    elif args.command == "morpho-multishot":
        run_morpho_multishot()
    elif args.command == "morpho-28kb-realworld":
        run_morpho_28kb_realworld()
    elif args.command == "morpho-guided":
        run_morpho_guided()
    elif args.command == "reviewer-benchmarks":
        run_reviewer_benchmarks()
    elif args.command == "print-pack":
        run_print_pack()
    elif args.command == "vector-pdf":
        run_vector_pdf()
    elif args.command == "decode-image":
        run_decode_image(args.image_path, preset=args.preset)


if __name__ == "__main__":
    main()
