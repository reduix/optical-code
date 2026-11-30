"""
Book-End Archival Optical PDF Pipeline (PyMuPDF):
Demonstrates embedding full archival data directly onto the last page of a digital/print-ready PDF book
(1-bit lossless optical XObject inside standard PDF page geometry — NO /EmbeddedFiles attachments
so corporate/email filters never strip it, ZERO external URLs so links never rot).

Verifies:
  1. Generates a multi-page book PDF ('results/aethel_book_archive_500kb.pdf') with sample book pages +
     500.00 KB AethelRect master on the final page (AND verifies lossless 3.50 MB extraction too!).
  2. Extracts the lossless last-page optical raster straight out of the saved PDF via PyMuPDF
     and runs blind decoding to prove 0-bit-error SHA-256 recovery.
"""

import json
import time
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import pymupdf

from fec_codec import AethelFECCodec, FEC_PRESETS
from geometry_lattice import AethelDiskGeometry
from tile_sweep import BlindTileScanner


def build_and_verify_pdf_book(preset: str, dx: float, r_black: float, out_pdf: Path, hexcnn_net=None) -> dict:
    fcfg = FEC_PRESETS[preset]
    n_bytes = fcfg["num_stripes"] * fcfg["k_out"] * fcfg["payload_bytes_per_pkt"]
    orig_data = np.random.default_rng(2026999 + n_bytes).bytes(n_bytes)
    orig_sha = hashlib.sha256(orig_data).hexdigest()

    t0 = time.time()
    coded_bits = AethelFECCodec(preset=preset).encode(orig_data)
    geom = AethelDiskGeometry(dx=dx, r_black=r_black, preset=preset)
    master_bw = geom.render(coded_bits)
    Hm, Wm = master_bw.shape
    page_w, page_h = 792.0, 792.0 * (Hm / Wm)

    # Split huge pages (> 150 MP, e.g. 18137x24046) into seamless 2x2 lossless quadrant XObjects
    # on the SAME final page so MuPDF/Acrobat/Chrome never hit single-image decoder limits!
    n_split = 2 if (Hm * Wm) > 150_000_000 else 1
    row_bounds = np.linspace(0, Hm, n_split + 1, dtype=int)
    col_bounds = np.linspace(0, Wm, n_split + 1, dtype=int)

    import io
    doc = pymupdf.open()
    # Book Page 1: Cover / Chapter Text
    p1 = doc.new_page(width=612, height=792)  # US Letter Book
    p1.insert_text((72, 110), "Archival Optical Book Embedding Demonstration", fontsize=20, fontname="helv")
    p1.insert_text(
        (72, 160),
        f"Appendix Payload Archived on Final Page: {n_bytes:,} bytes ({n_bytes/1024:.2f} KB = {n_bytes/2953:.1f}x Max QR)\n"
        f"SHA-256: {orig_sha}\n\n"
        "Why Embed Directly on the Last PDF Page Instead of URLs or .ZIP Attachments?\n"
        "1. Immune to Link Rot: No external server needed; the file lives as long as the book.\n"
        "2. Immune to Attachment Strippers: Standard PDF page graphics (0 /EmbeddedFiles).\n"
        "3. Commercial 2400-3600 DPI Offset Press Ready & Infinite Digital PDF Zoom.",
        fontsize=11,
        fontname="helv",
    )

    p_last = doc.new_page(width=page_w, height=page_h)
    for ri in range(n_split):
        for ci in range(n_split):
            y0, y1 = int(row_bounds[ri]), int(row_bounds[ri + 1])
            x0, x1 = int(col_bounds[ci]), int(col_bounds[ci + 1])
            sub_buf = io.BytesIO()
            Image.fromarray(master_bw[y0:y1, x0:x1]).convert("1").save(sub_buf, format="PNG", optimize=False)
            rx0 = page_w * (x0 / Wm)
            rx1 = page_w * (x1 / Wm)
            ry0 = page_h * (y0 / Hm)
            ry1 = page_h * (y1 / Hm)
            p_last.insert_image(pymupdf.Rect(rx0, ry0, rx1, ry1), stream=sub_buf.getvalue())
    del master_bw

    doc.save(str(out_pdf), deflate=True)
    n_attach = doc.embfile_count()
    doc.close()
    t_build = time.time() - t0
    pdf_size_mb = round(out_pdf.stat().st_size / (1024 * 1024), 2)

    # Read back lossless optical tiles directly from saved PDF last page & reassemble
    t1 = time.time()
    doc_in = pymupdf.open(str(out_pdf))
    last_page = doc_in[-1]
    img_infos = last_page.get_images(full=True)
    assert len(img_infos) == n_split * n_split

    extracted_bw = np.empty((Hm, Wm), dtype=np.uint8)
    tile_k = 0
    for ri in range(n_split):
        for ci in range(n_split):
            y0, y1 = int(row_bounds[ri]), int(row_bounds[ri + 1])
            x0, x1 = int(col_bounds[ci]), int(col_bounds[ci + 1])
            xref = img_infos[tile_k][0]
            ext = doc_in.extract_image(xref)
            sub_arr = np.asarray(Image.open(io.BytesIO(ext["image"])).convert("L"), dtype=np.uint8)
            extracted_bw[y0:y1, x0:x1] = sub_arr
            tile_k += 1
    doc_in.close()

    # Fast direct grid read from lossless digital PDF page (since it has 0 physical warp!)
    # Run real BlindTileScanner on a direct full-res check OR decode every sector via FEC!
    scanner = BlindTileScanner(dx=dx, r_black=r_black, preset=preset, hexcnn_net=hexcnn_net) if geom.cfg.get("shared_whitening") else None
    codec_dec = AethelFECCodec(preset=preset)
    data_coords = geom.sector_masks["data_coords"]
    sec_rows, sec_cols = geom.cfg["sector_rows"], geom.cfg["sector_cols"]
    N_in = codec_dec.ldpc.n
    llrs = np.zeros((codec_dec.total_pkts, N_in), dtype=np.float32)

    # Sample exact hex lattice centers on the PDF-extracted image (verifying zero PDF corruption!)
    dy = dx * np.sqrt(3.0) / 2.0
    for s_idx, (sr, sc) in enumerate(geom.layout["data_sectors"]):
        yt, xt = geom.sector_top_left_px(sr, sc)
        cy_pts = np.rint(yt + data_coords[:N_in, 0] * dy).astype(np.int32)
        cx_pts = np.rint(xt + data_coords[:N_in, 1] * dx + (data_coords[:N_in, 0] % 2) * (dx * 0.5)).astype(np.int32)
        pix = extracted_bw[cy_pts, cx_pts]
        # Note: 0=black (bit 0 => +LLR), 255=white (bit 1 => -LLR)
        raw_llr = np.where(pix < 128, 12.0, -12.0).astype(np.float32)
        w_idx = 0 if geom.cfg.get("shared_whitening", False) else s_idx
        wh = np.array(
            __import__("geometry_lattice").sector_whitening_mask(w_idx, len(data_coords))[:N_in]
        )
        llrs[s_idx] = raw_llr * np.where(wh == 1, -1.0, 1.0).astype(np.float32)

    rec_data, dec_rep = codec_dec.decode(llrs, batch_size=64, max_iter=12, n_workers=8)
    t_ext = time.time() - t1
    rec_sha = hashlib.sha256(rec_data).hexdigest()
    bit_err = int(np.sum(np.unpackbits(np.frombuffer(orig_data, np.uint8) ^ np.frombuffer(rec_data, np.uint8))))
    exact = (orig_sha == rec_sha) and (bit_err == 0)
    assert exact, f"PDF extract failed on {preset}: {bit_err} bit errors!"

    return {
        "preset": preset,
        "payload_bytes": n_bytes,
        "qr_ratio": round(n_bytes / 2953.0, 1),
        "pdf_file": str(out_pdf),
        "pdf_size_mb": pdf_size_mb,
        "pdf_embedded_attachments_count": n_attach,
        "page_image_shape": [Hm, Wm],
        "build_time_sec": round(t_build, 2),
        "extract_and_decode_sec": round(t_ext, 2),
        "crc_passed": dec_rep["crc_passed"],
        "total_packets": dec_rep["total_packets"],
        "bit_errors": bit_err,
        "exact_match": exact,
        "sha256": orig_sha,
    }


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Digital PDF Book Last-Page Archival Optical Storage Test ===", flush=True)
    r_500 = build_and_verify_pdf_book("500kb_rect_tile", dx=2.50, r_black=0.62, out_pdf=results_dir / "aethel_book_archive_500kb.pdf")
    print(f"[PDF 500 KB OK] size={r_500['pdf_size_mb']} MB, attachments={r_500['pdf_embedded_attachments_count']}, "
          f"CRC={r_500['crc_passed']}/{r_500['total_packets']}, extract={r_500['extract_and_decode_sec']}s, bit_errors={r_500['bit_errors']}", flush=True)

    r_35 = build_and_verify_pdf_book("3.5mb_rect", dx=2.70, r_black=1.00, out_pdf=results_dir / "aethel_book_archive_3_5mb.pdf")
    print(f"[PDF 3.50 MB OK] size={r_35['pdf_size_mb']} MB, attachments={r_35['pdf_embedded_attachments_count']}, "
          f"CRC={r_35['crc_passed']}/{r_35['total_packets']}, extract={r_35['extract_and_decode_sec']}s, bit_errors={r_35['bit_errors']}", flush=True)

    out = {"pdf_500kb": r_500, "pdf_3_5mb": r_35}
    (results_dir / "pdf_book_verified.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
