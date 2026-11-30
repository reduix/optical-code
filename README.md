# Bio-Optical Codes (`AethelDisk` & `MorphoGlyph`)

Strictly **1-bit Black & White (`0` / `255` ink only)**, zero-QR-square high-density 2D optical data storage systems engineered and verified end-to-end against brutal physical channel distortion (printer ink bleed, optical defocus blur, perspective tilt, radial barrel lens warp, uneven shadow lighting, sensor noise, and heavy physical occlusion).

## Two Complementary Architectures

| System | Design Paradigm | Target Medium | Verified Incompressible Payload | vs. Max QR (`2,953 B`) | Physical Destruction Survived | Bit Errors |
|---|---|---|---|---|---|---|
| **AethelRect-3.5MB (`4:3` Archival / PDF)** | **`61×82` Non-QR `4:3` Hex Lattice (`4,984` sectors)** + 28-Stripe `GF(2^8)` MDS + `2D-DFE` / Lossless Book PDF | High-Res Scanner / 2400 DPI Offset Press / Book PDF (`27.87 MB`, `0` attachments) | **3.50 MB** (`3,670,016 B`) | **1,243×** | **15.9%–20.0%** physical damage (`45/50` erasures) & `4,924/4,984` PDF extract | **0 / 29,360,128** |
| **AethelRect-500KB (`9`-Tile Sweep / PDF)** | **`23×31` Self-ID Hex Lattice (`690` sectors, shared whitening)** + **Compass-Free `BlindTileScanner`** | **9 Overlapping `12 MP` Phone Close-Ups (`Q=88`)** / `3.52 MB` Book PDF | **500.00 KB** (`512,000 B`) | **173.4×** | **8/9 photos have ZERO compass** (`90°` flipped, `0.088px` RMS, `669/690` pkts) | **0 / 4,096,000** |
| **MorphoRect-250KB (`4-Bit/Shape` Sweep)** | **`32×44` `16-ary` Neural Glyph Grid (`1,380` sectors)** + **Compass-Free `BlindMorphoTileScanner`** | **9 Overlapping `12 MP` Phone Close-Ups (`Q=88`, 0 compasses)** | **250.00 KB** (`256,000 B`) | **86.7×** | **`0/9` tiles have compass** (`90°` flipped, `0.077–0.091px` RMS, `1,330/1,380` pkts) | **0 / 2,048,000** |
| **MorphoRect-28KB (`Primary Real-World Std`)** | **`11×13` `16-ary` Neural Glyph Card (`141` sectors)** + **`17×17` Poly-5 Mesh + `MorphoGlyphNet`** | **Scalable: `7.0"×8.2"` @ `600 DPI` / `1.75"×2.05"` @ `2400 DPI` + `WhatsApp Q=65` (Pocket `7.3 KB` `3.84"` & `4.0 KB` `2.64"×3.24"` verified!)** | **27.97 KB** (`4.0–28.0 KB`) | **9.7×** (`1.4–9.7×`) | **`0.45` bleed + `1.65 px` shake + `10%` tear (`125/141`) & `Q=65` (`116/141`)** | **0 / 229,104** |
| **AethelDisk (Archival)** | Circular Hexagonal Honeycomb + Tri-Ring Polar Compass + Pilot 2D-DFE + QC-IRA-LDPC + 16-Stripe `GF(2^8)` Cauchy MDS | High-Res Scanner / 200+ MP Macro (`18,409 × 18,409` px) | **2.00 MB** (`2,097,152 B`) | **710×** | **16.5%** torn edge + thumbprints (up to **28.1%** MDS capacity) | **0 / 16,777,216** |
| **AethelRect-100KB (`4:3` Full Sensor)** | **`15×19` Non-QR Rectangular Hex Lattice (`254` sectors)** + Toothed Rectangular Bio-Corona + **Poly-5 + `HexResCNN`** + QC-IRA-LDPC + `GF(2^8)` MDS | Exact **`4:3` `12.00 MP` (`3,000×4,000` JPEG Q=90)** (`92.2%` sensor fill) | **100.00 KB** (`102,400 B`) | **34.68×** | **9.21%** torn corner + thumbprints + compass shadow (`31/54` erasures) | **0 / 819,200** |
| **AethelRect-Print-64KB (`600 DPI` Sweet Spot)** | **`13×17` Non-QR `4:3` Hex Lattice (`206` sectors)** + **`HexResCNN`** + `GF(2^8)` MDS | **`4.6"×3.5"` `600 DPI` Office Paper** + Handheld `12 MP` (`Q=85`) | **64.06 KB** (`65,600 B`) | **22.21×** | **`0.45` heavy bleed + `1.45 px` shake blur** + `9.18%` tear/mud (`25/46` erasures) | **0 / 524,800** |
| **AethelRect-SS-32KB (Screen Sweet Spot)** | **`11×15` Non-QR `4:3` Hex Lattice (`150` sectors)** + **`HexSSNet`** + `GF(2^8)` MDS | **`~1 MP` (`886×1,150` `Win+Shift+S` JPEG Q=76)** Monitor Screenshot | **32.00 KB** (`32,768 B`) | **11.10×** | **`0.74×` Lanczos resize + JPEG Q=76** (`1/22` erasure, `7.39s` decode) | **0 / 262,144** |
| **AethelRect-ChatSS-12KB (Uncropped `16:9` Chat)** | **`7×11` Non-QR `16:10` Hex Lattice (`62` sectors)** + **`HexSSNet`** + `GF(2^8)` MDS | **Uncropped `16:9` Chat Upload (`1,024×576` JPEG Q=76)** | **12.00 KB** (`12,288 B`) | **4.16×** | **Survives fullscreen `0.48×` chat cap + Win Photos bars (`60/62` CRC, `4.84s`)** | **0 / 98,304** |
| **AethelDisk-70KB (Hybrid CNN)** | Crisp `15×15` Circular Hex Mandala (`172` sectors) + **Poly-5 Surface Rectify + `HexResCNN`** + QC-IRA-LDPC + `GF(2^8)` MDS | Exact **`12.00 MP` (`3,464×3,464` JPEG Q=90)** | **70.00 KB** (`71,680 B`) | **24.27×** | **13.78%–16.5%** torn edge + thumbprints + compass shadow | **0 / 573,440** |
| **AethelDisk-50KB (Mobile)** | Crisp `15×15` Circular Hex Mandala (`172` sectors, smooth circular rim) + Tri-Ring Polar Compass + 2D-DFE + QC-IRA-LDPC + `GF(2^8)` Cauchy MDS | Consumer Camera (`4,178 × 4,178` px) | **50.00 KB** (`51,200 B`) | **17.34×** | **16.5%** torn edge + thumbprints (up to **25.6%** MDS capacity) | **0 / 409,600** |
| **AethelDisk-20KB (`1 MP` Screen)** | `11×11` Circular Hex Mandala (`74` sectors) + **`HexSSNet`** + QC-IRA-LDPC + `GF(2^8)` MDS | **`~1 MP` (`1,051×1,039` JPEG Q=76)** Monitor Screenshot | **20.00 KB** (`20,480 B`) | **6.94×** | **0.74×–0.78×** fractional resize + JPEG Q=76 (**13.5%** MDS parity) | **0 / 163,840** |
| **MorphoGlyph** | Twin-Wing Butterfly Bio-Emblem + 16-ary PyTorch STE Neural Bio-Glyphs (`12×12` curved ink strokes = 4 bits/symbol) + `PatchCNN` + QC-IRA-LDPC + 2-Stripe `GF(2^8)` MDS | Standard **12 MP Smartphone Camera** (`3,000 × 3,864` = `11.59 MP`) | **40.00 KB** (`40,960 B`) | **13.9×** | **13.85%** mud stains + scratch + torn wing tip (up to **25.6%** MDS capacity) | **0 / 327,680** |

## Visual Proofs

* **500 KB Compass-Free 9-Tile Phone Sweep Proof:** [figures/tile_sweep_500kb_overview.png](figures/tile_sweep_500kb_overview.png)
* **250 KB `4-Bit/Shape` Multi-Shot Phone Sweep & Ceiling:** [figures/morpho_rect_250kb_multishot_overview.png](figures/morpho_rect_250kb_multishot_overview.png)
* **28 KB (`MorphoRect-28KB`) Standalone 4-Bit Real-World Card:** [figures/morpho_rect_28kb_master.png](figures/morpho_rect_28kb_master.png)
* **28 KB `600 DPI` Shake Print & `WhatsApp Q=65` Proof:** [figures/morpho_rect_28kb_overview.png](figures/morpho_rect_28kb_overview.png)
* **Shape-Aware Guided Capture & Early-Stop Handoff Proof:** [figures/guided_morpho_system_overview.png](figures/guided_morpho_system_overview.png)
* **Peer-Review Validation (`Optar`/`JAB` Baselines, `N=50` Monte Carlo CI, & `25`-Gen `Rule-3` Ablation):** [figures/reviewer_benchmarks_overview.png](figures/reviewer_benchmarks_overview.png)
* **Infinite-Zoom True Vector PDF (`3.50 MB` 1-Bit + `1.00 MB` 4-Bit = `4.50 MB` Total, `16.84 MB` Spatial Type0 Vector Font PDF, `0` Raster Images, `4800%` Zoom Proof):** [figures/vector_pdf_zoom_proof.png](figures/vector_pdf_zoom_proof.png) & [figures/bio_optical_vector_max.pdf](figures/bio_optical_vector_max.pdf)
* **Aligned Printable A4 Test Sheets (`300`/`600 DPI` Safe PDF):** [figures/print_a4_all_3_sheets.pdf](figures/print_a4_all_3_sheets.pdf)
* **4-Bit/Shape (`16-ary`) vs. 1-Bit Rectangular Trade-Off:** [figures/shape_4bit_vs_1bit_analysis.png](figures/shape_4bit_vs_1bit_analysis.png)
* **Rectangular Print vs. Screenshot Sweet-Spot Curves:** [figures/rect_sweetspot_curves.png](figures/rect_sweetspot_curves.png)
* **Rectangular Print 64 KB & Screenshot 32 KB Verification:** [figures/aethel_rect_sweetspots_overview.png](figures/aethel_rect_sweetspots_overview.png)
* **Uncropped `16:9` Chat Screenshot (`1024×576` `Q=76`) 12 KB Proof:** [figures/aethel_rect_chat_12kb_1024x576_ss.jpg](figures/aethel_rect_chat_12kb_1024x576_ss.jpg)
* **AethelRect 100 KB (`4:3` `3,000×4,000` `12.00 MP` JPEG Capture):** [figures/aethel_100kb_rect_12mp_photo.jpg](figures/aethel_100kb_rect_12mp_photo.jpg)
* **AethelRect 100 KB Non-QR Rectangular Master:** [figures/aethel_100kb_rect_master.png](figures/aethel_100kb_rect_master.png)
* **AethelRect 100 KB Verification Overview:** [figures/aethel_100kb_rect_overview.png](figures/aethel_100kb_rect_overview.png)
* **AethelDisk 70 KB (`12.00 MP` Damaged JPEG Capture):** [figures/aethel_70kb_12mp_photo.jpg](figures/aethel_70kb_12mp_photo.jpg)
* **AethelDisk 70 KB Hybrid (`HexResCNN`) Disk:** [figures/aethel_70kb_master.png](figures/aethel_70kb_master.png)
* **AethelDisk 70 KB Verification:** [figures/aethel_70kb_overview.png](figures/aethel_70kb_overview.png)
* **AethelDisk 20 KB (`~1 MP` Screenshot Challenge):** [figures/aethel_20kb_ss_live.png](figures/aethel_20kb_ss_live.png)
* **Multi-Method Density Comparison Chart:** [figures/methods_density_comparison.png](figures/methods_density_comparison.png)
* **AethelDisk 50 KB Standalone Disk:** [figures/aethel_50kb_master.png](figures/aethel_50kb_master.png)
* **AethelDisk 50 KB Verification:** [figures/aethel_50kb_overview.png](figures/aethel_50kb_overview.png)
* **AethelDisk 2 MB Standalone Disk:** [figures/aethel_disk_master.png](figures/aethel_disk_master.png)
* **AethelDisk 2 MB Verification:** [figures/aethel_2mb_overview.png](figures/aethel_2mb_overview.png)
* **AethelRect 3.50 MB Archival Sheet:** [figures/aethel_3_5mb_rect_master.png](figures/aethel_3_5mb_rect_master.png)
* **AethelRect 3.50 MB Verification:** [figures/aethel_3_5mb_rect_overview.png](figures/aethel_3_5mb_rect_overview.png)
* **MorphoGlyph 40 KB 12 MP Phone Verification:** [figures/morpho_40kb_overview.png](figures/morpho_40kb_overview.png)
* **AI-Invented 16 B&W Bio-Glyph Alphabet:** [figures/morpho_16_neural_alphabet.png](figures/morpho_16_neural_alphabet.png)
* **Rule-3 Evolutionary Loss Curve:** [figures/rule3_optimization_curve.png](figures/rule3_optimization_curve.png)
* **Full Technical Paper:** [paper/RESEARCH_PAPER.md](paper/RESEARCH_PAPER.md)

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run 40.00 KB MorphoGlyph Butterfly 12 MP Smartphone Camera Verification (~23s)
python main.py morpho-40kb

# 2. Run 50.00 KB AethelDisk 15x15 Smartphone-Scale Verification (~17s)
python main.py aethel-50kb

# 3. Run 70.00 KB Hybrid AethelDisk + Neural HexResCNN Verification (~27s decode)
python main.py aethel-70kb

# 4. Run 100.00 KB AethelRect 4:3 (3,000x4,000 12.00 MP) Full-Sensor Verification (~34s decode)
python main.py aethel-100kb-rect

# 5. Run Rectangular Print (64 KB @ 600 DPI) + Screenshot (32 KB) Sweet-Spot Verification
python main.py aethel-rect-sweetspots

# 6. Run Multi-Paradigm Optical Density Benchmark (1-bit HexCNN vs 2-bit PAM vs Bio-Glyphs)
python src/aethel_disk/benchmark_methods.py

# 7. Run Rule-3 Evolutionary Physics Optimization (~32s)
python main.py aethel-optimize

# 8. Run Full 2.00 MB AethelDisk End-to-End Verification (~5 min)
python main.py aethel-2mb

# 9. Run Full 3.50 MB 4:3 Rectangular Archival Verification (~8 min)
python main.py aethel-3.5mb-rect

# 10. Run 500.00 KB Compass-Free 9-Photo Printed-Page Phone Sweep (~4 min)
python main.py aethel-tile-sweep

# 11. Generate & Decode Archival 500 KB & 3.50 MB Last-Page Book PDFs
python main.py aethel-pdf-book

# 12. Run 250.00 KB 4-Bit/Shape Compass-Free 9-Tile Phone Sweep + Real vs. Max Analysis
python main.py morpho-multishot

# 13. Generate Standalone 4-Bit MorphoRect-28KB Real-World Master & Verify 600 DPI + Q=65
python main.py morpho-28kb-realworld

# 14. Run Shape-Aware Guided Capture System (Overview Scout -> Distance/Pan Guide -> Early-Stop Decode)
python main.py morpho-guided

# 15. Run Peer-Review Benchmarks (JIT Latency Profile, Optar/JAB Baselines, N=50 Wilson CI, 25-Gen Rule-3 Ablation)
python main.py reviewer-benchmarks

# 16. Generate Aligned A4 600/300 DPI Real-Print Sheets & PDF Pack
python main.py print-pack

# 17. Generate Infinite-Zoom True Vector PDF (3.50 MB 1-Bit + 1.00 MB 4-Bit) & Run Dual Recovery Algorithms
python main.py vector-pdf

# 18. Blindly Decode Any PNG/JPG Camera Capture, A4 Print Photo, or Screenshot
python main.py decode-image figures/aethel_100kb_rect_12mp_photo.jpg --preset 100kb_rect
```

## Repository Structure

```text
bio-optical-codes/
├── main.py                      # Unified CLI entrypoint
├── requirements.txt
├── src/
│   ├── aethel_disk/             # 2 MB Circular Hexagonal Lattice & 2D-DFE Codec
│   └── morpho_glyph/            # 12 MP Neural Butterfly Bio-Glyph Codec (PyTorch)
├── weights/                     # Pre-trained 16-ary MorphoGlyphNet weights
├── results/                     # Verified JSON telemetry & SHA-256 proofs
├── figures/                     # Overview & macro visual verification plots
└── paper/
    └── RESEARCH_PAPER.md        # Full formal research paper
```
[![DOI](https://zenodo.org)](https://doi.org)

📄 **Read the Full Paper:** [Beyond Checkerboard Barcodes (Zenodo Preprint)](https://doi.org)
