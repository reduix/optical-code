# Bio-Optical Codes — AethelDisk & MorphoGlyph

**High-density monochrome optical data storage beyond conventional checkerboard barcodes.**

Strictly **1-bit Black & White (`0` / `255` ink only)**, non-QR optical storage architectures engineered around hexagonal lattices and bio-inspired neural glyphs.

The systems are evaluated end-to-end using a four-stage simulated physical channel covering:

- Printer ink bleed and optical defocus blur
- Perspective distortion and radial barrel lens warp
- Non-uniform illumination, shadows, and sensor noise
- Contiguous physical occlusion, tears, and damage

**Important:** All print-and-camera performance figures below are simulation results, not completed physical print experiments. Digital PDF generation and recovery are separately evaluated. Physical printer and smartphone camera validation remain future work.

---

## Two Complementary Architectures

| System | Design Paradigm | Target Medium / Scenario | Payload | vs. Max QR (2,953 B) | Simulated Channel Stress / Recovery | Bit Errors |
|---|---|---|---:|---:|---|---:|
| **AethelRect-3.5MB** | `61×82` non-QR 4:3 hex lattice, 4,984 sectors, 28-stripe GF(2⁸) MDS, 2D-DFE | High-resolution archival / lossless book PDF | **3.50 MB** | **1,243×** | Up to 20% packet destruction; raster PDF recovery: 4,924/4,984 CRCs | **0 / 29,360,128** |
| **AethelRect-500KB** | `23×31` self-identifying hex lattice, 690 sectors, compass-free BlindTileScanner | Nine overlapping 12 MP phone close-ups / book PDF | **500 KB** | **173.4×** | 8/9 photos without compass; 90° flipped tile; 669/690 unique packets | **0 / 4,096,000** |
| **MorphoRect-250KB** | `32×44` 16-ary neural glyph grid, 1,380 sectors, BlindMorphoTileScanner | Nine overlapping 12 MP phone close-ups | **250 KB** | **86.7×** | All nine tiles compass-free; 90° flipped tile; 1,330/1,380 unique packets | **0 / 2,048,000** |
| **MorphoRect-28KB** | `11×13` 16-ary neural glyph card, 141 sectors, 17×17 Poly-5 mesh, MorphoGlyphNet | Simulated 600 DPI print / JPEG Q=65 chat compression | **27.97 KB** | **9.7×** | Ink bleed 0.45, 1.65 px blur, 10% damage; 125/141 and 116/141 CRC passes | **0 / 229,104** |
| **AethelDisk-2MB** | Circular hexagonal honeycomb, Tri-Ring Polar Compass, 2D-DFE, QC-IRA-LDPC, 16-stripe GF(2⁸) Cauchy MDS | High-resolution archival storage | **2.00 MB** | **710×** | 16.5% disk destruction; 42/50 maximum stripe erasures | **0 / 16,777,216** |
| **AethelRect-100KB** | `15×19` rectangular hex lattice, Poly-5 mesh, HexResCNN, QC-IRA-LDPC, GF(2⁸) MDS | Single 12 MP 4:3 smartphone photo | **100 KB** | **34.68×** | 9.21% occlusion; 31 erased sectors within 54-sector MDS capacity | **0 / 819,200** |
| **AethelRect-Print-64KB** | `13×17` hex lattice, HexResCNN, GF(2⁸) MDS | Simulated 600 DPI office print and handheld camera | **64.06 KB** | **22.21×** | 0.45 ink bleed, 1.45 px blur, 9.18% damage; 181/206 CRC passes | **0 / 524,800** |
| **AethelRect-SS-32KB** | `11×15` hex lattice, HexSSNet, GF(2⁸) MDS | Approximately 1 MP monitor screenshot, JPEG Q=76 | **32 KB** | **11.10×** | 0.74× resize; 149/150 CRC passes | **0 / 262,144** |
| **AethelRect-ChatSS-12KB** | `7×11` hex lattice, HexSSNet, GF(2⁸) MDS | Uncropped 1024×576 chat screenshot, JPEG Q=76 | **12 KB** | **4.16×** | 60/62 CRC passes; 4.84 s decoding | **0 / 98,304** |
| **AethelDisk-70KB** | Circular hex mandala, Poly-5 surface rectification, HexResCNN, QC-IRA-LDPC, GF(2⁸) MDS | Simulated 12 MP smartphone capture | **70 KB** | **24.27×** | 13.78%–16.5% occlusion; hybrid neural equalization | **0 / 573,440** |
| **AethelDisk-50KB** | Circular hex mandala, Tri-Ring Polar Compass, 2D-DFE, QC-IRA-LDPC, GF(2⁸) MDS | Consumer smartphone camera simulation | **50 KB** | **17.34×** | 16.5% occlusion; up to 25.6% MDS capacity | **0 / 409,600** |
| **AethelDisk-20KB** | `11×11` circular hex mandala, HexSSNet, QC-IRA-LDPC, GF(2⁸) MDS | Approximately 1 MP monitor screenshot, JPEG Q=76 | **20 KB** | **6.94×** | 0.74×–0.78× resize; 73/74 CRC passes | **0 / 163,840** |
| **MorphoGlyph-40KB** | Twin-wing butterfly emblem, 16-ary STE-trained neural glyphs, PatchCNN, QC-IRA-LDPC, 2-stripe GF(2⁸) MDS | Simulated 12 MP smartphone capture | **40 KB** | **13.9×** | 13.85% occlusion; 281/344 CRC passes | **0 / 327,680** |

### Infinite-Zoom Vector PDF — 4.50 MB

A separate digital archival experiment encodes both 1-bit hexagonal data and 4-bit neural glyph data as native vector geometry inside an ISO 32000 PDF.

- No embedded raster images.
- No conventional file attachments.
- Native TrueType glyph outlines and vector geometry.
- Two independent recovery methods:
  - `BlindVectorZoomDecoder`
  - `DirectVectorGeometryDecoder`
- Exact recovery across 37,748,736 bits, with zero bit errors.

This is a digital PDF recovery experiment, distinct from physical print-and-camera validation.

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Individual Verification Commands

```bash
# 1. MorphoGlyph butterfly — 40 KB
python main.py morpho-40kb

# 2. AethelDisk — 50 KB
python main.py aethel-50kb

# 3. Hybrid AethelDisk + HexResCNN — 70 KB
python main.py aethel-70kb

# 4. AethelRect full-sensor — 100 KB
python main.py aethel-100kb-rect

# 5. Rectangular print and screenshot sweet spots
python main.py aethel-rect-sweetspots

# 6. Multi-paradigm optical density benchmark
python src/aethel_disk/benchmark_methods.py

# 7. Rule-3 evolutionary physics optimization
python main.py aethel-optimize

# 8. AethelDisk archival verification — 2 MB
python main.py aethel-2mb

# 9. AethelRect archival verification — 3.5 MB
python main.py aethel-3.5mb-rect

# 10. Compass-free 500 KB multi-shot tile sweep
python main.py aethel-tile-sweep

# 11. Raster book PDF generation and recovery
python main.py aethel-pdf-book

# 12. MorphoRect 250 KB multi-shot verification
python main.py morpho-multishot

# 13. MorphoRect 28 KB verification
python main.py morpho-28kb-realworld

# 14. Shape-aware guided capture system
python main.py morpho-guided

# 15. Peer-review benchmarks and validation suite
python main.py reviewer-benchmarks

# 16. Aligned A4 print-sheet generation
python main.py print-pack

# 17. Infinite-zoom 4.50 MB vector PDF generation and recovery
python main.py vector-pdf

# 18. Decode an existing PNG/JPG capture
python main.py decode-image figures/aethel_100kb_rect_12mp_photo.jpg --preset 100kb_rect
```

---

## Repository Structure

```text
bio-optical-codes/
├── main.py
├── requirements.txt
├── src/
│   ├── aethel_disk/
│   │   └── benchmark_methods.py
│   └── morpho_glyph/
├── weights/
│   └── MorphoGlyphNet weights
└── README.md
```

---

## Validation & Scientific Reproducibility

The current evaluation includes:

- Four-stage physical channel simulation.
- SHA-256 exact payload verification.
- QC-LDPC and Cauchy MDS error-recovery evaluation.
- Multi-seed Monte Carlo validation (N = 50).
- Evolutionary optimizer ablation against heuristic and random-search baselines.
- Simulated comparisons with Optar and JAB Code.
- Raster and vector PDF encoding and recovery.

**Current limitation:** Print-and-camera performance has not yet been established through physical experiments. Real printer, paper, lighting, and smartphone-camera validation is the next phase of this research.

---

## Research Paper

**Beyond Checkerboard Barcodes: Physically Grounded Monochrome Optical Storage from Kilobyte Mobile Bio-Glyphs to Multi-Megabyte Vector Archives**

Author: Reduin Rahman  
Independent Researcher · November 2026

---

## DOI & Research Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24679787.svg)](https://doi.org/10.5281/zenodo.24679787)

**DOI:** https://doi.org/10.5281/zenodo.24679787

---

## License

Apache License 2.0

See the `LICENSE` file for details.
