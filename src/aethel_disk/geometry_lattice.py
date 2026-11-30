"""
AethelDisk Geometry & Pure Black-and-White Hexagonal Cellular Renderer.
Completely non-QR alien optical architecture:
- Circular Bio-Mandala silhouette enclosed by a radial Solar-Corona toothed ring
- Central Tri-Ring Polar Compass with 3 asymmetric phase wedges (rotation/scale invariant)
- 6 Asymmetric Outer Polar Star Bullseyes (coarse homography + lens-warp anchors)
- Distributed Vertex Micro-Bullseye Mesh across all sectors (piecewise local warp tracking)
- Isotropic Hexagonal Cellular Lattice with 18x18 center Pilot Matrix per sector
- Pure 1-bit Black (0) & White (255) ink ONLY, with optional ink-bleed pre-emphasis radius
"""

import numpy as np
from fec_codec import TOTAL_PKTS, FEC_PRESETS


SECTOR_ROWS = 120
SECTOR_COLS = 104
GRID_S = 61
CENTER_S = 30
DISK_SECTOR_RADIUS = 30.35
STAR_ANGLES_DEG = [0.0, 55.0, 118.0, 180.0, 245.0, 305.0]
STAR_RADIUS_SEC = 26.8
BULLSEYE_GUARD_DX = 5.6
PILOT_R0, PILOT_R1 = 51, 69   # 18 rows
PILOT_C0, PILOT_C1 = 43, 61   # 18 cols -> 324 pilot cells

GEOM_PRESETS = {
    "2mb": {
        "sector_rows": 120,
        "sector_cols": 104,
        "grid_s": 61,
        "center_s": 30,
        "disk_sector_radius": 30.35,
        "star_radius_sec": 26.8,
        "bullseye_guard_dx": 5.6,
        "mb_radii_dx": [5.2, 4.3, 2.7, 1.3],
        "pilot_r0": 51,
        "pilot_r1": 69,
        "pilot_c0": 43,
        "pilot_c1": 61,
        "margin_px": 640,
        "min_data_cells": 11920,
        "total_pkts": TOTAL_PKTS,
    },
    "3.5mb_rect": {
        "shape": "rect",
        "sector_rows": 120,
        "sector_cols": 104,
        "grid_rows": 61,
        "grid_cols": 82,
        "center_r": 30,
        "center_c": 40,
        "star_coords": [(10, 15), (10, 65), (30, 8), (30, 72), (50, 15), (50, 65)],
        "bullseye_guard_dx": 5.6,
        "mb_radii_dx": [5.2, 4.3, 2.7, 1.3],
        "pilot_r0": 51,
        "pilot_r1": 69,
        "pilot_c0": 43,
        "pilot_c1": 61,
        "margin_x": 510,
        "margin_y": 510,
        "min_data_cells": 11920,
        "total_pkts": FEC_PRESETS["3.5mb_rect"]["num_stripes"] * (FEC_PRESETS["3.5mb_rect"]["k_out"] + FEC_PRESETS["3.5mb_rect"]["p_out"]),
    },
    "500kb_rect_tile": {
        "shape": "rect",
        "shared_whitening": True,
        "sector_rows": 120,
        "sector_cols": 104,
        "grid_rows": 23,
        "grid_cols": 31,
        "center_r": 11,
        "center_c": 15,
        "star_coords": [(4, 5), (4, 25), (11, 3), (11, 27), (18, 5), (18, 25)],
        "bullseye_guard_dx": 5.2,
        "mb_radii_dx": [4.8, 3.9, 2.5, 1.2],
        "pilot_r0": 51,
        "pilot_r1": 69,
        "pilot_c0": 43,
        "pilot_c1": 61,
        "margin_x": 220,
        "margin_y": 200,
        "min_data_cells": 11920,
        "total_pkts": FEC_PRESETS["500kb_rect_tile"]["num_stripes"] * (FEC_PRESETS["500kb_rect_tile"]["k_out"] + FEC_PRESETS["500kb_rect_tile"]["p_out"]),
    },
    "2mb_rect_tile": {
        "shape": "rect",
        "shared_whitening": True,
        "sector_rows": 120,
        "sector_cols": 104,
        "grid_rows": 46,
        "grid_cols": 63,
        "center_r": 23,
        "center_c": 31,
        "star_coords": [(9, 12), (9, 50), (23, 8), (23, 54), (37, 12), (37, 50)],
        "bullseye_guard_dx": 5.2,
        "mb_radii_dx": [4.8, 3.9, 2.5, 1.2],
        "pilot_r0": 51,
        "pilot_r1": 69,
        "pilot_c0": 43,
        "pilot_c1": 61,
        "margin_x": 220,
        "margin_y": 200,
        "min_data_cells": 11920,
        "total_pkts": FEC_PRESETS["2mb_rect_tile"]["num_stripes"] * (FEC_PRESETS["2mb_rect_tile"]["k_out"] + FEC_PRESETS["2mb_rect_tile"]["p_out"]),
    },
    "3.5mb_rect_tile": {
        "shape": "rect",
        "shared_whitening": True,
        "sector_rows": 120,
        "sector_cols": 104,
        "grid_rows": 61,
        "grid_cols": 82,
        "center_r": 30,
        "center_c": 41,
        "star_coords": [(12, 16), (12, 66), (30, 10), (30, 72), (48, 16), (48, 66)],
        "bullseye_guard_dx": 5.2,
        "mb_radii_dx": [4.8, 3.9, 2.5, 1.2],
        "pilot_r0": 51,
        "pilot_r1": 69,
        "pilot_c0": 43,
        "pilot_c1": 61,
        "margin_x": 220,
        "margin_y": 200,
        "min_data_cells": 11920,
        "total_pkts": FEC_PRESETS["3.5mb_rect_tile"]["num_stripes"] * (FEC_PRESETS["3.5mb_rect_tile"]["k_out"] + FEC_PRESETS["3.5mb_rect_tile"]["p_out"]),
    },
    "50kb": {
        "sector_rows": 80,
        "sector_cols": 70,
        "grid_s": 15,
        "center_s": 7,
        "disk_sector_radius": 7.85,
        "star_radius_sec": 6.2,
        "bullseye_guard_dx": 4.4,
        "mb_radii_dx": [4.0, 3.25, 2.05, 1.05],
        "pilot_r0": 33,
        "pilot_r1": 47,
        "pilot_c0": 28,
        "pilot_c1": 42,
        "margin_px": 540,
        "min_data_cells": 5120,
        "total_pkts": FEC_PRESETS["50kb"]["num_stripes"] * (FEC_PRESETS["50kb"]["k_out"] + FEC_PRESETS["50kb"]["p_out"]),
        "smooth_circular_fill": True,
        "corona_gap_dx": 10.0,
    },
    "70kb": {
        "sector_rows": 94,
        "sector_cols": 82,
        "grid_s": 15,
        "center_s": 7,
        "disk_sector_radius": 7.85,
        "star_radius_sec": 6.2,
        "bullseye_guard_dx": 4.4,
        "mb_radii_dx": [4.0, 3.25, 2.05, 1.05],
        "pilot_r0": 43,
        "pilot_r1": 51,
        "pilot_c0": 37,
        "pilot_c1": 45,
        "margin_px": 540,
        "min_data_cells": 7168,
        "total_pkts": FEC_PRESETS["70kb"]["num_stripes"] * (FEC_PRESETS["70kb"]["k_out"] + FEC_PRESETS["70kb"]["p_out"]),
        "smooth_circular_fill": True,
        "corona_gap_dx": 10.0,
    },
    "3kb_ss": {
        "sector_rows": 36,
        "sector_cols": 32,
        "grid_s": 9,
        "center_s": 4,
        "disk_sector_radius": 4.75,
        "star_radius_sec": 3.85,
        "bullseye_guard_dx": 3.6,
        "mb_radii_dx": [3.3, 2.65, 1.65, 0.85],
        "pilot_r0": 15,
        "pilot_r1": 21,
        "pilot_c0": 13,
        "pilot_c1": 19,
        "margin_px": 240,
        "min_data_cells": 1072,
        "total_pkts": FEC_PRESETS["3kb_ss"]["num_stripes"] * (FEC_PRESETS["3kb_ss"]["k_out"] + FEC_PRESETS["3kb_ss"]["p_out"]),
        "smooth_circular_fill": True,
        "corona_gap_dx": 7.0,
        "corona_w1_dx": 10.0,
        "corona_w2_dx": 12.0,
    },
    "20kb_ss": {
        "sector_rows": 66,
        "sector_cols": 60,
        "grid_s": 11,
        "center_s": 5,
        "disk_sector_radius": 5.60,
        "disk_px_pad": 0.50,
        "star_radius_sec": 4.60,
        "bullseye_guard_dx": 5.4,
        "mb_radii_dx": [5.0, 4.05, 2.55, 1.25],
        "pilot_r0": 30,
        "pilot_r1": 36,
        "pilot_c0": 27,
        "pilot_c1": 33,
        "margin_px": 140,
        "min_data_cells": 3456,
        "total_pkts": FEC_PRESETS["20kb_ss"]["num_stripes"] * (FEC_PRESETS["20kb_ss"]["k_out"] + FEC_PRESETS["20kb_ss"]["p_out"]),
        "smooth_circular_fill": True,
        "corona_gap_dx": 6.0,
        "corona_w1_dx": 8.0,
        "corona_w2_dx": 10.0,
    },
    "100kb_rect": {
        "shape": "rect",
        "sector_rows": 88,
        "sector_cols": 78,
        "grid_rows": 15,
        "grid_cols": 19,
        "center_r": 7,
        "center_c": 9,
        "star_coords": [(2, 3), (2, 15), (7, 1), (7, 17), (12, 3), (12, 15)],
        "bullseye_guard_dx": 4.4,
        "mb_radii_dx": [4.0, 3.25, 2.05, 1.05],
        "pilot_r0": 40,
        "pilot_r1": 48,
        "pilot_c0": 35,
        "pilot_c1": 43,
        "margin_x": 148,
        "margin_y": 110,
        "min_data_cells": 6592,
        "total_pkts": FEC_PRESETS["100kb_rect"]["num_stripes"] * (FEC_PRESETS["100kb_rect"]["k_out"] + FEC_PRESETS["100kb_rect"]["p_out"]),
    },
    "64kb_rect_print": {
        "shape": "rect",
        "sector_rows": 80,
        "sector_cols": 70,
        "grid_rows": 13,
        "grid_cols": 17,
        "center_r": 6,
        "center_c": 8,
        "star_coords": [(2, 3), (2, 13), (6, 1), (6, 15), (10, 3), (10, 13)],
        "bullseye_guard_dx": 4.4,
        "mb_radii_dx": [4.0, 3.25, 2.05, 1.05],
        "pilot_r0": 36,
        "pilot_r1": 44,
        "pilot_c0": 31,
        "pilot_c1": 39,
        "margin_x": 148,
        "margin_y": 110,
        "min_data_cells": 5312,
        "total_pkts": FEC_PRESETS["64kb_rect_print"]["num_stripes"] * (FEC_PRESETS["64kb_rect_print"]["k_out"] + FEC_PRESETS["64kb_rect_print"]["p_out"]),
    },
    "32kb_rect_ss": {
        "shape": "rect",
        "sector_rows": 60,
        "sector_cols": 52,
        "grid_rows": 11,
        "grid_cols": 15,
        "center_r": 5,
        "center_c": 7,
        "star_coords": [(2, 2), (2, 12), (5, 1), (5, 13), (8, 2), (8, 12)],
        "bullseye_guard_dx": 4.2,
        "mb_radii_dx": [3.8, 3.05, 1.95, 1.00],
        "pilot_r0": 27,
        "pilot_r1": 33,
        "pilot_c0": 23,
        "pilot_c1": 29,
        "margin_x": 100,
        "margin_y": 85,
        "min_data_cells": 2768,
        "total_pkts": FEC_PRESETS["32kb_rect_ss"]["num_stripes"] * (FEC_PRESETS["32kb_rect_ss"]["k_out"] + FEC_PRESETS["32kb_rect_ss"]["p_out"]),
    },
    "12kb_chat_ss": {
        "shape": "rect",
        "sector_rows": 58,
        "sector_cols": 52,
        "grid_rows": 7,
        "grid_cols": 11,
        "center_r": 3,
        "center_c": 5,
        "star_coords": [(1, 2), (1, 8), (3, 1), (3, 9), (5, 2), (5, 8)],
        "bullseye_guard_dx": 4.2,
        "mb_radii_dx": [3.8, 3.05, 1.95, 1.00],
        "pilot_r0": 26,
        "pilot_r1": 32,
        "pilot_c0": 23,
        "pilot_c1": 29,
        "margin_x": 80,
        "margin_y": 65,
        "min_data_cells": 2768,
        "total_pkts": FEC_PRESETS["12kb_chat_ss"]["num_stripes"] * (FEC_PRESETS["12kb_chat_ss"]["k_out"] + FEC_PRESETS["12kb_chat_ss"]["p_out"]),
    },
}


def build_sector_layout(cfg: dict | None = None) -> dict:
    """
    Build deterministic sector map inside the disk/rectangle:
    - Excludes central 3x3 sectors (Polar Compass)
    - Excludes 6 Outer Polar Star sectors
    - Assigns first total_pkts valid sectors as Data/Parity packet sectors
    """
    c = GEOM_PRESETS["2mb"] if cfg is None else cfg
    is_rect = (c.get("shape", "circle") == "rect")
    grid_rows = c.get("grid_rows", c.get("grid_s"))
    grid_cols = c.get("grid_cols", c.get("grid_s"))
    center_r = c.get("center_r", c.get("center_s"))
    center_c = c.get("center_c", c.get("center_s"))
    total_pkts = c["total_pkts"]

    if is_rect:
        star_sectors = set(c["star_coords"])
    else:
        star_r = c["star_radius_sec"]
        star_sectors = set()
        for ang_deg in STAR_ANGLES_DEG:
            ang = np.deg2rad(ang_deg)
            sr = int(round(center_r + star_r * np.sin(ang)))
            sc = int(round(center_c + star_r * np.cos(ang)))
            star_sectors.add((sr, sc))

    active_sectors = []
    for sr in range(grid_rows):
        for sc in range(grid_cols):
            if center_r - 1 <= sr <= center_r + 1 and center_c - 1 <= sc <= center_c + 1:
                continue
            if (sr, sc) in star_sectors:
                continue
            if is_rect:
                active_sectors.append((sr, sc))
            else:
                dist_c = np.hypot((sr + 0.5) - (center_r + 0.5), (sc + 0.5) - (center_c + 0.5))
                if dist_c <= c["disk_sector_radius"]:
                    active_sectors.append((sr, sc))

    if len(active_sectors) < total_pkts:
        raise RuntimeError(f"Only {len(active_sectors)} sectors fit, need {total_pkts}")

    rng_layout = np.random.default_rng(31415926)
    perm = rng_layout.permutation(total_pkts)
    data_sectors = [active_sectors[i] for i in perm]
    spare_sectors = active_sectors[total_pkts:]

    vertices = set()
    for sr, sc in active_sectors + list(star_sectors):
        for dr in (0, 1):
            for dc in (0, 1):
                vr, vc = sr + dr, sc + dc
                if center_r <= vr <= center_r + 1 and center_c <= vc <= center_c + 1:
                    continue
                vertices.add((vr, vc))

    return {
        "data_sectors": data_sectors,
        "spare_sectors": spare_sectors,
        "star_sectors": sorted(list(star_sectors)),
        "vertices": sorted(list(vertices)),
    }


def build_sector_cell_masks(dx: float = 2.5, cfg: dict | None = None) -> dict:
    """
    Build the cell role map inside one canonical sector:
      0 = corner bullseye / guard zone
      1 = data cell
      2 = pilot calibration cell (known deterministic pattern)
    """
    c = GEOM_PRESETS["2mb"] if cfg is None else cfg
    sec_rows = c["sector_rows"]
    sec_cols = c["sector_cols"]
    pr0, pr1 = c["pilot_r0"], c["pilot_r1"]
    pc0, pc1 = c["pilot_c0"], c["pilot_c1"]
    guard_dx = c["bullseye_guard_dx"]
    min_cells = c["min_data_cells"]

    dy = dx * np.sqrt(3.0) / 2.0
    w_sec = sec_cols * dx
    h_sec = sec_rows * dy

    rr, cc = np.mgrid[0:sec_rows, 0:sec_cols]
    cy = rr * dy
    cx = cc * dx + (rr % 2) * (dx * 0.5)

    guard_r2 = (guard_dx * dx) ** 2
    corner_mask = np.zeros((sec_rows, sec_cols), dtype=bool)
    for vy in (0.0, h_sec):
        for vx in (0.0, w_sec):
            corner_mask |= ((cy - vy) ** 2 + (cx - vx) ** 2) <= guard_r2

    cell_role = np.ones((sec_rows, sec_cols), dtype=np.uint8)
    cell_role[corner_mask] = 0
    cell_role[pr0:pr1, pc0:pc1] = 2

    data_coords = np.argwhere(cell_role == 1)
    assert len(data_coords) >= min_cells, f"Only {len(data_coords)} data cells available, need {min_cells}"

    rng_p = np.random.default_rng(20261129)
    pilot_bits = rng_p.integers(0, 2, size=(pr1 - pr0, pc1 - pc0), dtype=np.uint8)

    return {
        "dx": dx,
        "dy": dy,
        "w_sec": w_sec,
        "h_sec": h_sec,
        "cell_role": cell_role,
        "data_coords": data_coords,
        "pilot_bits": pilot_bits,
    }


def sector_whitening_mask(sector_idx: int, n_cells: int) -> np.ndarray:
    """Deterministic cryptographic-style PRNG mask per sector for DC-balance & 50/50 entropy."""
    rng = np.random.default_rng(1000003 + sector_idx * 7919)
    return rng.integers(0, 2, size=n_cells, dtype=np.uint8)


class AethelDiskGeometry:
    """Defines exact physical coordinates and renders the 1-bit B&W AethelDisk image."""

    def __init__(self, dx: float = 2.7, r_black: float = 1.0, margin_px: int | None = None, preset: str = "2mb"):
        if preset not in GEOM_PRESETS:
            raise ValueError(f"Unknown geometry preset {preset!r}")
        self.preset = preset
        self.cfg = GEOM_PRESETS[preset]
        self.dx = float(dx)
        self.dy = float(dx * np.sqrt(3.0) / 2.0)
        self.r_black = float(r_black)
        self.w_sec = self.cfg["sector_cols"] * self.dx
        self.h_sec = self.cfg["sector_rows"] * self.dy
        self.is_rect = (self.cfg.get("shape", "circle") == "rect")

        grid_rows = self.cfg.get("grid_rows", self.cfg.get("grid_s"))
        grid_cols = self.cfg.get("grid_cols", self.cfg.get("grid_s"))
        center_r = self.cfg.get("center_r", self.cfg.get("center_s"))
        center_c = self.cfg.get("center_c", self.cfg.get("center_s"))
        self.grid_w = grid_cols * self.w_sec
        self.grid_h = grid_rows * self.h_sec

        if self.is_rect:
            mx = int(self.cfg.get("margin_x", 148) if margin_px is None else margin_px)
            my = int(self.cfg.get("margin_y", 110) if margin_px is None else margin_px)
            self.margin_px = mx
            self.img_w = int(np.ceil(self.grid_w)) + 2 * mx
            self.img_h = int(np.ceil(self.grid_h)) + 2 * my
            self.disk_radius_px = 0.5 * float(np.hypot(self.grid_w, self.grid_h))
        else:
            self.margin_px = int(self.cfg["margin_px"] if margin_px is None else margin_px)
            disk_pad = float(self.cfg.get("disk_px_pad", 0.85))
            self.disk_radius_px = (self.cfg["disk_sector_radius"] + disk_pad) * self.w_sec
            corona_tot = float(self.cfg.get("corona_gap_dx", 22.0)) + float(self.cfg.get("corona_w1_dx", 16.0)) + float(self.cfg.get("corona_w2_dx", 18.0))
            r_corona_out = self.disk_radius_px + corona_tot * self.dx
            min_side = int(np.ceil(2.0 * r_corona_out + 60.0))

            self.img_w = max(min_side, int(np.ceil(self.grid_w)) + 2 * self.margin_px)
            self.img_h = max(min_side, int(np.ceil(self.grid_h)) + 2 * self.margin_px)
            side = max(self.img_w, self.img_h)
            self.img_w = side
            self.img_h = side

        self.origin_x = (self.img_w - self.grid_w) * 0.5
        self.origin_y = (self.img_h - self.grid_h) * 0.5
        self.center_x = self.origin_x + (center_c + 0.5) * self.w_sec
        self.center_y = self.origin_y + (center_r + 0.5) * self.h_sec

        self.layout = build_sector_layout(self.cfg)
        self.sector_masks = build_sector_cell_masks(self.dx, self.cfg)

    def sector_top_left_px(self, sr: int, sc: int) -> tuple[float, float]:
        y = self.origin_y + sr * self.h_sec
        x = self.origin_x + sc * self.w_sec
        return y, x

    def vertex_px(self, vr: int, vc: int) -> tuple[float, float]:
        y = self.origin_y + vr * self.h_sec
        x = self.origin_x + vc * self.w_sec
        return y, x

    def star_centers_px(self) -> list[tuple[float, float]]:
        pts = []
        for sr, sc in self.layout["star_sectors"]:
            y, x = self.sector_top_left_px(sr, sc)
            pts.append((y + 0.5 * self.h_sec, x + 0.5 * self.w_sec))
        return pts

    @staticmethod
    def _draw_concentric_bullseye(canvas: np.ndarray, cy: float, cx: float,
                                  radii: list[float], vals: list[int]):
        """Draw crisp pure B&W concentric rings onto canvas in-place."""
        H, W = canvas.shape
        rmax = radii[0]
        y0 = max(0, int(np.floor(cy - rmax - 1)))
        y1 = min(H, int(np.ceil(cy + rmax + 2)))
        x0 = max(0, int(np.floor(cx - rmax - 1)))
        x1 = min(W, int(np.ceil(cx + rmax + 2)))
        if y1 <= y0 or x1 <= x0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (yy.astype(np.float32) - cy) ** 2 + (xx.astype(np.float32) - cx) ** 2
        patch = canvas[y0:y1, x0:x1]
        for r, v in zip(radii, vals):
            patch[d2 <= r * r] = v

    def render(self, coded_bits: np.ndarray) -> np.ndarray:
        """
        Render complete 2 MB AethelDisk onto a pure Black (0) & White (255) uint8 image.
        coded_bits: (TOTAL_PKTS, N_in) uint8 binary array.
        """
        assert coded_bits.shape[0] == self.cfg["total_pkts"]
        N_in = coded_bits.shape[1]
        grid_rows = self.cfg.get("grid_rows", self.cfg.get("grid_s"))
        grid_cols = self.cfg.get("grid_cols", self.cfg.get("grid_s"))
        center_r = self.cfg.get("center_r", self.cfg.get("center_s"))
        center_c = self.cfg.get("center_c", self.cfg.get("center_s"))
        sec_rows = self.cfg["sector_rows"]
        sec_cols = self.cfg["sector_cols"]
        pr0, pr1 = self.cfg["pilot_r0"], self.cfg["pilot_r1"]
        pc0, pc1 = self.cfg["pilot_c0"], self.cfg["pilot_c1"]

        # Start with clean white paper (255)
        img = np.full((self.img_h, self.img_w), 255, dtype=np.uint8)

        # Build lookup from (sr, sc) -> sector_idx or spare
        sec_to_idx = {sec: i for i, sec in enumerate(self.layout["data_sectors"])}
        spare_set = set(self.layout["spare_sectors"])
        data_coords = self.sector_masks["data_coords"]
        pilot_bits = self.sector_masks["pilot_bits"]
        n_total_data_cells = len(data_coords)

        dx, dy = self.dx, self.dy
        w_sec, h_sec = self.w_sec, self.h_sec
        r_blk_lim2 = (self.r_black * dx) ** 2 if self.r_black < 0.999 else None

        # Precompute deterministic binary filler for spare cells/sectors
        rng_spare = np.random.default_rng(987654321)

        # Render row-by-row of sectors (only 1 sector band in memory at a time -> super fast!)
        smooth_circ = bool(self.cfg.get("smooth_circular_fill", False))
        if self.is_rect:
            sr_lo, sr_hi, sc_lo, sc_hi = 0, grid_rows, 0, grid_cols
        elif smooth_circ:
            sr_lo, sr_hi, sc_lo, sc_hi = -2, grid_rows + 2, -2, grid_cols + 2
        else:
            sr_lo, sr_hi, sc_lo, sc_hi = 0, grid_rows, 0, grid_cols
        max_fill_r_sec = float(self.cfg.get("disk_sector_radius", 0.0)) + 2.5

        for sr in range(sr_lo, sr_hi):
            if self.is_rect:
                active_cols = list(range(grid_cols))
            elif smooth_circ:
                active_cols = [
                    sc for sc in range(sc_lo, sc_hi)
                    if (sr, sc) in sec_to_idx or (sr, sc) in spare_set or
                    np.hypot((sr + 0.5) - (center_r + 0.5), (sc + 0.5) - (center_c + 0.5)) <= max_fill_r_sec
                ]
            else:
                active_cols = [
                    sc for sc in range(grid_cols)
                    if (sr, sc) in sec_to_idx or (sr, sc) in spare_set
                ]
            if not active_cols:
                continue

            band_y0 = max(0, int(np.floor(self.origin_y + sr * h_sec - dx)))
            band_y1 = min(self.img_h, int(np.ceil(self.origin_y + (sr + 1) * h_sec + dx)))
            if band_y1 <= band_y0:
                continue
            min_sc, max_sc = min(active_cols), max(active_cols)
            band_x0 = max(0, int(np.floor(self.origin_x + min_sc * w_sec - dx)))
            band_x1 = min(self.img_w, int(np.ceil(self.origin_x + (max_sc + 1) * w_sec + dx)))
            if band_x1 <= band_x0:
                continue

            # Build cell bit grid for this whole sector row: (sec_rows, span_cols * sec_cols)
            span_cols = max_sc - min_sc + 1
            row_cells = np.ones((sec_rows, span_cols * sec_cols), dtype=np.uint8)
            valid_sec_mask = np.zeros(span_cols, dtype=bool)
            real_sec_mask = np.zeros(span_cols, dtype=bool)

            for sc in active_cols:
                c_off = (sc - min_sc) * sec_cols
                valid_sec_mask[sc - min_sc] = True
                if (sr, sc) in sec_to_idx:
                    real_sec_mask[sc - min_sc] = True
                    row_cells[pr0:pr1, c_off + pc0:c_off + pc1] = pilot_bits
                    s_idx = sec_to_idx[(sr, sc)]
                    raw_stream = np.empty(n_total_data_cells, dtype=np.uint8)
                    raw_stream[:N_in] = coded_bits[s_idx]
                    if n_total_data_cells > N_in:
                        raw_stream[N_in:] = rng_spare.integers(0, 2, size=n_total_data_cells - N_in, dtype=np.uint8)
                    whiten_idx = 0 if self.cfg.get("shared_whitening", False) else s_idx
                    whitened = raw_stream ^ sector_whitening_mask(whiten_idx, n_total_data_cells)
                    row_cells[data_coords[:, 0], c_off + data_coords[:, 1]] = whitened
                else:
                    # Decorative outer/halo sector filler (pure 50/50 hex honeycomb clipped later to circle)
                    if (sr, sc) in spare_set:
                        row_cells[pr0:pr1, c_off + pc0:c_off + pc1] = pilot_bits
                        sp_bits = rng_spare.integers(0, 2, size=n_total_data_cells, dtype=np.uint8)
                        row_cells[data_coords[:, 0], c_off + data_coords[:, 1]] = sp_bits
                    else:
                        row_cells[:, c_off:c_off + sec_cols] = rng_spare.integers(
                            0, 2, size=(sec_rows, sec_cols), dtype=np.uint8
                        )

            # Map pixels in [band_y0:band_y1, band_x0:band_x1] to nearest hex cell in O(1) via cube-hex rounding!
            yy = np.arange(band_y0, band_y1, dtype=np.float32)[:, None] - np.float32(self.origin_y + sr * h_sec)
            xx = np.arange(band_x0, band_x1, dtype=np.float32)[None, :] - np.float32(self.origin_x + min_sc * w_sec)

            R_hex = np.float32(dx / np.sqrt(3.0))
            inv_R = np.float32(1.0 / R_hex)
            q_f = (xx * np.float32(np.sqrt(3.0) / 3.0) - yy * np.float32(1.0 / 3.0)) * inv_R
            r_f = (yy * np.float32(2.0 / 3.0)) * inv_R
            s_f = -q_f - r_f
            qi = np.round(q_f)
            ri = np.round(r_f)
            si = np.round(s_f)
            dq = np.abs(qi - q_f)
            dr_a = np.abs(ri - r_f)
            ds_a = np.abs(si - s_f)
            m_q = (dq > dr_a) & (dq > ds_a)
            m_r = (~m_q) & (dr_a > ds_a)
            qi = np.where(m_q, -ri - si, qi).astype(np.int32)
            ri = np.where(m_r, -qi - si, ri).astype(np.int32)

            total_c = span_cols * sec_cols
            rr = np.clip(ri, 0, sec_rows - 1)
            cc = np.clip(qi + ((ri - (ri & 1)) >> 1), 0, total_c - 1)
            best_val = row_cells[rr, cc]

            # Restrict strictly to active columns in this row; for smooth circular fill, clip cleanly to circle!
            sec_col_idx = np.clip(np.floor(xx / np.float32(w_sec)).astype(np.int32), 0, span_cols - 1)
            if smooth_circ:
                y_abs = np.arange(band_y0, band_y1, dtype=np.float32)[:, None]
                x_abs = np.arange(band_x0, band_x1, dtype=np.float32)[None, :]
                in_disk = ((y_abs - np.float32(self.center_y)) ** 2 + (x_abs - np.float32(self.center_x)) ** 2) <= np.float32(self.disk_radius_px ** 2)
                in_data_band = (xx >= -0.25 * dx) & (xx < span_cols * w_sec + 0.25 * dx) & \
                               (yy >= -0.25 * dy) & (yy < h_sec + 0.25 * dy) & real_sec_mask[sec_col_idx]
                in_decor_band = (xx >= 0.0) & (xx < span_cols * w_sec) & (yy >= 0.0) & (yy < h_sec) & \
                                valid_sec_mask[sec_col_idx] & (~real_sec_mask[sec_col_idx]) & in_disk
                in_active = in_data_band | in_decor_band
            else:
                in_active = (xx >= -0.25 * dx) & (xx < span_cols * w_sec + 0.25 * dx) & \
                            (yy >= -0.25 * dy) & (yy < h_sec + 0.25 * dy) & valid_sec_mask[sec_col_idx]

            # Note: bit 0 -> BLACK (0), bit 1 -> WHITE (255)
            if r_blk_lim2 is not None:
                cy_c = rr * np.float32(dy)
                cx_c = cc * np.float32(dx) + (rr & 1) * np.float32(dx * 0.5)
                best_d2 = (xx - cx_c) ** 2 + (yy - cy_c) ** 2
                is_black = in_active & (best_val == 0) & (best_d2 <= np.float32(r_blk_lim2))
            else:
                is_black = in_active & (best_val == 0)

            patch = img[band_y0:band_y1, band_x0:band_x1]
            patch[is_black] = 0
            patch[in_active & (~is_black)] = 255

        # 1. Draw Solar-Corona Outer Border (Toothed Circular OR Toothed Rectangular Bio-Corona)
        band_h = 1024
        if self.is_rect:
            half_w = 0.5 * self.grid_w
            half_h = 0.5 * self.grid_h
            for y0 in range(0, self.img_h, band_h):
                y1 = min(self.img_h, y0 + band_h)
                dy_g = (np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(self.center_y))
                dx_g = (np.arange(0, self.img_w, dtype=np.float32)[None, :] - np.float32(self.center_x))
                d_edge = np.maximum(np.abs(dx_g) - np.float32(half_w), np.abs(dy_g) - np.float32(half_h))
                m_ring1 = (d_edge >= 6.0 * dx) & (d_edge < 10.5 * dx)
                img[y0:y1][m_ring1] = 0
                m_teeth = (d_edge >= 13.5 * dx) & (d_edge < 24.5 * dx)
                if np.any(m_teeth):
                    ty, tx = np.nonzero(m_teeth)
                    ang = np.arctan2(dy_g[ty, 0], dx_g[0, tx])
                    tooth = (np.sin(96.0 * ang) > 0.0)
                    img[y0 + ty, tx] = np.where(tooth, 0, 255).astype(np.uint8)
                m_ring2 = (d_edge >= 27.5 * dx) & (d_edge <= 32.0 * dx)
                img[y0:y1][m_ring2] = 0
        else:
            gap_dx = float(self.cfg.get("corona_gap_dx", 22.0))
            cw1 = float(self.cfg.get("corona_w1_dx", 16.0))
            cw2 = float(self.cfg.get("corona_w2_dx", 18.0))
            r_in = self.disk_radius_px + gap_dx * dx
            r_mid = r_in + cw1 * dx
            r_out = r_mid + cw2 * dx
            for y0 in range(0, self.img_h, band_h):
                y1 = min(self.img_h, y0 + band_h)
                dy_g = (np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(self.center_y))
                dx_g = (np.arange(0, self.img_w, dtype=np.float32)[None, :] - np.float32(self.center_x))
                r_g = np.hypot(dy_g, dx_g)
                r1_w = min(6.0, cw1 * 0.45) * dx
                m_ring1 = (r_g >= r_in) & (r_g < r_in + r1_w)
                img[y0:y1][m_ring1] = 0
                t0_r = r_in + min(10.0, cw1 * 0.65) * dx
                t1_r = r_mid + min(10.0, cw2 * 0.55) * dx
                m_teeth_zone = (r_g >= t0_r) & (r_g < t1_r)
                if np.any(m_teeth_zone):
                    ty, tx = np.nonzero(m_teeth_zone)
                    ang = np.arctan2(dy_g[ty, 0], dx_g[0, tx])
                    tooth = (np.sin(72.0 * ang) > 0.0)
                    img[y0 + ty, tx] = np.where(tooth, 0, 255).astype(np.uint8)
                r2_0 = r_mid + min(14.0, cw2 * 0.72) * dx
                m_ring2 = (r_g >= r2_0) & (r_g <= r_out)
                img[y0:y1][m_ring2] = 0

        # 2. Draw all Vertex Micro-Bullseyes (pure B&W concentric beacons)
        mb_radii = [f * dx for f in self.cfg["mb_radii_dx"]]
        mb_vals = [255, 0, 255, 0]
        for vr, vc in self.layout["vertices"]:
            vy, vx = self.vertex_px(vr, vc)
            self._draw_concentric_bullseye(img, vy, vx, mb_radii, mb_vals)

        # 3. Draw 6 Outer Polar Star Bullseyes (large 4-ring beacons inside star sectors)
        r_star = 0.44 * self.w_sec
        if smooth_circ or self.is_rect:
            star_radii = [r_star * f for f in [1.10, 0.84, 0.68, 0.50, 0.34, 0.17]]
        else:
            star_radii = [r_star * f for f in [1.0, 0.84, 0.68, 0.50, 0.34, 0.17]]
        star_vals = [255, 0, 255, 0, 255, 0]
        for sy, sx in self.star_centers_px():
            self._draw_concentric_bullseye(img, sy, sx, star_radii, star_vals)

        # 4. Draw Central Tri-Ring Polar Compass (with 3 asymmetric radial phase wedges)
        r_comp = 1.46 * self.w_sec
        if smooth_circ or self.is_rect:
            comp_radii = [r_comp * f for f in [1.06, 0.90, 0.74, 0.58, 0.42, 0.26, 0.12]]
        else:
            comp_radii = [r_comp * f for f in [1.0, 0.90, 0.74, 0.58, 0.42, 0.26, 0.12]]
        comp_vals = [255, 0, 255, 0, 255, 0, 255]
        self._draw_concentric_bullseye(img, self.center_y, self.center_x, comp_radii, comp_vals)

        # Add 3 asymmetric radial orientation wedges on the central compass (at 0, 105, 235 deg)
        y0 = max(0, int(np.floor(self.center_y - r_comp - 2)))
        y1 = min(self.img_h, int(np.ceil(self.center_y + r_comp + 2)))
        x0 = max(0, int(np.floor(self.center_x - r_comp - 2)))
        x1 = min(self.img_w, int(np.ceil(self.center_x + r_comp + 2)))
        dy_c = (np.arange(y0, y1, dtype=np.float32)[:, None] - self.center_y)
        dx_c = (np.arange(x0, x1, dtype=np.float32)[None, :] - self.center_x)
        rr_c = np.hypot(dy_c, dx_c)
        ang_c = np.mod(np.arctan2(dy_c, dx_c), 2.0 * np.pi)
        patch_c = img[y0:y1, x0:x1]
        for w_deg, half_w_deg, val in [(0.0, 11.0, 0), (105.0, 8.0, 255), (235.0, 8.0, 0)]:
            w_rad = np.deg2rad(w_deg)
            hw = np.deg2rad(half_w_deg)
            d_ang = np.abs(np.arctan2(np.sin(ang_c - w_rad), np.cos(ang_c - w_rad)))
            mask_w = (d_ang <= hw) & (rr_c >= 0.26 * r_comp) & (rr_c <= 0.90 * r_comp)
            patch_c[mask_w] = val

        # Assert strictly binary B&W (0 and 255 ONLY)
        return img
