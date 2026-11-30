"""
MorphoGlyph Twin-Wing Butterfly Bio-Emblem Geometry & Pure B&W Renderer:
- Macro-silhouette: Smooth organic Twin-Wing Butterfly with Thorax Polar Compass, Head, Antennae & Segmented Abdomen
- 6 Asymmetric Wing Eyespots + Distributed Micro-Eyespot Vertex Mesh (~390 vertices)
- 344 Active Wing Sectors filled with 64-ary Neural-Invented B&W Glyphs (6 bits/glyph)
- Seamless neutral-glyph wing padding up to smooth curved wing contour -> crisp butterfly silhouette, zero edge artifacts!
- Strictly 1-bit Black (0) & White (255) ink ONLY.
"""

import numpy as np
from morpho_fec import TOTAL_PKTS


G_SEC = 24
CAM_SZ = 6
P_SCALE = 2
P_SZ = CAM_SZ * P_SCALE  # 12 printer px per glyph
SEC_CAM_PX = G_SEC * CAM_SZ  # 144 cam px
SEC_PRT_PX = G_SEC * P_SZ    # 288 printer px

S_H = 20
S_W = 26
MARGIN_CAM = 60  # Total cam canvas = 3000 x 3864 (fits inside 12 MP 4000x3000 sensor!)

STAR_SECTORS = [
    (4, 5), (4, 20),
    (8, 3), (8, 22),
    (15, 7), (15, 18),
]
MICRO_EYESPOT_GUARD_GLYPHS = 2.50


def _butterfly_r_max(ang: np.ndarray) -> np.ndarray:
    return np.where(
        ang >= -0.18,
        1.28 * np.exp(-0.42 * (ang - 0.30) ** 2) + 0.14 * np.cos(2.0 * ang),
        1.04 * np.exp(-0.62 * (ang + 0.65) ** 2) + 0.14,
    )


def build_butterfly_layout() -> dict:
    sr_g, sc_g = np.mgrid[0:S_H, 0:S_W]
    yn = (sr_g + 0.5 - S_H / 2.0) / (S_H / 2.0)
    xn = (sc_g + 0.5 - S_W / 2.0) / (S_H / 2.0)
    ax = np.abs(xn)
    ang = np.arctan2(-yn, ax)
    r = np.hypot(yn, ax)
    r_max = _butterfly_r_max(ang)
    in_wings = (ax >= 0.075) & (r <= r_max) & (np.abs(yn) <= 0.96) & (ax <= 1.26)

    star_set = set(STAR_SECTORS)
    active_all = []
    for sr in range(S_H):
        for sc in range(S_W):
            if in_wings[sr, sc] and (sr, sc) not in star_set:
                active_all.append((sr, sc))

    assert len(active_all) >= TOTAL_PKTS, f"Only {len(active_all)} wing sectors, need {TOTAL_PKTS}"
    rng_perm = np.random.default_rng(20261129)
    perm = rng_perm.permutation(TOTAL_PKTS)
    data_sectors = [active_all[i] for i in perm]
    spare_sectors = active_all[TOTAL_PKTS:]

    vertices = set()
    for sr, sc in active_all + STAR_SECTORS:
        for dr in (0, 1):
            for dc in (0, 1):
                vertices.add((sr + dr, sc + dc))

    return {
        "data_sectors": data_sectors,
        "spare_sectors": spare_sectors,
        "star_sectors": STAR_SECTORS,
        "vertices": sorted(list(vertices)),
    }


def build_sector_glyph_mask() -> dict:
    """
    Build (24, 24) glyph role mask inside one sector:
      0 = corner micro-eyespot guard zone
      1 = data glyph slot (>= 555 slots!)
    """
    rr, cc = np.mgrid[0:G_SEC, 0:G_SEC]
    cy = rr + 0.5
    cx = cc + 0.5
    g2 = MICRO_EYESPOT_GUARD_GLYPHS ** 2
    corner = np.zeros((G_SEC, G_SEC), dtype=bool)
    for vy in (0.0, float(G_SEC)):
        for vx in (0.0, float(G_SEC)):
            corner |= ((cy - vy) ** 2 + (cx - vx) ** 2) <= g2
    data_coords = np.argwhere(~corner)
    assert len(data_coords) >= 555, f"Only {len(data_coords)} glyph slots, need 555"
    return {
        "corner_mask": corner,
        "data_coords": data_coords,
    }


def sector_glyph_whitening(s_idx: int, n_glyphs: int) -> np.ndarray:
    """Deterministic per-sector 4-bit whitening key (0..15) ensuring maximum visual & statistical entropy."""
    rng = np.random.default_rng(700001 + s_idx * 4099)
    return rng.integers(0, 16, size=n_glyphs, dtype=np.uint8)


class ButterflyGeometry:
    def __init__(self):
        self.cam_h = S_H * SEC_CAM_PX + 2 * MARGIN_CAM   # 3000
        self.cam_w = S_W * SEC_CAM_PX + 2 * MARGIN_CAM   # 3864
        self.prt_h = self.cam_h * P_SCALE                # 6000
        self.prt_w = self.cam_w * P_SCALE                # 7728

        self.origin_cam_y = float(MARGIN_CAM)
        self.origin_cam_x = float(MARGIN_CAM)
        self.center_cam_y = float(self.cam_h * 0.5)
        self.center_cam_x = float(self.cam_w * 0.5)
        self.norm_scale_cam = float(S_H * SEC_CAM_PX * 0.5)  # 1440.0

        self.layout = build_butterfly_layout()
        self.sector_mask = build_sector_glyph_mask()

    def vertex_cam_px(self, vr: int, vc: int) -> tuple[float, float]:
        return self.origin_cam_y + vr * SEC_CAM_PX, self.origin_cam_x + vc * SEC_CAM_PX

    def star_centers_cam_px(self) -> list[tuple[float, float]]:
        return [
            (self.origin_cam_y + (sr + 0.5) * SEC_CAM_PX,
             self.origin_cam_x + (sc + 0.5) * SEC_CAM_PX)
            for sr, sc in self.layout["star_sectors"]
        ]

    @staticmethod
    def _draw_rings(canvas: np.ndarray, cy: float, cx: float, radii: list[float], vals: list[int]):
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

    def render(self, coded_bits: np.ndarray, bw_glyphs_16: np.ndarray) -> np.ndarray:
        """
        Render pure B&W (0 / 255) Butterfly Emblem at 2x printer resolution (6000 x 7728).
        coded_bits: (344, 2208) uint8 bits
        bw_glyphs_16: (16, 12, 12) uint8 {0, 1} neural-invented B&W symbols
        """
        assert coded_bits.shape == (TOTAL_PKTS, 2208)
        assert bw_glyphs_16.shape == (16, P_SZ, P_SZ)

        glyph_img_lut = np.where(bw_glyphs_16 == 0, 0, 255).astype(np.uint8)
        img = np.full((self.prt_h, self.prt_w), 255, dtype=np.uint8)

        # 1. Fill smooth extended butterfly wing interior with deterministic neural glyph texture
        #    so every active wing sector has seamless 50/50 glyph context around its borders!
        rng_bg = np.random.default_rng(555666)
        grid_h_g = S_H * G_SEC
        grid_w_g = S_W * G_SEC
        sym_canvas = rng_bg.integers(0, 16, size=(grid_h_g, grid_w_g), dtype=np.uint8)

        # Place actual whitened 4-bit symbols for all 344 coded packets (2208 bits = 552 glyphs exact!)
        data_coords = self.sector_mask["data_coords"]
        n_slots = len(data_coords)
        bits_4 = coded_bits.reshape(TOTAL_PKTS, 552, 4)
        weights = (1 << np.arange(4, dtype=np.uint8))[None, None, :]
        syms_raw = np.sum(bits_4 * weights, axis=2).astype(np.uint8)  # (344, 552)

        for s_idx, (sr, sc) in enumerate(self.layout["data_sectors"]):
            r0, c0 = sr * G_SEC, sc * G_SEC
            stream = np.empty(n_slots, dtype=np.uint8)
            stream[:552] = syms_raw[s_idx]
            if n_slots > 552:
                stream[552:] = rng_bg.integers(0, 16, size=n_slots - 552, dtype=np.uint8)
            whitened = stream ^ sector_glyph_whitening(s_idx, n_slots)
            sym_canvas[r0 + data_coords[:, 0], c0 + data_coords[:, 1]] = whitened

        # Assemble full glyph field in printer space (288*20 x 288*26 = 5760 x 7488)
        prt_y0 = MARGIN_CAM * P_SCALE
        prt_x0 = MARGIN_CAM * P_SCALE
        glyph_block = glyph_img_lut[sym_canvas]  # (480, 624, 12, 12)
        full_field = glyph_block.transpose(0, 2, 1, 3).reshape(grid_h_g * P_SZ, grid_w_g * P_SZ)

        # Mask smoothly to an expanded smooth butterfly contour (+0.55 sector padding outside active sectors!)
        yy_p = (np.arange(full_field.shape[0], dtype=np.float32)[:, None] - grid_h_g * P_SZ * 0.5) / (grid_h_g * P_SZ * 0.5)
        xx_p = (np.arange(full_field.shape[1], dtype=np.float32)[None, :] - grid_w_g * P_SZ * 0.5) / (grid_h_g * P_SZ * 0.5)
        ax_p = np.abs(xx_p)
        ang_p = np.arctan2(-yy_p, ax_p)
        r_p = np.hypot(yy_p, ax_p)
        # Slightly larger smooth envelope (+0.075 norm units) so all 344 active sectors lie strictly inside
        r_env = _butterfly_r_max(ang_p) + 0.085
        wing_interior = (ax_p >= 0.055) & (r_p <= r_env) & (np.abs(yy_p) <= 0.99) & (ax_p <= 1.32)
        # Also force active sector squares (plus 8-px margin) inside wing_interior so zero coded pixels are clipped
        for sr, sc in self.layout["data_sectors"] + self.layout["spare_sectors"] + STAR_SECTORS:
            sy0 = max(0, sr * SEC_PRT_PX - 12)
            sy1 = min(full_field.shape[0], (sr + 1) * SEC_PRT_PX + 12)
            sx0 = max(0, sc * SEC_PRT_PX - 12)
            sx1 = min(full_field.shape[1], (sc + 1) * SEC_PRT_PX + 12)
            wing_interior[sy0:sy1, sx0:sx1] = True

        # Smooth organic butterfly contour wrapping all active sectors with zero protruding jagged corners
        from scipy.ndimage import binary_dilation, gaussian_filter
        ds = 4
        wi_ds = wing_interior[::ds, ::ds].astype(np.float32)
        wi_smooth = gaussian_filter(wi_ds, sigma=4.5) > 0.35
        # Keep active sectors guaranteed inside smoothed mask
        for sr, sc in self.layout["data_sectors"] + self.layout["spare_sectors"] + STAR_SECTORS:
            sy0 = max(0, (sr * SEC_PRT_PX - 12) // ds)
            sy1 = min(wi_smooth.shape[0], ((sr + 1) * SEC_PRT_PX + 12) // ds + 1)
            sx0 = max(0, (sc * SEC_PRT_PX - 12) // ds)
            sx1 = min(wi_smooth.shape[1], ((sc + 1) * SEC_PRT_PX + 12) // ds + 1)
            wi_smooth[sy0:sy1, sx0:sx1] = True
        wi_smooth = gaussian_filter(wi_smooth.astype(np.float32), sigma=3.0) > 0.25
        rim_ds = binary_dilation(wi_smooth, iterations=4) & (~wi_smooth)
        wing_full = np.repeat(np.repeat(wi_smooth, ds, axis=0), ds, axis=1)[:full_field.shape[0], :full_field.shape[1]]
        rim_full = np.repeat(np.repeat(rim_ds, ds, axis=0), ds, axis=1)[:full_field.shape[0], :full_field.shape[1]]

        field_masked = np.where(wing_full, full_field, np.uint8(255))
        field_masked[rim_full] = 0
        img[prt_y0:prt_y0 + full_field.shape[0], prt_x0:prt_x0 + full_field.shape[1]] = field_masked

        # 2. Draw all Micro-Eyespots at sector vertices (radius 2.45 * 12 = 29.4 printer px)
        me_radii = [29.5, 24.0, 14.5, 6.8]
        me_vals = [255, 0, 255, 0]
        for vr, vc in self.layout["vertices"]:
            vy_c, vx_c = self.vertex_cam_px(vr, vc)
            self._draw_rings(img, vy_c * P_SCALE, vx_c * P_SCALE, me_radii, me_vals)

        # 3. Draw 6 Asymmetric Butterfly Wing Eyespots (large iconic multi-ring butterfly eyespots!)
        r_star = 0.45 * SEC_PRT_PX
        st_radii = [r_star * f for f in [1.0, 0.84, 0.68, 0.50, 0.34, 0.17]]
        st_vals = [255, 0, 255, 0, 255, 0]
        for sy_c, sx_c in self.star_centers_cam_px():
            self._draw_rings(img, sy_c * P_SCALE, sx_c * P_SCALE, st_radii, st_vals)

        # 4. Draw Butterfly Central Body: Head + Segmented Abdomen + Curved Antennae + Thorax Polar Compass
        cy_p = self.center_cam_y * P_SCALE
        cx_p = self.center_cam_x * P_SCALE
        # Only compute in central strip [cx_p - 650 : cx_p + 650] for speed!
        bx0 = max(0, int(cx_p - 650))
        bx1 = min(self.prt_w, int(cx_p + 650))
        by_sub = np.arange(self.prt_h, dtype=np.float32)[:, None] - cy_p
        bx_sub = np.arange(bx0, bx1, dtype=np.float32)[None, :] - cx_p
        # Abdomen ellipse below center
        abdomen = (((by_sub - 620.0) / 520.0) ** 2 + (bx_sub / 95.0) ** 2) <= 1.0
        # Segmented white stripes across abdomen
        seg_stripe = (np.sin(by_sub * 0.045) > 0.72) & (np.abs(bx_sub) < 70.0) & (by_sub > 280.0)
        head = (((by_sub + 520.0) / 140.0) ** 2 + (bx_sub / 105.0) ** 2) <= 1.0
        img[:, bx0:bx1][abdomen | head] = 0
        img[:, bx0:bx1][abdomen & seg_stripe] = 255

        # Curved Antennae (sweeping left & right above head)
        for sign in (-1.0, 1.0):
            t_vals = np.linspace(0.0, 1.0, 400)
            ay = cy_p - 580.0 - 780.0 * t_vals
            ax_curve = cx_p + sign * (45.0 + 420.0 * (t_vals ** 1.6))
            for py, px in zip(ay, ax_curve):
                self._draw_rings(img, py, px, [14.0], [0])
            # Antenna club tip
            self._draw_rings(img, ay[-1], ax_curve[-1], [36.0], [0])

        # Central Thorax Tri-Ring Polar Compass (radius 252 printer px = 126 cam px)
        r_comp = 126.0 * P_SCALE
        c_radii = [r_comp * f for f in [1.0, 0.90, 0.74, 0.58, 0.42, 0.26, 0.12]]
        c_vals = [255, 0, 255, 0, 255, 0, 255]
        self._draw_rings(img, cy_p, cx_p, c_radii, c_vals)

        # 3 asymmetric phase wedges on Thorax Polar Compass (0, 105, 235 deg)
        y0 = max(0, int(np.floor(cy_p - r_comp - 2)))
        y1 = min(self.prt_h, int(np.ceil(cy_p + r_comp + 2)))
        x0 = max(0, int(np.floor(cx_p - r_comp - 2)))
        x1 = min(self.prt_w, int(np.ceil(cx_p + r_comp + 2)))
        dy_c = np.arange(y0, y1, dtype=np.float32)[:, None] - cy_p
        dx_c = np.arange(x0, x1, dtype=np.float32)[None, :] - cx_p
        rr_c = np.hypot(dy_c, dx_c)
        ang_c = np.mod(np.arctan2(dy_c, dx_c), 2.0 * np.pi)
        patch_c = img[y0:y1, x0:x1]
        for w_deg, hw_deg, val in [(0.0, 11.0, 0), (105.0, 8.0, 255), (235.0, 8.0, 0)]:
            w_rad = np.deg2rad(w_deg)
            d_ang = np.abs(np.arctan2(np.sin(ang_c - w_rad), np.cos(ang_c - w_rad)))
            patch_c[(d_ang <= np.deg2rad(hw_deg)) & (rr_c >= 0.26 * r_comp) & (rr_c <= 0.90 * r_comp)] = val

        return img
