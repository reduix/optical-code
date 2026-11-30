"""
12 MP Phone Camera & Dirty Print Simulator for MorphoGlyph:
Takes the 6000 x 7728 pure B&W (0/255) Butterfly Emblem and produces a realistic
3000 x 3864 (11.6 MP — standard 12 MP smartphone frame!) damaged photo with:
1. Heavy printer ink bleed (0.35) + Phone camera optical blur (sigma = 1.25 cam px)
2. 14 deg rotation + perspective tilt + radial barrel lens distortion (k1 = 0.085)
3. Harsh indoor yellow/gradient illumination + sharp diagonal shadow + glare + sensor noise
4. Mud/dirt splatters, thumbprint smudges, and a torn upper-right wing tip (~15% destruction!)
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


class PhoneCameraSimulator:
    def __init__(
        self,
        ink_bleed: float = 0.35,
        blur_sigma_cam: float = 1.25,
        angle_deg: float = 14.0,
        persp_x: float = 0.058,
        persp_y: float = -0.042,
        lens_k1: float = 0.085,
        scale: float = 0.94,
        noise_std: float = 0.025,
        shadow_strength: float = 0.45,
        seed: int = 2026,
    ):
        self.ink_bleed = ink_bleed
        self.blur_sigma_cam = blur_sigma_cam
        self.angle_deg = angle_deg
        self.persp_x = persp_x
        self.persp_y = persp_y
        self.lens_k1 = lens_k1
        self.scale = scale
        self.noise_std = noise_std
        self.shadow_strength = shadow_strength
        self.seed = seed

    def simulate(self, master_prt_bw: np.ndarray, p_scale: int = 2) -> tuple[np.ndarray, dict]:
        """
        master_prt_bw: (6000, 7728) uint8 {0, 255}
        returns: (cam_damaged uint8 (3000, 3864), report)
        """
        Hp, Wp = master_prt_bw.shape
        Hc, Wc = Hp // p_scale, Wp // p_scale
        rng = np.random.default_rng(self.seed)

        # 1. Printer ink bleed + optical Gaussian blur in printer space
        x = master_prt_bw.astype(np.float32) / 255.0
        if self.ink_bleed > 0:
            min_nb = np.minimum.reduce([
                x,
                np.roll(x, 1, 0), np.roll(x, -1, 0),
                np.roll(x, 1, 1), np.roll(x, -1, 1),
            ])
            x = (1.0 - self.ink_bleed) * x + self.ink_bleed * min_nb
        x = gaussian_filter(x, sigma=self.blur_sigma_cam * p_scale, mode="reflect")

        # 2. Phone camera sampling (3000 x 3864) with rotation, scale, perspective & barrel lens warp
        cy_c, cx_c = Hc * 0.5, Wc * 0.5
        R = max(Hc, Wc) * 0.5
        th = np.deg2rad(self.angle_deg)
        cos_t, sin_t = np.cos(th) * self.scale, np.sin(th) * self.scale
        M = np.array([
            [cos_t, -sin_t, 0.015],
            [sin_t,  cos_t, -0.012],
            [self.persp_x, self.persp_y, 1.0],
        ], dtype=np.float64)
        M_inv = np.linalg.inv(M).astype(np.float32)

        yy_c, xx_c = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
        u_c = (xx_c - cx_c) / R
        v_c = (yy_c - cy_c) / R
        r2_c = u_c * u_c + v_c * v_c
        k1 = np.float32(self.lens_k1)
        s = np.float32(1.0) / (np.float32(1.0) + k1 * r2_c)
        for _ in range(3):
            s = np.float32(1.0) / (np.float32(1.0) + k1 * r2_c * (s * s))
        u_p, v_p = u_c * s, v_c * s
        denom = M_inv[2, 0] * u_p + M_inv[2, 1] * v_p + M_inv[2, 2]
        u_m = (M_inv[0, 0] * u_p + M_inv[0, 1] * v_p + M_inv[0, 2]) / denom
        v_m = (M_inv[1, 0] * u_p + M_inv[1, 1] * v_p + M_inv[1, 2]) / denom

        ym_prt = (v_m * R + cy_c) * p_scale
        xm_prt = (u_m * R + cx_c) * p_scale
        warped = map_coordinates(x, [ym_prt, xm_prt], order=1, mode="constant", cval=0.95)

        # 3. Uneven room lighting + harsh diagonal shadow + sensor noise
        yn = yy_c / Hc
        xn = xx_c / Wc
        illum = 0.66 + 0.25 * np.sin(3.1 * xn + 2.0 * yn + 0.5)
        shadow = np.where((0.66 * xn + 0.75 * yn) > 0.72, self.shadow_strength, 1.0).astype(np.float32)
        lit = 0.06 + 0.04 * xn + illum * shadow * warped
        lit += rng.standard_normal(size=lit.shape, dtype=np.float32) * np.float32(self.noise_std)

        # 4. Real-world dirt, mud splatters, thumb smudges & torn upper-right wing tip!
        mud_blobs = [
            (-0.22, -0.34, 0.09, 0.13, 0.35),   # Left wing mud smear
            (0.24, -0.20, 0.08, 0.11, -0.50),   # Bottom-left thumbprint smudge
            (0.16, 0.30, 0.085, 0.095, 0.70),   # Right hindwing coffee/mud stain
        ]
        occ_mask = np.zeros(lit.shape, dtype=bool)
        for by, bx, bry, brx, bang in mud_blobs:
            du, dv = u_c - bx, v_c - by
            ca, sa = np.cos(bang), np.sin(bang)
            ru = du * ca + dv * sa
            rv = -du * sa + dv * ca
            occ_mask |= ((ru / brx) ** 2 + (rv / bry) ** 2) <= 1.0

        # Torn upper-right wing tip
        tear_edge = 0.02 * np.sin(30.0 * u_c) + 0.01 * np.cos(65.0 * v_c)
        torn_m = (0.70 * u_c - 0.71 * v_c + tear_edge) > 0.58
        occ_mask |= torn_m

        # Scratch line across left wing
        scratch = (np.abs(0.55 * (u_c + 0.35) + 0.83 * (v_c - 0.05)) < 0.012) & (u_c > -0.68) & (u_c < -0.15)
        occ_mask |= scratch

        # Measure true occlusion inside butterfly region (rough region r < 0.85, warped < 0.90)
        in_bf = (r2_c < 0.82 ** 2)
        occ_pct = 100.0 * float(np.sum(in_bf & occ_mask)) / max(1, int(np.sum(in_bf)))

        if np.any(occ_mask):
            n_t = int(np.sum(torn_m))
            if n_t > 0:
                lit[torn_m] = 0.15 + rng.standard_normal(size=n_t, dtype=np.float32) * 0.03
            dirt = occ_mask & (~torn_m)
            n_d = int(np.sum(dirt))
            if n_d > 0:
                lit[dirt] = 0.25 + 0.09 * np.sin(40.0 * u_c[dirt] + 25.0 * v_c[dirt]) + rng.standard_normal(size=n_d, dtype=np.float32) * 0.04

        cam_uint8 = np.clip(np.round(lit * 255.0), 0, 255).astype(np.uint8)
        return cam_uint8, {
            "cam_shape": [Hc, Wc],
            "megapixels": round(Hc * Wc / 1e6, 2),
            "ink_bleed": self.ink_bleed,
            "blur_sigma_cam": self.blur_sigma_cam,
            "angle_deg": self.angle_deg,
            "perspective": [self.persp_x, self.persp_y],
            "lens_k1": self.lens_k1,
            "shadow_strength": self.shadow_strength,
            "approx_wing_occlusion_pct": round(occ_pct, 2),
        }
