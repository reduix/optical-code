"""
Physical Channel Simulator ("বাস্তবতা সিমুলেটর") for AethelDisk:
Applies all 4 realistic physical corruptions simultaneously:
1. Printer Ink Bleed (asymmetric black ink spreading into white paper) + Gaussian Blur
2. Camera Perspective Tilt + Radial Barrel/Pincushion Lens Warp + Rotation
3. Non-uniform Lighting, Contrast Drift, Raised Black Floor, Sharp Diagonal Shadow & Sensor Noise
4. Random Occlusion (torn paper edge polygon + organic thumbprint/finger blobs)

Designed to operate memory-efficiently on full ~15,000 x 15,000 images in horizontal bands.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


class PhysicalChannelSimulator:
    def __init__(
        self,
        ink_bleed: float = 0.35,
        blur_sigma: float = 1.25,
        angle_deg: float = 11.5,
        persp_x: float = 0.055,
        persp_y: float = -0.040,
        lens_k1: float = 0.085,
        scale: float = 0.96,
        noise_std: float = 0.025,
        shadow_strength: float = 0.48,
        occlusion_fraction: float = 0.13,
        seed: int = 2026,
    ):
        self.ink_bleed = ink_bleed
        self.blur_sigma = blur_sigma
        self.angle_deg = angle_deg
        self.persp_x = persp_x
        self.persp_y = persp_y
        self.lens_k1 = lens_k1
        self.scale = scale
        self.noise_std = noise_std
        self.shadow_strength = shadow_strength
        self.occlusion_fraction = occlusion_fraction
        self.seed = seed

    def _build_warp_params(self, H: int, W: int):
        """
        Build forward/inverse geometric transform parameters centered at (H/2, W/2).
        Forward maps normalized master coords -> normalized camera coords (perspective + radial barrel + rotation + scale).
        Decoder does NOT receive this; it is used only by the simulator to warp the master image.
        """
        cy, cx = H * 0.5, W * 0.5
        R = max(H, W) * 0.5
        th = np.deg2rad(self.angle_deg)
        # 3x3 Homography on normalized coords u = (x - cx)/R, v = (y - cy)/R
        # Rotate + scale + projective tilt
        cos_t, sin_t = np.cos(th) * self.scale, np.sin(th) * self.scale
        M = np.array([
            [cos_t, -sin_t, 0.012],
            [sin_t,  cos_t, -0.010],
            [self.persp_x, self.persp_y, 1.0],
        ], dtype=np.float64)
        M_inv = np.linalg.inv(M)
        return cy, cx, R, M, M_inv

    def _cam_to_master_coords(self, y_cam: np.ndarray, x_cam: np.ndarray,
                              cy: float, cx: float, R: float, M_inv: np.ndarray):
        """Given camera pixel coords (y_cam, x_cam), compute corresponding master coords (y_m, x_m) in float32."""
        inv_R = np.float32(1.0 / R)
        u_c = (x_cam - np.float32(cx)) * inv_R
        v_c = (y_cam - np.float32(cy)) * inv_R
        k1 = np.float32(self.lens_k1)
        r2_c = u_c * u_c + v_c * v_c
        s = np.float32(1.0) / (np.float32(1.0) + k1 * r2_c)
        for _ in range(3):
            r2_p = r2_c * (s * s)
            s = np.float32(1.0) / (np.float32(1.0) + k1 * r2_p)
        u_p = u_c * s
        v_p = v_c * s

        mi = M_inv.astype(np.float32)
        denom = mi[2, 0] * u_p + mi[2, 1] * v_p + mi[2, 2]
        inv_d = np.float32(1.0) / denom
        u_m = (mi[0, 0] * u_p + mi[0, 1] * v_p + mi[0, 2]) * inv_d
        v_m = (mi[1, 0] * u_p + mi[1, 1] * v_p + mi[1, 2]) * inv_d
        return v_m * np.float32(R) + np.float32(cy), u_m * np.float32(R) + np.float32(cx)

    def simulate(self, master_bw: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Pass pure B&W (0/255) master image through the full Physical Reality Simulator.
        Returns (damaged_cam_uint8, metadata_report).
        """
        H, W = master_bw.shape
        rng = np.random.default_rng(self.seed)

        # Stage 1 & 2: Ink Bleed + Gaussian Blur in memory-safe overlapping horizontal strips
        blurred = np.empty((H, W), dtype=np.float32)
        strip_h = 1536
        overlap = 24
        for y0 in range(0, H, strip_h):
            y1 = min(H, y0 + strip_h)
            sy0 = max(0, y0 - overlap)
            sy1 = min(H, y1 + overlap)
            chunk = master_bw[sy0:sy1].astype(np.float32) / 255.0

            if self.ink_bleed > 0:
                min_nb = np.minimum.reduce([
                    chunk,
                    np.roll(chunk, 1, axis=0), np.roll(chunk, -1, axis=0),
                    np.roll(chunk, 1, axis=1), np.roll(chunk, -1, axis=1),
                ])
                chunk = (1.0 - self.ink_bleed) * chunk + self.ink_bleed * min_nb

            if self.blur_sigma > 0:
                chunk = gaussian_filter(chunk, sigma=self.blur_sigma, mode="reflect")

            top_trim = y0 - sy0
            bot_trim = top_trim + (y1 - y0)
            blurred[y0:y1] = chunk[top_trim:bot_trim]

        # Stage 3: Perspective Tilt + Radial Lens Warp + Rotation + Lighting/Shadow/Noise in strips
        cy, cx, R, _, M_inv = self._build_warp_params(H, W)
        cam_out = np.empty((H, W), dtype=np.uint8)

        # Occlusion geometry: 1 torn polygonal corner + 3 organic thumb/ink blobs targeting ~occlusion_fraction of disk
        disk_r = 0.44 * W
        blobs = [
            # (cy_rel, cx_rel, ry_rel, rx_rel, angle_rad)
            (-0.24, -0.25, 0.095, 0.135, 0.45),   # Thumbprint top-left
            (0.22,  0.26,  0.105, 0.120, -0.30),  # Thumbprint bottom-right
            (-0.08, 0.28,  0.075, 0.085, 0.80),   # Smudge/blob right
        ]
        # Torn paper edge (diagonal rip cutting off part of bottom-left edge!)
        # Line: (u_c * (-0.75) + v_c * 0.66) > 0.50

        out_strip_h = 1024
        occ_pixels_disk = 0
        total_pixels_disk = 0

        for y0 in range(0, H, out_strip_h):
            y1 = min(H, y0 + out_strip_h)
            yy_c, xx_c = np.mgrid[y0:y1, 0:W].astype(np.float32)

            ym, xm = self._cam_to_master_coords(yy_c, xx_c, cy, cx, R, M_inv)
            warped = map_coordinates(blurred, [ym, xm], order=1, mode="constant", cval=0.95)

            # Uneven room illumination + yellow/warm exposure wave + raised black glare
            yn = yy_c / H
            xn = xx_c / W
            illum = 0.68 + 0.24 * np.sin(3.2 * xn + 1.9 * yn + 0.4)
            # Razor-sharp diagonal shadow across the page
            shadow = np.where((0.68 * xn + 0.73 * yn) > 0.74, self.shadow_strength, 1.0).astype(np.float32)
            dark_floor = 0.06 + 0.04 * xn

            lit = dark_floor + illum * shadow * warped

            # Sensor noise (float32 fast path)
            if self.noise_std > 0:
                lit += rng.standard_normal(size=lit.shape, dtype=np.float32) * np.float32(self.noise_std)

            # Random Occlusion (Finger blobs + Torn corner)
            u_c = (xx_c - np.float32(cx)) / np.float32(R)
            v_c = (yy_c - np.float32(cy)) / np.float32(R)
            in_disk = ((xx_c - np.float32(cx)) ** 2 + (yy_c - np.float32(cy)) ** 2) <= np.float32(disk_r ** 2)

            occ_mask = np.zeros(lit.shape, dtype=bool)
            for by, bx, bry, brx, bang in blobs:
                du = u_c - np.float32(bx)
                dv = v_c - np.float32(by)
                ca, sa = np.float32(np.cos(bang)), np.float32(np.sin(bang))
                ru = du * ca + dv * sa
                rv = -du * sa + dv * ca
                blob_m = ((ru / np.float32(brx)) ** 2 + (rv / np.float32(bry)) ** 2) <= 1.0
                occ_mask |= blob_m

            tear_wave = np.float32(0.02) * np.sin(np.float32(35.0) * u_c) + np.float32(0.01) * np.cos(np.float32(75.0) * v_c)
            torn_m = (np.float32(-0.72) * u_c + np.float32(0.69) * v_c + tear_wave) > np.float32(0.56)
            occ_mask |= torn_m

            if np.any(occ_mask):
                n_occ = int(np.sum(occ_mask))
                n_torn = int(np.sum(torn_m))
                if n_torn > 0:
                    lit[torn_m] = np.float32(0.14) + rng.standard_normal(size=n_torn, dtype=np.float32) * np.float32(0.03)
                finger_m = occ_mask & (~torn_m)
                n_fing = int(np.sum(finger_m))
                if n_fing > 0:
                    lit[finger_m] = (
                        np.float32(0.28)
                        + np.float32(0.08) * np.sin(np.float32(45.0) * u_c[finger_m] + np.float32(20.0) * v_c[finger_m])
                        + rng.standard_normal(size=n_fing, dtype=np.float32) * np.float32(0.04)
                    )

            total_pixels_disk += int(np.sum(in_disk))
            occ_pixels_disk += int(np.sum(in_disk & occ_mask))

            cam_out[y0:y1] = np.clip(np.round(lit * 255.0), 0, 255).astype(np.uint8)

        del blurred
        occ_pct = 100.0 * occ_pixels_disk / max(1, total_pixels_disk)
        report = {
            "shape": (H, W),
            "ink_bleed": self.ink_bleed,
            "blur_sigma": self.blur_sigma,
            "angle_deg": self.angle_deg,
            "perspective": (self.persp_x, self.persp_y),
            "lens_k1": self.lens_k1,
            "shadow_strength": self.shadow_strength,
            "noise_std": self.noise_std,
            "actual_disk_occlusion_pct": round(occ_pct, 2),
        }
        return cam_out, report
