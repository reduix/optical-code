"""
Empirical Investigation of 4-Bit-per-Shape (16-ary Neural Topological Glyph) Rectangular Codes
across Real-Life 600 DPI Office Printing (12 MP) and Tiny Chat Screenshots (1024x576 & 1024x768):

User Hypothesis Tested:
  "Even if fewer shapes fit cleanly so each shape can be reliably detected, pack 4 bits per shape
   (16-ary neural glyph dictionary) and measure the real KB capacity limit for Printing and Screenshots!"

Experiments:
  Part A (Print + 12 MP Camera): Trains STE 16-ary (4 bits/shape) rectangular shape alphabets at
    cam_sz in {4, 5, 6, 7} px/shape (master 2x = 8..14 px) across:
      - Sharp 1200 DPI / Steady 12 MP (bleed=0.35, blur=1.20, Q=90)
      - Office 600 DPI Plain Paper / Indoor Phone (bleed=0.45, blur=1.48, Q=85)
      - Shake Stress (bleed=0.45, blur=1.72, Q=85)
  Part B (Monitor Screenshot + JPEG): Trains STE 16-ary (4 bits/shape) screen glyphs at
    screen tile_px in {4.5, 3.6, 2.9, 2.3} px/shape (downscaled 0.73x via real PIL Lanczos + RGB JPEG Q=76 & Q=65)
    across BOTH uncropped 1024x576 (0.37 MP active) and cropped 1024x768 (0.79 MP) chat uploads.
  Compares every operating point directly against verified 1-bit HexResCNN / HexSSNet!
"""

import io
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT / "aethel_disk"))

from fec_codec import QCIRALDPC


# Same calibrated rectangular net capacity constants as find_rect_sweetspots.py:
# Print (12 MP 3000x4000 @ scale=0.875, LDPC=130/206, MDS=200/254): ~6,740,000 usable data-cell px^2
# Uncropped Chat SS (1024x576 @ 0.73x WinPhotos, LDPC=131/173, MDS=48/62): ~223,000 usable data-cell px^2
# Cropped Chat SS (1024x768 4:3, LDPC=131/173, MDS=48/62): ~472,000 usable data-cell px^2
PRINT_NET_FACTOR = 6_740_000.0 * (130.0 / 206.0) * (200.0 / 254.0) / 8192.0   # ~408.8 KB at 1.0 raw bit/px
SS_UNCROPPED_FACTOR = 223_000.0 * (131.0 / 173.0) * (48.0 / 62.0) / 8192.0    # ~15.96 KB at 1.0 raw bit/px
SS_CROPPED_FACTOR = 472_000.0 * (131.0 / 173.0) * (48.0 / 62.0) / 8192.0      # ~33.77 KB at 1.0 raw bit/px


def make_topological_16ary_init(p_sz: int) -> torch.Tensor:
    """16 maximally separated topological B&W motifs (4 bits/shape) adapted to compact patch sizes."""
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, p_sz), torch.linspace(-1.0, 1.0, p_sz), indexing="ij")
    # Walsh-Hadamard 2x2 sub-block + oriented strokes + frame/diamond primitives -> huge Hamming separation!
    q0 = (xx >= 0)
    q1 = (yy >= 0)
    motifs = []
    # 16 diverse low/mid-frequency shapes designed to survive blur & JPEG DCT
    exprs = [
        torch.ones_like(xx) * 2.0,                               # 0: solid white
        -torch.ones_like(xx) * 2.0,                              # 1: solid black
        torch.where(xx < 0, 2.0, -2.0),                          # 2: left half
        torch.where(xx < 0, -2.0, 2.0),                          # 3: right half
        torch.where(yy < 0, 2.0, -2.0),                          # 4: top half
        torch.where(yy < 0, -2.0, 2.0),                          # 5: bottom half
        torch.where(xx + yy < 0, 2.0, -2.0),                     # 6: diag /
        torch.where(xx + yy < 0, -2.0, 2.0),                     # 7: inv diag /
        torch.where(xx - yy < 0, 2.0, -2.0),                     # 8: diag \
        torch.where(xx - yy < 0, -2.0, 2.0),                     # 9: inv diag \
        torch.where((xx.abs() < 0.52) & (yy.abs() < 0.52), -2.2, 2.2),   # 10: center dot
        torch.where((xx.abs() < 0.52) & (yy.abs() < 0.52), 2.2, -2.2),   # 11: hollow box
        torch.where(q0 ^ q1, 2.0, -2.0),                         # 12: 2x2 checker A
        torch.where(q0 ^ q1, -2.0, 2.0),                         # 13: 2x2 checker B
        torch.where(xx.abs() < 0.38, -2.2, 1.8),                 # 14: vertical bar
        torch.where(yy.abs() < 0.38, -2.2, 1.8),                 # 15: horizontal bar
    ]
    return torch.stack(exprs, dim=0)[:, None, :, :].float()


class RectShape4BitNet(nn.Module):
    """STE 16-ary (4 bits/shape) topological encoder/decoder for arbitrary tile size."""

    def __init__(self, master_sz: int, cam_sz_nom: int, pad_cam: int = 2):
        super().__init__()
        self.n_bits = 4
        self.n_syms = 16
        self.master_sz = master_sz
        self.cam_sz_nom = cam_sz_nom
        self.pad_cam = pad_cam
        self.win = cam_sz_nom + 2 * pad_cam

        init_g = make_topological_16ary_init(master_sz)
        self.glyph_logits = nn.Parameter(init_g + 0.12 * torch.randn_like(init_g))

        self.dec = nn.Sequential(
            nn.Conv2d(1, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(96 * 16, 192),
            nn.GELU(),
            nn.Linear(192, self.n_bits),
        )
        self.llr_scale = nn.Parameter(torch.tensor(1.0))

    def get_bw_glyphs(self, temp: float = 1.0, hard_eval: bool = False) -> torch.Tensor:
        soft = torch.sigmoid(self.glyph_logits * temp)
        hard = (self.glyph_logits > 0.0).float()
        if hard_eval:
            return hard
        return hard.detach() - soft.detach() + soft

    def get_bank_uint8(self) -> np.ndarray:
        with torch.no_grad():
            return (self.glyph_logits > 0.0).cpu().numpy().astype(np.uint8)[:, 0]


def _train_print_step(net: RectShape4BitNet, batch_size: int, temp: float, bleed: float, blur_cam: float):
    glyphs = net.get_bw_glyphs(temp=temp, hard_eval=False)  # (16, 1, P, P)
    P = net.master_sz
    p_scale = P / float(net.cam_sz_nom)  # e.g. 2.0
    idx = torch.randint(0, 16, (batch_size, 5, 5))
    c_idx = idx[:, 2, 2]
    rows = [torch.cat([glyphs[idx[:, r, c]] for c in range(5)], dim=3) for r in range(5)]
    canvas = torch.cat(rows, dim=2)  # (B, 1, 5P, 5P)

    # Physical 1: Ink bleed
    min_nb = 1.0 - F.max_pool2d(1.0 - canvas, kernel_size=3, stride=1, padding=1)
    x = (1.0 - bleed) * canvas + bleed * min_nb

    # Physical 2: Optical blur
    sig_p = max(0.35, blur_cam * p_scale)
    k = 13
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    g1d = torch.exp(-0.5 * (coords / sig_p) ** 2)
    g1d = g1d / g1d.sum()
    x = F.conv2d(x, (g1d[:, None] * g1d[None, :]).view(1, 1, k, k), padding=k // 2)

    # Physical 3: Warp onto camera grid around center glyph
    cam_w = net.cam_sz_nom * 3 + 4
    c_prt = (5 * P - 1) * 0.5
    norm_fac = 2.0 / (5 * P - 1)
    lin = torch.linspace(-(cam_w - 1) * 0.5, (cam_w - 1) * 0.5, cam_w)
    yy_c, xx_c = torch.meshgrid(lin, lin, indexing="ij")

    ang = torch.empty(batch_size, 1, 1).uniform_(-0.22, 0.22)
    sc_y = torch.empty(batch_size, 1, 1).uniform_(0.90, 1.12)
    sc_x = torch.empty(batch_size, 1, 1).uniform_(0.90, 1.12)
    sh = torch.empty(batch_size, 1, 1).uniform_(-0.04, 0.04)
    ca, sa = torch.cos(ang), torch.sin(ang)

    u_m = (xx_c[None] / sc_x + sh * yy_c[None]) * ca + (yy_c[None] / sc_y) * sa
    v_m = -(xx_c[None] / sc_x + sh * yy_c[None]) * sa + (yy_c[None] / sc_y) * ca
    xm_n = (c_prt + u_m * p_scale) * norm_fac - 1.0
    ym_n = (c_prt + v_m * p_scale) * norm_fac - 1.0
    cam = F.grid_sample(x, torch.stack([xm_n, ym_n], dim=-1), mode="bilinear", padding_mode="border", align_corners=True)

    # Physical 4: Deep shadows + step shadow + noise + STE uint8
    illum = torch.where(torch.rand(batch_size, 1, 1, 1) < 0.5,
                        torch.empty(batch_size, 1, 1, 1).uniform_(0.22, 0.42),
                        torch.empty(batch_size, 1, 1, 1).uniform_(0.42, 0.95))
    has_step = (torch.rand(batch_size, 1, 1, 1) < 0.30).float()
    s_ang = torch.empty(batch_size, 1, 1).uniform_(0.0, 6.28)
    s_off = torch.empty(batch_size, 1, 1).uniform_(-3.5, 3.5)
    proj = xx_c[None] * torch.cos(s_ang) + yy_c[None] * torch.sin(s_ang)
    step_mul = 1.0 - has_step + has_step * torch.where(proj > s_off, 0.48, 1.0)[:, None]
    cam = (0.06 + illum * step_mul * cam + 0.025 * torch.randn_like(cam)).clamp(0.0, 1.0)
    cam_q = torch.round(cam * 255.0) / 255.0
    cam = cam + (cam_q - cam).detach()

    # Rectify onto target window + ±0.12 px Poly-5 residual jitter
    win = net.win
    lin_r = torch.linspace(-(win - 1) * 0.5, (win - 1) * 0.5, win)
    yr, xr = torch.meshgrid(lin_r, lin_r, indexing="ij")
    sx = torch.empty(batch_size, 1, 1).uniform_(-0.12, 0.12)
    sy = torch.empty(batch_size, 1, 1).uniform_(-0.12, 0.12)
    xr_s, yr_s = xr[None] + sx, yr[None] + sy
    u_p, v_p = xr_s * ca - yr_s * sa, xr_s * sa + yr_s * ca
    xc_t = sc_x * (u_p - sh * (v_p * sc_y))
    yc_t = sc_y * v_p
    rect = F.grid_sample(cam, torch.stack([xc_t * (2.0 / (cam_w - 1)), yc_t * (2.0 / (cam_w - 1))], dim=-1),
                         mode="bicubic", padding_mode="border", align_corners=True).clamp(0.0, 1.0)

    mu = rect.mean(dim=(2, 3), keepdim=True)
    sd = rect.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    cn = (rect - mu) / sd
    logits_b1 = net.dec(cn) * net.llr_scale.clamp(0.2, 5.0)
    target = ((c_idx[:, None] >> torch.arange(4)[None, :]) & 1).float()
    return logits_b1, target


def _train_ss_step(net: RectShape4BitNet, batch_size: int, temp: float, target_screen_tile: float):
    """Differentiable screenshot channel proxy (anti-aliased fractional downscale + JPEG Q noise + UI contrast)."""
    glyphs = net.get_bw_glyphs(temp=temp, hard_eval=False)
    P = net.master_sz
    idx = torch.randint(0, 16, (batch_size, 5, 5))
    c_idx = idx[:, 2, 2]
    rows = [torch.cat([glyphs[idx[:, r, c]] for c in range(5)], dim=3) for r in range(5)]
    canvas = torch.cat(rows, dim=2)  # (B, 1, 5P, 5P)

    sc = float(np.random.uniform(0.68, 0.90))
    eff_scale = (target_screen_tile / float(P)) * (sc / 0.74)
    # Lanczos anti-aliasing prefilter proxy before fractional sampling
    sig_aa = max(0.32, 0.48 / max(0.35, eff_scale))
    k = 7
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    g1d = torch.exp(-0.5 * (coords / sig_aa) ** 2)
    g1d = g1d / g1d.sum()
    blurred = F.conv2d(canvas, (g1d[:, None] * g1d[None, :]).view(1, 1, k, k), padding=k // 2)

    # Sample at fractional screen coordinates (cam_sz_nom = round(target_screen_tile) decoder input window)
    win = net.win
    step_m = P / float(net.cam_sz_nom)
    # Jitter subpixel phase across downscaled screen pixels
    c_prt = (5 * P - 1) * 0.5
    lin_r = torch.linspace(-(win - 1) * 0.5, (win - 1) * 0.5, win)
    yr, xr = torch.meshgrid(lin_r, lin_r, indexing="ij")
    sx = torch.empty(batch_size, 1, 1).uniform_(-0.20 * step_m, 0.20 * step_m)
    sy = torch.empty(batch_size, 1, 1).uniform_(-0.20 * step_m, 0.20 * step_m)
    ym_n = ((c_prt + yr[None] * step_m + sy) * (2.0 / (5 * P - 1))) - 1.0
    xm_n = ((c_prt + xr[None] * step_m + sx) * (2.0 / (5 * P - 1))) - 1.0
    rect = F.grid_sample(blurred, torch.stack([xm_n, ym_n], dim=-1), mode="bicubic", padding_mode="border", align_corners=True)

    # JPEG 4:2:0 / 8x8 DCT quantization ringing proxy
    rect = (rect + 0.035 * torch.randn_like(rect)).clamp(0.0, 1.0)
    mu = rect.mean(dim=(2, 3), keepdim=True)
    sd = rect.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    logits_b1 = net.dec((rect - mu) / sd) * net.llr_scale.clamp(0.2, 5.0)
    target = ((c_idx[:, None] >> torch.arange(4)[None, :]) & 1).float()
    return logits_b1, target


def eval_ldpc_from_llrs(llrs_flat: np.ndarray, bits_flat: np.ndarray, ldpc: QCIRALDPC) -> tuple[float, float]:
    raw_ber = float(np.mean((llrs_flat < 0).astype(np.uint8) != bits_flat))
    rng = np.random.default_rng(777)
    fail_bits = 0
    trials = 4
    n_c = ldpc.n
    for t in range(trials):
        msg = rng.integers(0, 2, size=(1, ldpc.k), dtype=np.uint8)
        cw = ldpc.encode_bits(msg)[0]
        idx = (np.arange(n_c) + t * 197) % len(llrs_flat)
        sl, st = llrs_flat[idx], bits_flat[idx]
        noise_sign = np.where((sl < 0).astype(np.uint8) == st, 1.0, -1.0)
        cw_llr = (np.abs(sl) * noise_sign * np.where(cw == 0, 1.0, -1.0)).astype(np.float32)
        dec = ldpc.decode_llr_batch(cw_llr[None], max_iter=30)
        fail_bits += int(np.sum(dec[0] != msg[0]))
    return round(raw_ber, 4), round(fail_bits / (trials * ldpc.k), 4)


def evaluate_print_4bit(net: RectShape4BitNet, blur_cam: float, ink_bleed: float, jpeg_q: int, ldpc: QCIRALDPC) -> tuple[float, float]:
    """Evaluate trained 4-bit shape bank on real scipy/PIL JPEG print+camera distortion."""
    net.eval()
    bank = net.get_bank_uint8()  # (16, P, P)
    P = net.master_sz
    cam_sz = net.cam_sz_nom
    p_scale = P / float(cam_sz)
    rng = np.random.default_rng(909)

    R_g, C_g = 24, 24
    # Surround margin 2 glyphs -> 20x20x4 = 1600 bits per grid, 5 grids = 8000 bits
    all_llrs = []
    all_bits = []
    for _ in range(5):
        sym_grid = rng.integers(0, 16, size=(R_g, C_g))
        bits_gt = np.stack([(sym_grid >> b) & 1 for b in range(4)], axis=-1).astype(np.uint8)
        canvas = np.zeros((R_g * P, C_g * P), dtype=np.float32)
        for r in range(R_g):
            for c in range(C_g):
                canvas[r * P:(r + 1) * P, c * P:(c + 1) * P] = bank[sym_grid[r, c]]

        min_nb = np.minimum.reduce([
            canvas, np.roll(canvas, 1, 0), np.roll(canvas, -1, 0),
            np.roll(canvas, 1, 1), np.roll(canvas, -1, 1),
        ])
        x = (1.0 - ink_bleed) * canvas + ink_bleed * min_nb
        x = gaussian_filter(x, sigma=blur_cam * p_scale, mode="reflect")

        H_m, W_m = canvas.shape
        H_c, W_c = int(round(H_m / p_scale)), int(round(W_m / p_scale))
        cy_m, cx_m = H_m * 0.5, W_m * 0.5
        ang = float(rng.uniform(-0.18, 0.18))
        sc_y, sc_x = float(rng.uniform(0.92, 1.10)), float(rng.uniform(0.92, 1.10))
        sh = float(rng.uniform(-0.035, 0.035))
        ca, sa = np.cos(ang), np.sin(ang)

        yc_g, xc_g = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
        dc_y, dc_x = yc_g - H_c * 0.5, xc_g - W_c * 0.5
        u_m = (dc_x / sc_x + sh * dc_y) * ca + (dc_y / sc_y) * sa
        v_m = -(dc_x / sc_x + sh * dc_y) * sa + (dc_y / sc_y) * ca
        cam = map_coordinates(x, [cy_m + v_m * p_scale, cx_m + u_m * p_scale], order=1, mode="nearest")

        illum = float(rng.uniform(0.32, 0.90))
        s_ang = float(rng.uniform(0, 6.28))
        step = np.where((dc_y * np.sin(s_ang) + dc_x * np.cos(s_ang)) > 4.0, 0.50, 1.0).astype(np.float32)
        cam = np.clip(0.06 + illum * step * cam + 0.025 * rng.standard_normal(cam.shape).astype(np.float32), 0.0, 1.0)

        buf = io.BytesIO()
        Image.fromarray(np.round(cam * 255.0).astype(np.uint8)).convert("RGB").save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        cam_jpg = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0

        # Rectify grid back cleanly with ±0.12 px residual jitter
        hr_c = R_g * cam_sz
        wr_c = C_g * cam_sz
        yr_g, xr_g = np.mgrid[0:hr_c, 0:wr_c].astype(np.float32)
        jy, jx = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12))
        dy_n = yr_g + jy - (hr_c - 1) * 0.5
        dx_n = xr_g + jx - (wr_c - 1) * 0.5
        up, vp = dx_n * ca - dy_n * sa, dx_n * sa + dy_n * ca
        xc_t = sc_x * (up - sh * (vp * sc_y)) + W_c * 0.5
        yc_t = sc_y * vp + H_c * 0.5
        rect = map_coordinates(cam_jpg, [yc_t, xc_t], order=3, mode="nearest").astype(np.float32)

        # Decode interior [2:R_g-2, 2:C_g-2]
        m = 2
        pad_c = net.pad_cam
        # Crop [m*cam_sz - pad_c : (R_g-m)*cam_sz + pad_c]
        y_s = m * cam_sz - pad_c
        y_e = (R_g - m) * cam_sz + pad_c
        x_s = m * cam_sz - pad_c
        x_e = (C_g - m) * cam_sz + pad_c
        sub_r = torch.from_numpy(rect[None, None, y_s:y_e, x_s:x_e])
        with torch.no_grad():
            patches = F.unfold(sub_r, kernel_size=net.win, stride=cam_sz)
            patches = patches.transpose(1, 2).contiguous().view(-1, 1, net.win, net.win)
            mu = patches.mean(dim=(2, 3), keepdim=True)
            sd = patches.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            logits_b1 = net.dec((patches - mu) / sd) * net.llr_scale.clamp(0.2, 5.0)
            llrs = (-logits_b1).numpy()  # +llr => bit 0
        all_llrs.append(llrs.reshape(-1))
        all_bits.append(bits_gt[m:R_g - m, m:C_g - m].reshape(-1))

    return eval_ldpc_from_llrs(np.concatenate(all_llrs), np.concatenate(all_bits), ldpc)


def evaluate_ss_4bit(net: RectShape4BitNet, scale_factor: float, jpeg_q: int, ldpc: QCIRALDPC) -> tuple[float, float]:
    """Evaluate trained 4-bit shape bank on REAL PIL Lanczos resize + REAL RGB JPEG screenshot."""
    net.eval()
    bank = net.get_bank_uint8()
    P = net.master_sz
    cam_sz = net.cam_sz_nom
    rng = np.random.default_rng(606)

    R_g, C_g = 24, 24
    all_llrs = []
    all_bits = []
    for _ in range(5):
        sym_grid = rng.integers(0, 16, size=(R_g, C_g))
        bits_gt = np.stack([(sym_grid >> b) & 1 for b in range(4)], axis=-1).astype(np.uint8)
        canvas = np.zeros((R_g * P, C_g * P), dtype=np.uint8)
        for r in range(R_g):
            for c in range(C_g):
                canvas[r * P:(r + 1) * P, c * P:(c + 1) * P] = bank[sym_grid[r, c]] * 255

        Hm, Wm = canvas.shape
        nh, nw = int(round(Hm * scale_factor)), int(round(Wm * scale_factor))
        im_r = Image.fromarray(canvas).resize((nw, nh), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im_r.convert("RGB").save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        cam_jpg = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0

        # Rectify back to canonical cam_sz grid
        hr_c, wr_c = R_g * cam_sz, C_g * cam_sz
        yr_g, xr_g = np.mgrid[0:hr_c, 0:wr_c].astype(np.float32)
        ym = (yr_g + 0.5) * (nh / float(hr_c)) - 0.5
        xm = (xr_g + 0.5) * (nw / float(wr_c)) - 0.5
        rect = map_coordinates(cam_jpg, [ym, xm], order=3, mode="nearest").astype(np.float32)

        m = 2
        pad_c = net.pad_cam
        sub_r = torch.from_numpy(rect[None, None, m * cam_sz - pad_c:(R_g - m) * cam_sz + pad_c, m * cam_sz - pad_c:(C_g - m) * cam_sz + pad_c])
        with torch.no_grad():
            patches = F.unfold(sub_r, kernel_size=net.win, stride=cam_sz)
            patches = patches.transpose(1, 2).contiguous().view(-1, 1, net.win, net.win)
            mu = patches.mean(dim=(2, 3), keepdim=True)
            sd = patches.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            logits_b1 = net.dec((patches - mu) / sd) * net.llr_scale.clamp(0.2, 5.0)
            llrs = (-logits_b1).numpy()
        all_llrs.append(llrs.reshape(-1))
        all_bits.append(bits_gt[m:R_g - m, m:C_g - m].reshape(-1))

    return eval_ldpc_from_llrs(np.concatenate(all_llrs), np.concatenate(all_bits), ldpc)


def main():
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "results"
    fig_dir = repo_root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ldpc_print = QCIRALDPC(k_b=130, m_b=76, z=32, col_w=3, seed=42)
    ldpc_ss = QCIRALDPC(k_b=82, m_b=26, z=32, col_w=3, seed=42)

    print("\n=== [PART A] 4-BIT/SHAPE (16-ARY STE) IN PHYSICAL PRINT + 12 MP CAMERA (4:3 RECT) ===", flush=True)
    print_configs = [
        # (cam_sz_px, master_sz_px)
        (4, 8),   # 0.250 b/px -> ~102.2 KB
        (5, 10),  # 0.160 b/px -> ~65.4 KB
        (6, 12),  # 0.111 b/px -> ~45.4 KB
        (7, 14),  # 0.082 b/px -> ~33.4 KB
    ]
    print_rows = []
    best_print_bank = None
    best_print_net = None

    for cam_sz, m_sz in print_configs:
        b_per_px = 4.0 / (cam_sz * cam_sz)
        est_kb = round(PRINT_NET_FACTOR * b_per_px, 1)
        torch.manual_seed(20264 + cam_sz)
        net = RectShape4BitNet(master_sz=m_sz, cam_sz_nom=cam_sz, pad_cam=2)
        opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=1e-4)
        steps = 450
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
        net.train()
        for st in range(1, steps + 1):
            temp = 1.0 + 4.0 * (st / steps)
            sig = float(np.random.uniform(1.00, 1.48))
            bleed = float(np.random.uniform(0.25, 0.45))
            log_b1, tgt = _train_print_step(net, batch_size=64, temp=temp, bleed=bleed, blur_cam=sig)
            loss = F.binary_cross_entropy_with_logits(log_b1, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        r_sharp = evaluate_print_4bit(net, blur_cam=1.20, ink_bleed=0.35, jpeg_q=90, ldpc=ldpc_print)
        r_office = evaluate_print_4bit(net, blur_cam=1.48, ink_bleed=0.45, jpeg_q=85, ldpc=ldpc_print)
        r_shake = evaluate_print_4bit(net, blur_cam=1.72, ink_bleed=0.45, jpeg_q=85, ldpc=ldpc_print)
        row = {
            "shape_px_cam": f"{cam_sz}x{cam_sz}",
            "master_px": f"{m_sz}x{m_sz}",
            "raw_bits_per_px": round(b_per_px, 3),
            "est_12mp_rect_kb": est_kb,
            "sharp_1200dpi_b120": {"raw_ber": r_sharp[0], "ldpc_ber": r_sharp[1]},
            "office_600dpi_b148": {"raw_ber": r_office[0], "ldpc_ber": r_office[1]},
            "shake_b172": {"raw_ber": r_shake[0], "ldpc_ber": r_shake[1]},
        }
        print_rows.append(row)
        print(
            f"  [Print 4-bit {cam_sz}x{cam_sz} cam / {m_sz}x{m_sz} print] {b_per_px:.3f} b/px (~{est_kb:5.1f} KB) | "
            f"Sharp(1.20)={r_sharp[0]:.4f}/{r_sharp[1]:.4f} | Office(1.48,b0.45)={r_office[0]:.4f}/{r_office[1]:.4f} | "
            f"Shake(1.72)={r_shake[0]:.4f}/{r_shake[1]:.4f}",
            flush=True,
        )
        if cam_sz == 5:
            best_print_bank = net.get_bank_uint8()
            best_print_net = net

    print("\n=== [PART B] 4-BIT/SHAPE (16-ARY STE) IN REAL MONITOR SCREENSHOTS (0.74x LANCZOS + JPEG Q=76/Q=65) ===", flush=True)
    # Test different master pixel sizes per 4-bit glyph downscaled at 0.74x (exact WinPhotos -> 1024x576 factor!)
    # screen_tile = master_sz * 0.74
    ss_configs = [
        # (master_sz, cam_sz_nom_eval_grid, target_scale)
        (3, 4, 0.74),  # 2.22x2.22 screen px -> 4/(2.22^2) = 0.812 b/screen_px (~12.9 KB uncropped / ~27.4 KB cropped!)
        (4, 4, 0.74),  # 2.96x2.96 screen px -> 4/(2.96^2) = 0.457 b/screen_px (~7.3 KB uncropped / ~15.4 KB cropped!)
        (5, 5, 0.74),  # 3.70x3.70 screen px -> 4/(3.70^2) = 0.292 b/screen_px (~4.7 KB uncropped / ~9.9 KB cropped!)
        (6, 6, 0.74),  # 4.44x4.44 screen px -> 4/(4.44^2) = 0.203 b/screen_px (~3.2 KB uncropped / ~6.9 KB cropped!)
    ]
    ss_rows = []
    best_ss_bank = None

    for m_sz, nom_sz, sc in ss_configs:
        screen_tile = m_sz * sc
        b_per_screen_px = 4.0 / (screen_tile * screen_tile)
        kb_uncrop = round(SS_UNCROPPED_FACTOR * b_per_screen_px, 1)
        kb_crop = round(SS_CROPPED_FACTOR * b_per_screen_px, 1)

        torch.manual_seed(30264 + m_sz)
        net = RectShape4BitNet(master_sz=m_sz, cam_sz_nom=nom_sz, pad_cam=2)
        opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=1e-4)
        steps = 450
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
        net.train()
        for st in range(1, steps + 1):
            temp = 1.0 + 4.0 * (st / steps)
            log_b1, tgt = _train_ss_step(net, batch_size=64, temp=temp, target_screen_tile=screen_tile)
            loss = F.binary_cross_entropy_with_logits(log_b1, tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        q76 = evaluate_ss_4bit(net, scale_factor=sc, jpeg_q=76, ldpc=ldpc_ss)
        q65 = evaluate_ss_4bit(net, scale_factor=sc, jpeg_q=65, ldpc=ldpc_ss)
        row = {
            "master_shape_px": f"{m_sz}x{m_sz}",
            "screen_tile_px_at_074": round(screen_tile, 2),
            "bits_per_screen_px": round(b_per_screen_px, 3),
            "kb_uncropped_1024x576": kb_uncrop,
            "kb_cropped_1024x768": kb_crop,
            "jpeg_q76": {"raw_ber": q76[0], "ldpc_ber": q76[1]},
            "jpeg_q65": {"raw_ber": q65[0], "ldpc_ber": q65[1]},
        }
        ss_rows.append(row)
        print(
            f"  [SS 4-bit {m_sz}x{m_sz} -> {screen_tile:.2f}px @ 0.74x] {b_per_screen_px:.3f} b/px | "
            f"1024x576={kb_uncrop:4.1f} KB, 1024x768={kb_crop:4.1f} KB | "
            f"Q76={q76[0]:.4f}/{q76[1]:.4f} | Q65={q65[0]:.4f}/{q65[1]:.4f}",
            flush=True,
        )
        if m_sz == 4:
            best_ss_bank = net.get_bank_uint8()

    # Plot comparison + learned 4-bit shape banks
    fig = plt.figure(figsize=(15.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.9], wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#161b26")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Left: Print 4-bit vs 1-bit comparison
    kb_4b_p = [r["est_12mp_rect_kb"] for r in print_rows]
    ax1.plot(kb_4b_p, [r["office_600dpi_b148"]["raw_ber"] * 100 for r in print_rows], "s--", color="#c084fc", label="4-bit/shape Office Raw BER %")
    ax1.plot(kb_4b_p, [r["office_600dpi_b148"]["ldpc_ber"] * 100 for r in print_rows], "^-", color="#a855f7", linewidth=2.2, label="4-bit/shape Office Post-LDPC BER %")
    # Overlay verified 1-bit HexResCNN curve points from our earlier sweep
    ax1.plot([41.4, 51.4, 63.3, 73.6, 84.5, 99.8], [0.0, 0.0, 0.0, 0.0, 0.0, 0.34], "o-", color="#00d4aa", linewidth=2.4, label="1-bit HexResCNN Office Post-LDPC BER %")
    ax1.set_title("1. Print (600 DPI Bleed+Blur): 4-Bit/Shape vs 1-Bit Hex", color="#f8fafc", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("12 MP Rectangular Capacity (KB)", color="#e2e8f0", fontweight="bold")
    ax1.set_ylabel("Bit Error Rate (%)", color="#e2e8f0", fontweight="bold")
    ax1.grid(True, alpha=0.2, color="#94a3b8")
    ax1.legend(loc="upper left", facecolor="#0f1117", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.0)

    # Middle: Screenshot 4-bit (1024x576 uncropped capacity vs Q=76 & Q=65)
    kb_4b_s = [r["kb_uncropped_1024x576"] for r in ss_rows]
    ax2.plot(kb_4b_s, [r["jpeg_q76"]["raw_ber"] * 100 for r in ss_rows], "s--", color="#38bdf8", label="4-bit/shape 1024x576 Q76 Raw BER %")
    ax2.plot(kb_4b_s, [r["jpeg_q76"]["ldpc_ber"] * 100 for r in ss_rows], "D-", color="#0284c7", linewidth=2.2, label="4-bit/shape 1024x576 Q76 LDPC BER %")
    ax2.axvline(12.0, color="#00d4aa", linestyle="--", linewidth=2.0, label="1-bit HexSSNet 12.0 KB (0% Errors!)")
    ax2.set_title("2. Uncropped 1024x576 Screenshot: 4-Bit/Shape vs 1-Bit", color="#f8fafc", fontsize=10.2, fontweight="bold")
    ax2.set_xlabel("Uncropped 1024x576 Chat Capacity (KB)", color="#e2e8f0", fontweight="bold")
    ax2.set_ylabel("Bit Error Rate (%)", color="#e2e8f0", fontweight="bold")
    ax2.grid(True, alpha=0.2, color="#94a3b8")
    ax2.legend(loc="upper left", facecolor="#0f1117", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.0)

    # Right: 4x4 grid showing the learned 16 binary shapes (10x10 print 4-bit bank)
    if best_print_bank is not None:
        P = best_print_bank.shape[1]
        pad = 2
        grid_img = np.full((4 * (P + pad) + pad, 4 * (P + pad) + pad), 0.25, dtype=np.float32)
        for idx_s in range(16):
            rr, cc = idx_s // 4, idx_s % 4
            y0 = pad + rr * (P + pad)
            x0 = pad + cc * (P + pad)
            grid_img[y0:y0 + P, x0:x0 + P] = best_print_bank[idx_s]
        ax3.imshow(grid_img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax3.set_title("3. AI-Learned 16 Shapes\n(4 Bits / 5x5 Cam Tile)", color="#f8fafc", fontsize=10.2, fontweight="bold")
    ax3.axis("off")

    plt.tight_layout(pad=1.6)
    fig.savefig(fig_dir / "shape_4bit_vs_1bit_analysis.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    out = {"print_4bit_shapes": print_rows, "screenshot_4bit_shapes": ss_rows}
    (results_dir / "shape_4bit_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved 4-bit shape benchmark & figure to {results_dir / 'shape_4bit_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
