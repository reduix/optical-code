"""
Neural Joint Hexagonal Equalizer / Decoder (HexResCNN) for high-density 1-bit AethelDisk:
Replaces linear 2D-DFE with a 2x checkerboard-aligned Residual ConvNet trained end-to-end
against ink bleed, optical blur, anisotropic perspective warp, deep shadows, and razor step shadows.
"""

import io
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
import torch.nn as nn
import torch.nn.functional as F


class HexResCNN(nn.Module):
    """
    Residual ConvNet operating on 2x checkerboard-aligned rectified hex sectors.
    Hex cell (r, c) maps to integer pixel (2*r, 2*c + (r % 2)).
    """

    def __init__(self, out_bits: int = 1, ch: int = 56):
        super().__init__()
        self.out_bits = out_bits
        self.stem = nn.Sequential(
            nn.Conv2d(2, ch, 5, padding=2),
            nn.GELU(),
        )
        self.res1 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(ch, ch, 5, padding=2),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, out_bits, 1),
        )
        self.llr_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, rect: torch.Tensor) -> torch.Tensor:
        mu1 = F.avg_pool2d(rect, 9, stride=1, padding=4)
        sd1 = (F.avg_pool2d(rect * rect, 9, stride=1, padding=4) - mu1 * mu1).clamp(min=1e-5).sqrt()
        c1 = (rect - mu1) / sd1

        mu2 = F.avg_pool2d(rect, 19, stride=1, padding=9)
        sd2 = (F.avg_pool2d(rect * rect, 19, stride=1, padding=9) - mu2 * mu2).clamp(min=1e-5).sqrt()
        c2 = (rect - mu2) / sd2

        x = self.stem(torch.cat([c1, c2], dim=1))
        x = x + self.res1(x)
        x = x + self.res2(x)
        return self.head(x) * self.llr_scale.clamp(0.2, 5.0)


def _render_hex_grid_np(bits_grid: np.ndarray, dx_cam: float, p_scale: int,
                        r_black: float = 0.62) -> tuple[np.ndarray, float, float]:
    R, C = bits_grid.shape
    dy_cam = dx_cam * np.sqrt(3.0) / 2.0
    pad_cam = 8.0
    H_c = int(np.ceil((R - 1) * dy_cam + 2 * pad_cam)) + 2
    W_c = int(np.ceil((C - 0.5) * dx_cam + 2 * pad_cam)) + 2
    H_m, W_m = H_c * p_scale, W_c * p_scale

    yy = np.arange(H_m, dtype=np.float32)[:, None] / p_scale - np.float32(pad_cam)
    xx = np.arange(W_m, dtype=np.float32)[None, :] / p_scale - np.float32(pad_cam)

    R_hex = np.float32(dx_cam / np.sqrt(3.0))
    inv_R = np.float32(1.0 / R_hex)
    q_f = (xx * np.float32(np.sqrt(3.0) / 3.0) - yy * np.float32(1.0 / 3.0)) * inv_R
    r_f = (yy * np.float32(2.0 / 3.0)) * inv_R
    s_f = -q_f - r_f
    qi, ri, si = np.round(q_f), np.round(r_f), np.round(s_f)
    dq, dr, ds = np.abs(qi - q_f), np.abs(ri - r_f), np.abs(si - s_f)
    m_q = (dq > dr) & (dq > ds)
    m_r = (~m_q) & (dr > ds)
    qi = np.where(m_q, -ri - si, qi).astype(np.int32)
    ri = np.where(m_r, -qi - si, ri).astype(np.int32)

    rr = np.clip(ri, 0, R - 1)
    cc = np.clip(qi + ((ri - (ri & 1)) >> 1), 0, C - 1)
    cy_c = rr * np.float32(dy_cam)
    cx_c = cc * np.float32(dx_cam) + (rr & 1) * np.float32(dx_cam * 0.5)
    d2 = (xx - cx_c) ** 2 + (yy - cy_c) ** 2

    val = bits_grid[rr, cc]
    if r_black < 0.999:
        is_black = (val == 0) & (d2 <= np.float32((r_black * dx_cam) ** 2))
    else:
        is_black = (val == 0)
    return np.where(is_black, 0.0, 1.0).astype(np.float32), pad_cam, dy_cam


def _simulate_hex_batch(
    batch_size: int, R: int, C: int, dx_range: tuple[float, float], r_black: float,
    rng: np.random.Generator, p_scale: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate exact 1x master PhysicalChannelSimulator physics + bicubic 2x checkerboard rectification."""
    bits = rng.integers(0, 2, size=(batch_size, R, C), dtype=np.uint8)
    targets = bits[:, None, :, :].astype(np.float32)

    iy, ix = np.mgrid[0:2 * R, 0:2 * C].astype(np.float32)
    rect_list = []

    for b in range(batch_size):
        dx_m = float(rng.uniform(*dx_range))
        canvas, pad_m, dy_m = _render_hex_grid_np(bits[b], dx_cam=dx_m, p_scale=p_scale, r_black=r_black)
        y_nom = pad_m + (iy * 0.5) * dy_m
        x_nom = pad_m + (ix * 0.5) * dx_m

        bleed = float(rng.uniform(0.26, 0.42))
        blur = float(rng.uniform(1.02, 1.48))
        # Exact 4-neighbor ink bleed matching PhysicalChannelSimulator
        min_nb = np.minimum.reduce([
            canvas, np.roll(canvas, 1, 0), np.roll(canvas, -1, 0),
            np.roll(canvas, 1, 1), np.roll(canvas, -1, 1),
        ])
        x = (1.0 - bleed) * canvas + bleed * min_nb
        x = gaussian_filter(x, sigma=blur * p_scale, mode="reflect")

        H_m, W_m = canvas.shape
        cy_m, cx_m = H_m * 0.5, W_m * 0.5
        ang = float(rng.uniform(-0.35, 0.35))
        sc_y = float(rng.uniform(0.87, 1.06))
        sc_x = float(rng.uniform(0.87, 1.06))
        sh = float(rng.uniform(-0.04, 0.04))
        ca, sa = np.cos(ang), np.sin(ang)

        H_c, W_c = H_m // p_scale, W_m // p_scale
        yc_g, xc_g = np.mgrid[0:H_c, 0:W_c].astype(np.float32)
        dc_y, dc_x = yc_g - H_c * 0.5, xc_g - W_c * 0.5
        ym = cy_m + (-(dc_x / sc_x + sh * dc_y) * sa + (dc_y / sc_y) * ca) * p_scale
        xm = cx_m + ((dc_x / sc_x + sh * dc_y) * ca + (dc_y / sc_y) * sa) * p_scale
        cam = map_coordinates(x, [ym, xm], order=1, mode="nearest")

        illum = float(rng.uniform(0.18, 0.36)) if rng.random() < 0.55 else float(rng.uniform(0.36, 0.95))
        if rng.random() < 0.32:
            s_ang = float(rng.uniform(0.0, 2 * np.pi))
            s_off = float(rng.uniform(-6.0, 6.0))
            step = np.where(dc_y * np.sin(s_ang) + dc_x * np.cos(s_ang) > s_off, 0.48, 1.0).astype(np.float32)
        else:
            step = 1.0
        grad = (1.0 - 0.16 * (xc_g / max(1.0, W_c))).astype(np.float32)
        cam = np.clip(0.06 + illum * step * grad * cam + 0.025 * rng.standard_normal(cam.shape).astype(np.float32), 0.0, 1.0)
        cam = np.round(cam * 255.0).astype(np.float32) / 255.0

        jy, jx = float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14))
        dy_nom, dx_nom = (y_nom + jy) - H_c * 0.5, (x_nom + jx) - W_c * 0.5
        u_p = dx_nom * ca - dy_nom * sa
        v_p = dx_nom * sa + dy_nom * ca
        xc_t = sc_x * (u_p - sh * (v_p * sc_y)) + W_c * 0.5
        yc_t = sc_y * v_p + H_c * 0.5
        rect = map_coordinates(cam, [yc_t, xc_t], order=3, mode="nearest").astype(np.float32)
        rect_list.append(rect)

    return torch.from_numpy(np.stack(rect_list, axis=0)[:, None, :, :]), torch.from_numpy(targets)


def extract_checkerboard_samples(logits_2x: torch.Tensor, margin_cells: int = 4) -> torch.Tensor:
    B, K, H2, W2 = logits_2x.shape
    R, C = H2 // 2, W2 // 2
    r_idx = torch.arange(margin_cells, R - margin_cells, device=logits_2x.device)
    c_idx = torch.arange(margin_cells, C - margin_cells, device=logits_2x.device)
    rr, cc = torch.meshgrid(r_idx, c_idx, indexing="ij")
    return logits_2x[:, :, 2 * rr, 2 * cc + (rr % 2)]


def train_or_load_hexcnn(
    weights_path: Path,
    dx_range: tuple[float, float] = (2.42, 2.72),
    r_black: float = 0.62,
    steps: int = 500,
    force_retrain: bool = False,
) -> HexResCNN:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    net = HexResCNN(out_bits=1, ch=56)
    if weights_path.exists() and not force_retrain:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        print(f"Loaded pre-trained HexResCNN from {weights_path} (final_BER={ckpt.get('eval_ber', 'N/A')})", flush=True)
        return net

    print(f"Training HexResCNN (dx_cam in {dx_range}, r_black={r_black}, steps={steps})...", flush=True)
    torch.manual_seed(202670)
    rng = np.random.default_rng(202670)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    R, C, margin = 20, 20, 4
    t0 = time.time()
    net.train()
    for st in range(1, steps + 1):
        rect_t, tgt = _simulate_hex_batch(10, R, C, dx_range=dx_range, r_black=r_black, rng=rng)
        logits = extract_checkerboard_samples(net(rect_t), margin_cells=margin)
        tgt_in = tgt[:, :, margin:R - margin, margin:C - margin]
        loss = F.binary_cross_entropy_with_logits(logits, tgt_in)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if st % 100 == 0 or st == steps:
            with torch.no_grad():
                ber = float(((logits > 0).float() != tgt_in).float().mean())
            print(f"  step {st:3d}/{steps} | loss={loss.item():.4f} | train_BER={ber:.4f} | t={time.time()-t0:.1f}s", flush=True)

    net.eval()
    with torch.no_grad():
        rect_ev, tgt_ev = _simulate_hex_batch(8, 30, 30, dx_range=(2.55, 2.55), r_black=r_black, rng=np.random.default_rng(999))
        log_ev = extract_checkerboard_samples(net(rect_ev), margin_cells=4)
        eval_ber = round(float(((log_ev > 0).float() != tgt_ev[:, :, 4:26, 4:26]).float().mean()), 5)
    torch.save({"model_state": net.state_dict(), "eval_ber": eval_ber, "dx_range": dx_range, "r_black": r_black}, weights_path)
    print(f"Saved HexResCNN weights to {weights_path} (eval_BER={eval_ber})", flush=True)
    return net


def _simulate_ss_batch(
    batch_size: int, R: int, C: int, dx_range: tuple[float, float], r_black: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate real monitor fractional DPI scaling (Lanczos/Bicubic) + RGB JPEG compression."""
    bits = rng.integers(0, 2, size=(batch_size, R, C), dtype=np.uint8)
    targets = bits[:, None, :, :].astype(np.float32)
    iy, ix = np.mgrid[0:2 * R, 0:2 * C].astype(np.float32)
    rect_list = []
    for b in range(batch_size):
        dx = float(rng.uniform(*dx_range))
        sc = float(rng.uniform(0.73, 1.03))
        q = int(rng.integers(72, 93))
        canvas, pad, dy = _render_hex_grid_np(bits[b], dx_cam=dx, p_scale=1, r_black=r_black)
        Hm, Wm = canvas.shape
        im_m = Image.fromarray((canvas * 255.0).astype(np.uint8))
        nh, nw = int(round(Hm * sc)), int(round(Wm * sc))
        im_r = im_m.resize((nw, nh), Image.Resampling.LANCZOS if rng.random() < 0.6 else Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im_r.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        cam = np.asarray(Image.open(buf).convert("L"), dtype=np.float32) / 255.0
        sh_y, sh_x = float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14))
        ym = (pad + (iy * 0.5) * dy + sh_y) * (nh / Hm)
        xm = (pad + (ix * 0.5) * dx + sh_x) * (nw / Wm)
        rect_list.append(map_coordinates(cam, [ym, xm], order=3, mode="nearest").astype(np.float32))
    return torch.from_numpy(np.stack(rect_list)[:, None]), torch.from_numpy(targets)


def train_or_load_hexss(
    weights_path: Path,
    dx_range: tuple[float, float] = (1.52, 1.68),
    r_black: float = 1.0,
    steps: int = 340,
    force_retrain: bool = False,
) -> HexResCNN:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    net = HexResCNN(out_bits=1, ch=48)
    if weights_path.exists() and not force_retrain:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        print(f"Loaded pre-trained HexSSNet from {weights_path} (eval_BER={ckpt.get('eval_ber', 'N/A')})", flush=True)
        return net

    print(f"Training HexSSNet for JPEG Screenshots (dx in {dx_range}, steps={steps})...", flush=True)
    torch.manual_seed(202620)
    rng = np.random.default_rng(202620)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    R, C, margin = 22, 22, 4
    t0 = time.time()
    net.train()
    for st in range(1, steps + 1):
        rect_t, tgt = _simulate_ss_batch(10, R, C, dx_range=dx_range, r_black=r_black, rng=rng)
        logits = extract_checkerboard_samples(net(rect_t), margin_cells=margin)
        tgt_in = tgt[:, :, margin:R - margin, margin:C - margin]
        loss = F.binary_cross_entropy_with_logits(logits, tgt_in)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if st % 85 == 0 or st == steps:
            with torch.no_grad():
                ber = float(((logits > 0).float() != tgt_in).float().mean())
            print(f"  step {st:3d}/{steps} | loss={loss.item():.4f} | train_BER={ber:.4f} | t={time.time()-t0:.1f}s", flush=True)

    net.eval()
    with torch.no_grad():
        rect_ev, tgt_ev = _simulate_ss_batch(6, 36, 36, dx_range=(1.60, 1.60), r_black=r_black, rng=np.random.default_rng(888))
        log_ev = extract_checkerboard_samples(net(rect_ev), margin_cells=4)
        eval_ber = round(float(((log_ev > 0).float() != tgt_ev[:, :, 4:32, 4:32]).float().mean()), 5)
    torch.save({"model_state": net.state_dict(), "eval_ber": eval_ber, "dx_range": dx_range, "r_black": r_black}, weights_path)
    print(f"Saved HexSSNet weights to {weights_path} (eval_BER={eval_ber})", flush=True)
    return net
