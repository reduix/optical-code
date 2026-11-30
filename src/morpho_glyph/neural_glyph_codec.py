"""
MorphoGlyph Neural Optical Codec (PyTorch STE Autoencoder + PatchCNN Decoder):
Breaks free of binary 'black=0 / white=1' dots by learning 64 distinct pure B&W
organic fingerprint/butterfly-scale glyphs (12x12 printer ink px = 6x6 phone cam px,
encoding 6 bits per glyph) jointly trained through a differentiable physical phone-camera
channel simulator (ink bleed, Gaussian blur, subpixel warp, harsh shadow, sensor noise).
"""

import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MorphoGlyphNet(nn.Module):
    def __init__(self, n_bits: int = 4, cam_sz: int = 6, p_scale: int = 2):
        super().__init__()
        self.n_bits = n_bits
        self.n_syms = 2 ** n_bits
        self.cam_sz = cam_sz
        self.p_scale = p_scale
        self.p_sz = cam_sz * p_scale  # 12
        self.pad_cam = 2
        self.win = cam_sz + 2 * self.pad_cam  # 10x10 camera window per glyph

        # Initialize 16 symbols with diverse curved fingerprint/butterfly-wing Gabor motifs
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.p_sz),
            torch.linspace(-1.0, 1.0, self.p_sz),
            indexing="ij",
        )
        rng_g = torch.Generator().manual_seed(42)
        init_g = torch.zeros(self.n_syms, 1, self.p_sz, self.p_sz)
        for s in range(self.n_syms):
            ang = (s % 8) * (torch.pi / 8.0)
            freq = 2.4 + 1.2 * ((s // 8) % 2)
            phase = ((s // 16) % 2) * torch.pi
            u = xx * torch.cos(torch.tensor(ang)) + yy * torch.sin(torch.tensor(ang))
            v = -xx * torch.sin(torch.tensor(ang)) + yy * torch.cos(torch.tensor(ang))
            curve = 0.25 * (v ** 2) - 0.10 * (u ** 2)
            init_g[s, 0] = 1.6 * torch.cos(freq * (u + curve) + phase)
        init_g += 0.2 * torch.randn(init_g.shape, generator=rng_g)
        self.glyph_logits = nn.Parameter(init_g)

        # Neural PatchCNN Decoder: takes locally normalized (N, 1, 10, 10) patch -> 4 soft bit logits
        self.dec = nn.Sequential(
            nn.Conv2d(1, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),  # 10x10 -> 5x5
            nn.GELU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(96 * 5 * 5, 192),
            nn.GELU(),
            nn.Linear(192, n_bits),
        )
        self.llr_scale = nn.Parameter(torch.tensor(1.0))

    def get_bw_glyphs(self, temp: float = 1.0, hard_eval: bool = False) -> torch.Tensor:
        soft = torch.sigmoid(self.glyph_logits * temp)
        hard = (self.glyph_logits > 0.0).float()
        if hard_eval:
            return hard
        return hard.detach() - soft.detach() + soft

    def get_glyph_bank_uint8(self) -> np.ndarray:
        """Return strictly binary (64, 12, 12) uint8 {0, 1} glyph dictionary."""
        with torch.no_grad():
            return (self.glyph_logits > 0.0).cpu().numpy().astype(np.uint8)[:, 0]

    def decode_rectified_sector(self, cam_rect: torch.Tensor) -> torch.Tensor:
        """
        cam_rect: (B, 1, H_g*6 + 4, W_g*6 + 4) float32 rectified camera sector in [0, 1].
        Returns soft LLRs of shape (B, H_g, W_g, 6) where +LLR => bit 0, -LLR => bit 1.
        """
        B, _, H_px, W_px = cam_rect.shape
        H_g = (H_px - 2 * self.pad_cam) // self.cam_sz
        W_g = (W_px - 2 * self.pad_cam) // self.cam_sz

        # Extract all (H_g * W_g) 10x10 patches in one vectorized im2col call
        patches = F.unfold(cam_rect, kernel_size=self.win, stride=self.cam_sz)  # (B, 100, H_g*W_g)
        patches = patches.transpose(1, 2).contiguous().view(-1, 1, self.win, self.win)

        # Per-patch local contrast/illumination normalization (cancels shadows & glare)
        mu = patches.mean(dim=(2, 3), keepdim=True)
        sd = patches.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        pn = (patches - mu) / sd

        # Note: dec predicts logit(bit == 1). LDPC convention: +LLR => bit 0, -LLR => bit 1!
        logits_b1 = self.dec(pn) * self.llr_scale.clamp(0.2, 5.0)
        llr_b0 = -logits_b1
        return llr_b0.view(B, H_g, W_g, self.n_bits)


def _train_step_batch(net: MorphoGlyphNet, batch_size: int, temp: float,
                      bleed: float, blur_sigma: float, shadow_min: float,
                      noise_std: float, shift_max: float):
    # Use 5x5 glyph canvas (60x60 printer px) so anisotropic 1.25x warp + 45 deg rotation stays well inside!
    glyphs = net.get_bw_glyphs(temp=temp, hard_eval=False)  # (64, 1, 12, 12)
    idx = torch.randint(0, net.n_syms, (batch_size, 5, 5))
    center_idx = idx[:, 2, 2]
    rows = [torch.cat([glyphs[idx[:, r, c]] for c in range(5)], dim=3) for r in range(5)]
    canvas_p = torch.cat(rows, dim=2)  # (B, 1, 60, 60)

    # 1. Differentiable printer ink bleed
    min_nb = 1.0 - F.max_pool2d(1.0 - canvas_p, kernel_size=3, stride=1, padding=1)
    x = (1.0 - bleed) * canvas_p + bleed * min_nb

    # 2. Optical Gaussian blur
    sig_p = blur_sigma * net.p_scale
    k = 11
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    g1d = torch.exp(-0.5 * (coords / sig_p) ** 2)
    g1d = g1d / g1d.sum()
    x = F.conv2d(x, (g1d[:, None] * g1d[None, :]).view(1, 1, k, k), padding=k // 2)

    # 3. Forward Camera Warp (random rotation 0..45 deg + anisotropic perspective/barrel stretch 0.86..1.25 + shear)
    # Exact physical center of glyph (2, 2) in 0..59 printer space is 29.5 (matches 1.75 cam offset in decoder!)
    cam_sz_w = 22
    c_prt = 29.5
    norm_fac = 2.0 / 59.0
    lin_c = torch.linspace(-(cam_sz_w - 1) * 0.5, (cam_sz_w - 1) * 0.5, cam_sz_w)
    yy_c, xx_c = torch.meshgrid(lin_c, lin_c, indexing="ij")

    ang = torch.empty(batch_size, 1, 1).uniform_(-0.6, 0.6)
    sc_y = torch.empty(batch_size, 1, 1).uniform_(0.86, 1.25)
    sc_x = torch.empty(batch_size, 1, 1).uniform_(0.86, 1.25)
    shear = torch.empty(batch_size, 1, 1).uniform_(-0.07, 0.07)
    ca, sa = torch.cos(ang), torch.sin(ang)

    # Inverse map: cam -> master printer coords
    u_m = (xx_c[None] / sc_x + shear * yy_c[None]) * ca + (yy_c[None] / sc_y) * sa
    v_m = -(xx_c[None] / sc_x + shear * yy_c[None]) * sa + (yy_c[None] / sc_y) * ca
    xm_n = (c_prt + u_m * net.p_scale) * norm_fac - 1.0
    ym_n = (c_prt + v_m * net.p_scale) * norm_fac - 1.0
    cam = F.grid_sample(x, torch.stack([xm_n, ym_n], dim=-1), mode="bilinear", padding_mode="border", align_corners=True)

    # 4. Deep shadow (weighted toward harsh 0.18-0.38 shadows!) + sharp diagonal step shadow + noise + STE uint8
    # Sample 55% dark shadow [0.18..0.36] and 45% mid-bright [0.36..0.95]
    is_dark = (torch.rand(batch_size, 1, 1, 1) < 0.55)
    dark_i = torch.empty(batch_size, 1, 1, 1).uniform_(shadow_min, 0.36)
    bright_i = torch.empty(batch_size, 1, 1, 1).uniform_(0.36, 0.95)
    illum = torch.where(is_dark, dark_i, bright_i)

    # Occasional sharp diagonal step shadow edge crossing right across the patch (matching phone_channel_sim!)
    has_step = (torch.rand(batch_size, 1, 1, 1) < 0.30).float()
    step_ang = torch.empty(batch_size, 1, 1).uniform_(0.0, 6.28)
    step_off = torch.empty(batch_size, 1, 1).uniform_(-4.0, 4.0)
    proj = xx_c[None] * torch.cos(step_ang) + yy_c[None] * torch.sin(step_ang)
    step_mask = torch.where(proj > step_off, 0.48, 1.0)[:, None, :, :]
    step_mul = 1.0 - has_step + has_step * step_mask

    grad = 1.0 - 0.18 * torch.linspace(0.0, 1.0, cam_sz_w)[None, None, None, :]
    cam = (0.06 + illum * step_mul * grad * cam + noise_std * torch.randn_like(cam)).clamp(0.0, 1.0)
    cam_q = torch.round(cam * 255.0) / 255.0
    cam = cam + (cam_q - cam).detach()

    # 5. Backward Rectify (matches MorphoDecoder order=3 cubic rectification + ±0.14 px corner jitter!)
    win = net.win  # 10
    lin_r = torch.linspace(-(win - 1) * 0.5, (win - 1) * 0.5, win)
    yr, xr = torch.meshgrid(lin_r, lin_r, indexing="ij")
    sy = torch.empty(batch_size, 1, 1).uniform_(-shift_max, shift_max)
    sx = torch.empty(batch_size, 1, 1).uniform_(-shift_max, shift_max)
    xr_s = xr[None] + sx
    yr_s = yr[None] + sy
    u_p = (xr_s * ca - yr_s * sa)
    v_p = (xr_s * sa + yr_s * ca)
    xc_t = sc_x * (u_p - shear * (v_p * sc_y))
    yc_t = sc_y * v_p
    xc_n = xc_t * (2.0 / (cam_sz_w - 1.0))
    yc_n = yc_t * (2.0 / (cam_sz_w - 1.0))
    rect = F.grid_sample(cam, torch.stack([xc_n, yc_n], dim=-1), mode="bicubic", padding_mode="border", align_corners=True).clamp(0.0, 1.0)

    mu = rect.mean(dim=(2, 3), keepdim=True)
    sd = rect.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    cn = (rect - mu) / sd
    logits_b1 = net.dec(cn) * net.llr_scale.clamp(0.2, 5.0)
    target = ((center_idx[:, None] >> torch.arange(net.n_bits)[None, :]) & 1).float()
    return logits_b1, target


def train_or_load_morpho_net(weights_path: Path, steps: int = 1200, force_retrain: bool = False) -> MorphoGlyphNet:
    torch.set_num_threads(10)
    net = MorphoGlyphNet(n_bits=4, cam_sz=6, p_scale=2)
    if weights_path.exists() and not force_retrain:
        net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        net.eval()
        return net

    print(f"Training MorphoGlyphNet (16 neural B&W glyphs x PatchCNN w/ full warp+shadow) for {steps} steps...", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    t0 = time.time()
    for step in range(steps):
        temp = 1.0 + 4.5 * (step / steps)
        sig = float(torch.empty(1).uniform_(0.95, 1.38).item())
        bleed = float(torch.empty(1).uniform_(0.20, 0.40).item())
        logits_b1, target = _train_step_batch(
            net, batch_size=96, temp=temp, bleed=bleed, blur_sigma=sig,
            shadow_min=0.18, noise_std=0.025, shift_max=0.14,
        )
        bce = F.binary_cross_entropy_with_logits(logits_b1, target)
        probs = torch.sigmoid(net.glyph_logits)
        tv = torch.mean(torch.abs(probs[:, :, 1:, :] - probs[:, :, :-1, :])) + \
             torch.mean(torch.abs(probs[:, :, :, 1:] - probs[:, :, :, :-1]))
        dc = (probs.mean() - 0.5) ** 2
        loss = bce + 0.06 * tv + 0.3 * dc
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()

    net.eval()
    with torch.no_grad():
        bers = []
        for _ in range(16):
            logits_b1, target = _train_step_batch(
                net, batch_size=128, temp=100.0, bleed=0.35, blur_sigma=1.25,
                shadow_min=0.19, noise_std=0.025, shift_max=0.10,
            )
            # Evaluate strictly hard glyphs by temporarily rounding logits
            bers.append(((logits_b1 > 0).float() != target).float().mean().item())
        g_hard = net.get_bw_glyphs(hard_eval=True)
        print(f"Trained MorphoGlyphNet in {time.time()-t0:.1f}s | Full-Warp+Shadow Eval BER={np.mean(bers):.4f} | white={g_hard.mean().item():.3f}", flush=True)

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), weights_path)
    return net
