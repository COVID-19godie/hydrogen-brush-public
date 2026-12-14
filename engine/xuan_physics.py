"""Xuan paper (Raw Xuan / Sized Xuan) fiber physics & multi-phase fluid ink diffusion.

Implements a lightweight porous-media fluid simulation inspired by Chu & Tai (MoXi):
- Tracks Water saturation W(x, y) and Carbon Pigment concentration P(x, y) separately.
- Raw Xuan (生宣 / raw_xuan): high porosity & anisotropic fiber capillarity -> rapid
  water-ahead-of-pigment separation, organic feathered ink halos, and natural blooming.
- Sized Xuan (熟宣 / sized_xuan): alum-sized barrier -> minimal lateral bleed, crisp
  stroke containment, and evaporative backrun / coffee-ring edge-darkening.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class XuanPaperParams:
    name: str
    porosity: float        # 0..1: how easily liquid enters paper pores
    capillarity: float     # 0..1: lateral water wicking speed
    fiber_anisotropy: float  # 0..1: directional fiber guidance
    pigment_mobility: float  # 0..1: how easily carbon particles advect with water
    evap_rate: float       # 0..1: evaporation / backrun strength
    edge_dark: float       # 0..1: coffee-ring / water-mark rim darkening
    default_steps: int


XUAN_PRESETS: dict[str, XuanPaperParams] = {
    "raw_xuan": XuanPaperParams(
        name="raw_xuan",
        porosity=0.92,
        capillarity=0.90,
        fiber_anisotropy=0.65,
        pigment_mobility=0.52,
        evap_rate=0.08,
        edge_dark=0.10,
        default_steps=22,
    ),
    "semi_sized_xuan": XuanPaperParams(
        name="semi_sized_xuan",
        porosity=0.52,
        capillarity=0.48,
        fiber_anisotropy=0.40,
        pigment_mobility=0.58,
        evap_rate=0.22,
        edge_dark=0.24,
        default_steps=12,
    ),
    "sized_xuan": XuanPaperParams(
        name="sized_xuan",
        porosity=0.14,
        capillarity=0.10,
        fiber_anisotropy=0.15,
        pigment_mobility=0.68,
        evap_rate=0.48,
        edge_dark=0.45,
        default_steps=6,
    ),
}


def get_xuan_params(paper_type: str | None) -> XuanPaperParams:
    if paper_type and paper_type in XUAN_PRESETS:
        return XUAN_PRESETS[paper_type]
    return XUAN_PRESETS["raw_xuan"]


def build_xuan_paper_maps(
    h: int,
    w: int,
    paper_type: str = "raw_xuan",
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Generate procedural Xuan paper maps:
    - grain: float32 (H, W, 1) in [-1, 1] for surface tooth / bamboo-screen texture
    - permeability: float32 (H, W) in [0.1, 1.0] controlling capillary flow
    - fiber_dx, fiber_dy: float32 (H, W) anisotropic capillary direction bias
    """
    rng = np.random.default_rng(seed)
    params = get_xuan_params(paper_type)

    # 1. Bamboo-screen laid lines (帘纹) subtle horizontal + vertical chain lines
    yy = np.linspace(0, h, h, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0, w, w, endpoint=False, dtype=np.float32)[None, :]
    laid_h = np.sin(2.0 * np.pi * yy / max(4.0, h / 110.0)) * 0.06
    chain_v = np.sin(2.0 * np.pi * xx / max(16.0, w / 22.0)) * 0.03
    screen = laid_h + chain_v

    # 2. Fine multi-orientation micro-fibers (檀皮/沙田稻草细短纤维，避免粗布网纹)
    fiber_base = np.zeros((h, w), dtype=np.float32)
    for ksize, angle_deg, weight in [(7, 12, 0.22), (7, -41, 0.20), (5, 68, 0.18), (5, -78, 0.16), (9, 3, 0.14)]:
        noise = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0 / float(ksize)
        rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        ksum = float(kernel.sum())
        if ksum > 1e-6:
            kernel /= ksum
        streak = cv2.filter2D(noise, -1, kernel)
        streak /= max(1e-5, float(streak.std()))
        fiber_base += streak * weight
    fiber_base = cv2.GaussianBlur(fiber_base, (3, 3), sigmaX=0.75)

    # 3. Soft organic cloud & micro-dimple noise
    coarse = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), (0, 0), sigmaX=3.5)
    coarse /= max(1e-5, float(coarse.std()))
    mid_grain = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32), (0, 0), sigmaX=1.1)
    mid_grain /= max(1e-5, float(mid_grain.std()))
    fine = rng.normal(0.0, 0.22, size=(h, w)).astype(np.float32)

    raw_tooth = 0.24 * fiber_base + 0.36 * coarse + 0.24 * mid_grain + 0.08 * screen + 0.08 * fine
    tooth_scale = 0.55 if paper_type == "raw_xuan" else (0.38 if paper_type == "semi_sized_xuan" else 0.22)
    grain = (np.clip(raw_tooth * tooth_scale, -1.0, 1.0))[..., None].astype(np.float32)

    # Permeability map: higher in porous raw_xuan, tightly damped in alum-sized sized_xuan
    perm_raw = 0.5 + 0.28 * np.tanh(fiber_base * 0.8 + coarse * 0.4)
    permeability = np.clip(perm_raw * (0.35 + 0.65 * params.porosity), 0.05, 1.0).astype(np.float32)

    # Anisotropic directional gradient from fiber field
    gx = cv2.Sobel(fiber_base, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fiber_base, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.maximum(np.hypot(gx, gy), 1e-5)
    fiber_dx = (gx / mag) * params.fiber_anisotropy
    fiber_dy = (gy / mag) * params.fiber_anisotropy

    return {
        "grain": grain,
        "permeability": permeability,
        "fiber_dx": fiber_dx.astype(np.float32),
        "fiber_dy": fiber_dy.astype(np.float32),
    }


def simulate_xuan_ink_diffusion(
    pigment_init: np.ndarray,
    water_init: np.ndarray,
    paper_type: str = "raw_xuan",
    paper_maps: dict[str, np.ndarray] | None = None,
    steps: int | None = None,
    selection_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run multi-phase porous-media fluid simulation for Chinese ink on Xuan paper.

    Args:
        pigment_init: float32 (H, W) in [0, 1] initial carbon ink concentration.
        water_init: float32 (H, W) in [0, 1] initial water load (can exceed pigment for wet halos).
        paper_type: 'raw_xuan' (生宣) or 'sized_xuan' (熟宣).
        paper_maps: optional precomputed maps from `build_xuan_paper_maps`.
        steps: number of PDE diffusion iterations (defaults to preset's default_steps).
        selection_mask: optional float32 (H, W) or (H, W, 1) containment mask.

    Returns:
        dict with:
        - pigment: float32 (H, W) final carbon deposit in [0, 1]
        - water: float32 (H, W) residual water halo in [0, 1]
        - effective_alpha: float32 (H, W) combined optical ink density in [0, 1]
        - halo_ratio: float metric measuring water-ahead-of-pigment spread
    """
    h, w = pigment_init.shape[:2]
    params = get_xuan_params(paper_type)
    if paper_maps is None:
        paper_maps = build_xuan_paper_maps(h, w, paper_type=params.name)

    perm = paper_maps["permeability"]
    fdx = paper_maps["fiber_dx"]
    fdy = paper_maps["fiber_dy"]
    grain = paper_maps["grain"][:, :, 0] if paper_maps["grain"].ndim == 3 else paper_maps["grain"]

    sel = None
    if selection_mask is not None:
        sel = selection_mask[:, :, 0] if selection_mask.ndim == 3 else selection_mask
        sel = np.clip(sel.astype(np.float32), 0.0, 1.0)

    n_steps = int(steps) if steps is not None else params.default_steps
    W = np.clip(water_init.astype(np.float32), 0.0, 1.0).copy()
    P = np.clip(pigment_init.astype(np.float32), 0.0, 1.0).copy()
    P_deposited = np.zeros_like(P)

    # Capillary diffusion kernel modulated by paper porosity
    dt_w = 0.52 * params.capillarity
    dt_p = 0.34 * params.capillarity * params.pigment_mobility
    w_ksize = (9, 9) if params.name == "raw_xuan" else (3, 3)
    w_sigma = 2.2 if params.name == "raw_xuan" else 0.75

    for _ in range(max(1, n_steps)):
        # Water wicks into adjacent pores modulated by permeability & fiber anisotropy
        W_lap = cv2.GaussianBlur(W, w_ksize, sigmaX=w_sigma) - W
        # Directional fiber bias via shifted gradients
        wx_shift = np.roll(W, 1, axis=1) - np.roll(W, -1, axis=1)
        wy_shift = np.roll(W, 1, axis=0) - np.roll(W, -1, axis=0)
        aniso_flow = 0.14 * params.capillarity * (fdx * wx_shift + fdy * wy_shift)

        W_next = np.clip(W + dt_w * (0.4 + 0.6 * perm) * W_lap + aniso_flow, 0.0, 1.0)
        # Water cannot easily cross dry alum barrier in sized_xuan
        if params.name == "sized_xuan":
            W_next = np.where(W_next < 0.03, W_next * 0.5, W_next)

        # Pigment advects & diffuses only where water is sufficiently active
        wet_gate = np.clip((W_next - 0.06) * 2.2, 0.0, 1.0)
        P_lap = cv2.GaussianBlur(P, (3, 3), sigmaX=0.85) - P
        P_mobile = P * wet_gate
        P_next = np.clip(P + dt_p * perm * wet_gate * P_lap, 0.0, 1.0)

        # Carbon particles settle into paper fiber tooth (faster in raw_xuan)
        settle_rate = (0.14 if params.name == "raw_xuan" else 0.08) * (1.0 + 0.35 * np.maximum(grain, 0.0))
        settled = P_mobile * settle_rate
        P_deposited = np.clip(P_deposited + settled * 0.65, 0.0, 1.0)

        # Evaporative backrun: on sized_xuan, water pulls remaining mobile pigment toward wet boundary
        if params.evap_rate > 0.2:
            W_blur = cv2.GaussianBlur(W_next, (5, 5), sigmaX=1.4)
            rim = np.clip((W_next - W_blur) * 3.0, 0.0, 1.0)
            P_next = np.clip(P_next * (1.0 + rim * params.edge_dark * 0.22), 0.0, 1.0)

        W = np.clip(W_next * (1.0 - params.evap_rate * 0.08), 0.0, 1.0)
        P = P_next
        if sel is not None:
            W *= sel
            P *= sel
            P_deposited *= sel

    # Combine settled carbon + residual pigment + faint water-stain halo (墨分五色外圈淡墨)
    final_pigment = np.clip(np.maximum(P, P_deposited) + 0.15 * P_deposited, 0.0, 1.0)
    # Water halo carries trace fine carbon (水墨分离外晕) in raw_xuan
    halo_carry = 0.24 if params.name == "raw_xuan" else 0.06
    effective_alpha = np.clip(np.maximum(final_pigment, W * halo_carry), 0.0, 1.0)

    # Fiber tooth modulation on final ink deposit
    tooth_mod = 1.0 + grain * (0.22 if params.name == "raw_xuan" else 0.08)
    effective_alpha = np.clip(effective_alpha * tooth_mod, 0.0, 1.0)
    if sel is not None:
        effective_alpha *= sel

    pigment_area = float(np.count_nonzero(final_pigment > 0.08))
    halo_area = float(np.count_nonzero(effective_alpha > 0.03))
    halo_ratio = round(halo_area / max(1.0, pigment_area), 3)

    return {
        "pigment": final_pigment.astype(np.float32),
        "water": W.astype(np.float32),
        "effective_alpha": effective_alpha.astype(np.float32),
        "halo_ratio": halo_ratio,
        "paper_type": params.name,
    }


def _gaussian_kernel_2d(ksize: int, sigma: float, device: "torch.device") -> "torch.Tensor":
    import torch
    ax = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2.0
    g1d = torch.exp(-0.5 * (ax / max(0.25, sigma)) ** 2)
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, ksize, ksize)


class XuanFluidState:
    """Persistent GPU (MPS/CPU) porous-media state for real-time Xuan paper ink coupling.

    Tracks:
    - Fiber maps: grain, permeability, anisotropic fiber_dx / fiber_dy
    - Water field W(x, y) in [0, 1]
    - Mobile pigment P_mob(x, y) & rgb_mob(x, y, 3)
    - Deposited/fixed pigment P_dep(x, y) & rgb_dep(x, y, 3)
    """

    def __init__(
        self,
        h: int,
        w: int,
        paper_type: str = "raw_xuan",
        paper_maps: dict[str, np.ndarray] | None = None,
    ) -> None:
        import torch

        self.h = int(h)
        self.w = int(w)
        self.paper_type = paper_type if paper_type in XUAN_PRESETS else "raw_xuan"
        self.params = get_xuan_params(self.paper_type)
        if paper_maps is None:
            paper_maps = build_xuan_paper_maps(self.h, self.w, paper_type=self.paper_type)

        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        def _t2d(arr: np.ndarray) -> torch.Tensor:
            a2 = arr[:, :, 0] if arr.ndim == 3 else arr
            return torch.from_numpy(np.ascontiguousarray(a2, dtype=np.float32)).to(self.device).view(1, 1, self.h, self.w)

        self.perm = _t2d(paper_maps["permeability"])
        self.fdx = _t2d(paper_maps["fiber_dx"])
        self.fdy = _t2d(paper_maps["fiber_dy"])
        self.grain = _t2d(paper_maps["grain"])

        self.W = torch.zeros((1, 1, self.h, self.w), dtype=torch.float32, device=self.device)
        self.P_mob = torch.zeros_like(self.W)
        self.P_dep = torch.zeros_like(self.W)
        self.rgb_mob = torch.zeros((1, 3, self.h, self.w), dtype=torch.float32, device=self.device)
        self.rgb_dep = torch.zeros((1, 3, self.h, self.w), dtype=torch.float32, device=self.device)

        if self.paper_type == "raw_xuan":
            self._kw = _gaussian_kernel_2d(9, 2.2, self.device)
            self._pad_w = 4
            self._kp = _gaussian_kernel_2d(5, 1.35, self.device)
            self._pad_p = 2
        elif self.paper_type == "semi_sized_xuan":
            self._kw = _gaussian_kernel_2d(5, 1.35, self.device)
            self._pad_w = 2
            self._kp = _gaussian_kernel_2d(3, 0.95, self.device)
            self._pad_p = 1
        else:
            self._kw = _gaussian_kernel_2d(3, 0.75, self.device)
            self._pad_w = 1
            self._kp = _gaussian_kernel_2d(3, 0.55, self.device)
            self._pad_p = 1

    def _blur_w(self, x: "torch.Tensor") -> "torch.Tensor":
        import torch.nn.functional as F
        return F.conv2d(x, self._kw, padding=self._pad_w)

    def _blur_p(self, x: "torch.Tensor") -> "torch.Tensor":
        import torch.nn.functional as F
        return F.conv2d(x, self._kp, padding=self._pad_p)

    def state_summary(self) -> dict[str, float]:
        import torch
        with torch.no_grad():
            mean_w = float(self.W.mean().item())
            absorb = torch.clamp(self.perm - 0.35 * self.P_dep - 0.45 * self.W, 0.05, 1.0)
            return {
                "paper_type": self.paper_type,
                "mean_water": round(mean_w, 5),
                "dryness": round(max(0.0, 1.0 - min(1.0, mean_w * 4.0)), 4),
                "mean_absorbency": round(float(absorb.mean().item()), 4),
                "deposited_area": int((self.P_dep > 0.05).sum().item()),
                "mobile_area": int((self.P_mob > 0.05).sum().item()),
            }

    def deposit_and_step(
        self,
        pigment_np: np.ndarray,
        water_np: np.ndarray,
        rgb_np: np.ndarray,
        steps: int | None = None,
    ) -> None:
        """Deposit a stroke's (pigment, water, rgb) and run real-time coupled fluid steps."""
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            p_new = torch.from_numpy(np.ascontiguousarray(pigment_np, dtype=np.float32)).to(self.device).view(1, 1, self.h, self.w)
            w_new = torch.from_numpy(np.ascontiguousarray(water_np, dtype=np.float32)).to(self.device).view(1, 1, self.h, self.w)
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_np.transpose(2, 0, 1), dtype=np.float32)).to(self.device).view(1, 3, self.h, self.w)

            # Local remaining absorbency decreases as paper saturates (enables natural 积墨)
            absorb = torch.clamp(self.perm - 0.35 * self.P_dep - 0.30 * self.W, 0.08, 1.0)

            # 水破墨 (Water breaks ink): incoming water with low pigment pushes & dilutes existing mobile ink
            pure_water_mask = torch.clamp((w_new - p_new * 1.4) * 1.5, 0.0, 1.0)
            if float(pure_water_mask.max().item()) > 0.02:
                dilute = 1.0 - 0.45 * pure_water_mask
                self.P_mob = self.P_mob * dilute

            # Blend incoming mobile pigment color with existing mobile pigment color
            p_tot = self.P_mob + p_new + 1e-6
            w_old = self.P_mob / p_tot
            w_in = p_new / p_tot
            self.rgb_mob = torch.clamp(self.rgb_mob * w_old + rgb_t * w_in, 0.0, 1.0)

            self.P_mob = torch.clamp(self.P_mob + p_new * (0.65 + 0.35 * absorb), 0.0, 1.0)
            self.W = torch.clamp(torch.maximum(self.W, w_new) + 0.25 * torch.minimum(self.W, w_new), 0.0, 1.0)

            n_steps = int(steps) if steps is not None else max(4, self.params.default_steps // 2)
            dt_w = 0.50 * self.params.capillarity
            dt_p = 0.34 * self.params.capillarity * self.params.pigment_mobility

            for _ in range(n_steps):
                # Capillary water diffusion modulated by permeability & fiber anisotropy
                w_lap = self._blur_w(self.W) - self.W
                wx_shift = torch.roll(self.W, 1, dims=3) - torch.roll(self.W, -1, dims=3)
                wy_shift = torch.roll(self.W, 1, dims=2) - torch.roll(self.W, -1, dims=2)
                aniso = 0.14 * self.params.capillarity * (self.fdx * wx_shift + self.fdy * wy_shift)
                w_next = torch.clamp(self.W + dt_w * (0.35 + 0.65 * absorb) * w_lap + aniso, 0.0, 1.0)
                if self.paper_type == "sized_xuan":
                    w_next = torch.where(w_next < 0.03, w_next * 0.5, w_next)

                # Pigment advects & diffuses only in wet zones (墨破水 / 湿上加湿)
                wet_gate = torch.clamp((w_next - 0.06) * 2.2, 0.0, 1.0)
                p_lap = self._blur_p(self.P_mob) - self.P_mob
                p_next = torch.clamp(self.P_mob + dt_p * absorb * wet_gate * p_lap, 0.0, 1.0)
                # Advect mobile RGB smoothly along wet diffusion
                rgb_blur = F.conv2d(self.rgb_mob, self._kp.expand(3, 1, -1, -1), padding=self._pad_p, groups=3)
                self.rgb_mob = self.rgb_mob * (1.0 - 0.35 * wet_gate) + rgb_blur * (0.35 * wet_gate)

                # Settle carbon pigment into paper fibers (干上叠墨 stays crisp when wet_gate is low)
                settle_base = 0.14 if self.paper_type == "raw_xuan" else (0.11 if self.paper_type == "semi_sized_xuan" else 0.08)
                settle_rate = settle_base * (1.0 + 0.35 * torch.clamp(self.grain, 0.0, 1.0)) * (1.0 - 0.55 * wet_gate + 0.55)
                settled = p_next * settle_rate
                p_next = torch.clamp(p_next - settled * 0.45, 0.0, 1.0)

                # Kubelka-Munk-like optical layering onto deposited pigment
                dep_tot = self.P_dep + settled + 1e-6
                self.rgb_dep = torch.clamp(
                    (self.rgb_dep * self.P_dep + self.rgb_mob * settled) / dep_tot, 0.0, 1.0
                )
                self.P_dep = torch.clamp(self.P_dep + settled * 0.72 * (1.0 - 0.25 * self.P_dep), 0.0, 1.0)

                # Evaporative backrun rim-darkening on sized / semi-sized Xuan
                if self.params.evap_rate > 0.18:
                    w_blur = self._blur_w(w_next)
                    rim = torch.clamp((w_next - w_blur) * 2.0, 0.0, 1.0)
                    p_next = torch.clamp(p_next * (1.0 + rim * self.params.edge_dark * 0.08), 0.0, 1.0)

                self.W = torch.clamp(w_next * (1.0 - self.params.evap_rate * 0.04), 0.0, 1.0)
                self.P_mob = p_next

    def dry(self, seconds: float = 30.0) -> dict[str, float]:
        """Advance physical evaporation and settle mobile pigment into paper fibers."""
        import torch
        sec = max(0.0, float(seconds))
        if sec <= 0.0:
            return self.state_summary()
        with torch.no_grad():
            decay = float(np.exp(-sec * (0.04 + 0.08 * self.params.evap_rate)))
            w_prev = self.W
            self.W = torch.clamp(self.W * decay, 0.0, 1.0)
            # Mobile pigment settles as water evaporates (leaving crisp dry layer for 干上叠墨)
            settle_frac = 1.0 - decay
            settled = self.P_mob * settle_frac
            if self.params.edge_dark > 0.15 and float(w_prev.max().item()) > 0.02:
                rim = torch.clamp((w_prev - self._blur_w(w_prev)) * 3.0, 0.0, 1.0)
                settled = torch.clamp(settled * (1.0 + rim * self.params.edge_dark * 0.25), 0.0, 1.0)
            dep_tot = self.P_dep + settled + 1e-6
            self.rgb_dep = torch.clamp(
                (self.rgb_dep * self.P_dep + self.rgb_mob * settled) / dep_tot, 0.0, 1.0
            )
            self.P_dep = torch.clamp(self.P_dep + settled * 0.85, 0.0, 1.0)
            self.P_mob = torch.clamp(self.P_mob * decay, 0.0, 1.0)
        return self.state_summary()

    def to_rgba8(self) -> np.ndarray:
        """Composite deposited + mobile ink + water-halo onto RGBA8 using Kubelka-Munk optical weights."""
        import torch
        with torch.no_grad():
            halo_carry = 0.30 if self.paper_type == "raw_xuan" else (0.16 if self.paper_type == "semi_sized_xuan" else 0.05)
            eff_p = torch.clamp(torch.maximum(self.P_dep, self.P_mob) + 0.22 * self.P_dep * self.P_mob, 0.0, 1.0)
            eff_a = torch.clamp(torch.maximum(eff_p, self.W * halo_carry), 0.0, 1.0)
            tooth_scale = 0.055 if self.paper_type == "raw_xuan" else (0.038 if self.paper_type == "semi_sized_xuan" else 0.02)
            dry_tooth = tooth_scale * (1.0 - torch.clamp(self.W * 1.6, 0.0, 0.85))
            eff_a = torch.clamp(eff_a * (1.0 + self.grain * dry_tooth), 0.0, 1.0)

            tot = self.P_dep + self.P_mob + 1e-6
            comb_rgb = (self.rgb_dep * self.P_dep + self.rgb_mob * self.P_mob) / tot
            # Where only water halo exists, inherit blurred pigment color so colored strokes never get gray outlines
            import torch.nn.functional as F
            rgb_halo = F.conv2d(comb_rgb * (self.P_dep + self.P_mob).clamp(0.0, 1.0), self._kp.expand(3, 1, -1, -1), padding=self._pad_p, groups=3)
            w_halo = F.conv2d((self.P_dep + self.P_mob).clamp(0.0, 1.0), self._kp, padding=self._pad_p) + 1e-6
            halo_rgb = torch.clamp(rgb_halo / w_halo, 0.0, 1.0)
            only_w = (self.P_dep + self.P_mob) < 5e-3
            comb_rgb = torch.where(only_w.expand_as(comb_rgb), halo_rgb, comb_rgb)

            rgba = torch.empty((4, self.h, self.w), dtype=torch.float32, device=self.device)
            rgba[:3] = torch.clamp(comb_rgb * 255.0, 0.0, 255.0)
            rgba[3] = torch.clamp(eff_a * 255.0, 0.0, 255.0)
            out = rgba.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            return out

