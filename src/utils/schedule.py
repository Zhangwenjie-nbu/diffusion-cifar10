# src/utils/schedule.py

import math
import torch
import torch.nn as nn


def cosine_beta_schedule(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine beta schedule（适用于 latent），对应 Improved DDPM / Stable Diffusion 里用的那条曲线。
    返回形状 [T] 的 betas。
    """
    steps = num_timesteps + 1
    x = torch.linspace(0, num_timesteps, steps)
    alphas_cumprod = torch.cos(
        ((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5
    ) ** 2
    # 归一到 alpha_bar_0 = 1
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    alphas_cumprod_next = alphas_cumprod[1:]
    alphas_cumprod_prev = alphas_cumprod[:-1]
    alphas = alphas_cumprod_next / alphas_cumprod_prev
    betas = 1.0 - alphas

    betas = torch.clamp(betas, min=1e-8, max=0.999)
    return betas


def extract(a: torch.Tensor, t: torch.Tensor, x_shape):
    """
    从 [T] 的 buffer 中按 batch 的 t 索引出 [B, 1, 1, 1] 形状，用于广播。
    """
    # a: [T], t: [B]
    out = a.gather(-1, t)  # [B]
    return out.view(-1, 1, 1, 1).expand(x_shape)


class DiffusionSchedule(nn.Module):
    """
    统一管理扩散相关的所有缓冲区（betas, alphas_cumprod 等），
    并提供 q_sample / 采样所需的系数。
    """

    def __init__(
        self,
        num_timesteps: int,
        beta_schedule: str = "cosine",
        latent_scale: float = 0.18215,
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.latent_scale = latent_scale

        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(num_timesteps)
        elif beta_schedule == "linear_small":
            beta_start = 1e-5
            beta_end = 5e-3
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)  # ᾱ_t
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1), alphas_cumprod[:-1]],
            dim=0,
        )  # ᾱ_{t-1}

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod",
            torch.sqrt(1.0 / alphas_cumprod - 1.0),
        )

        # q(x_{t-1}|x_t, x_0) 的后验参数（DDPM 公式里的那一坨）
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas)
            / (1.0 - alphas_cumprod),
        )

    def to(self, device):
        """
        方便你在构造 main 的时候 schedule.to(device)。
        """
        return super().to(device)




def q_sample(schedule: DiffusionSchedule,
             x_start: torch.Tensor,
             t: torch.Tensor,
             noise: torch.Tensor | None = None):
    """
    标准前向加噪：x0 -> xt
    x_start: [B, C, H, W]  (在 latent 版本里就是 z0_scaled)
    t      : [B]  每个样本自己的时间步
    noise  : 不传则自动从 N(0,I) 采一份

    公式：
        x_t = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε
    """
    if noise is None:
        noise = torch.randn_like(x_start)

    sqrt_alphas_cumprod_t = extract(
        schedule.sqrt_alphas_cumprod, t, x_start.shape
    )
    sqrt_one_minus_alphas_cumprod_t = extract(
        schedule.sqrt_one_minus_alphas_cumprod, t, x_start.shape
    )

    x_t = sqrt_alphas_cumprod_t * x_start \
        + sqrt_one_minus_alphas_cumprod_t * noise
    return x_t, noise
