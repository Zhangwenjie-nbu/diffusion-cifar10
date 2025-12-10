# src/utils/schedule_ref.py

import torch
import torch.nn as nn


def make_beta_schedule(
    num_timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    标准 DDPM 论文里的线性 beta schedule：
        beta_t 从 beta_start 线性增加到 beta_end, t=1...T

    返回：
        betas: [T]，float32，放在指定 device 上
    """
    betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
    return betas.to(device)


class DiffusionScheduleRef(nn.Module):
    """
    参考实现：标准 DDPM beta schedule + 一系列常用 buffer。
    所有 buffer 用 register_buffer 注册，.to(device) 才会生效。
    """

    def __init__(
        self,
        num_timesteps: int,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: torch.device | str = "cpu",
    ):
        super().__init__()

        betas = make_beta_schedule(num_timesteps, beta_start, beta_end, device)

        alphas = 1.0 - betas                          # [T]
        alphas_cumprod = torch.cumprod(alphas, dim=0) # [T]
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=device), alphas_cumprod[:-1]],
            dim=0,
        )  # [T], ᾱ_{t-1}, ᾱ_0 = 1

        self.num_timesteps = num_timesteps

        # 注册 buffer，确保 .to(device) 时一起迁移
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

        # 用于后验分布 q(x_{t-1}|x_t,x_0) 的 variance
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        # clip 是为了数值稳定，防止 log(0)
        self.register_buffer(
            "posterior_variance",
            posterior_variance,
        )
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )

        # 对应于论文本里的 \tilde{\mu}_t 的各个系数预先展开
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def forward(self, *args, **kwargs):
        # 这个类本身不做 forward，仅作为 schedule 容器
        raise NotImplementedError


def q_sample_ref(schedule: DiffusionScheduleRef, z0: torch.Tensor, t: torch.Tensor):
    """
    标准公式：
        z_t = sqrt(alpha_bar_t) * z0 + sqrt(1 - alpha_bar_t) * eps

    schedule:
        DiffusionScheduleRef 实例
    z0: [B, C, H, W]
    t:  [B] int64
    """
    B = z0.shape[0]

    eps = torch.randn_like(z0)

    sqrt_alpha_bar_t = schedule.sqrt_alphas_cumprod[t].view(B, 1, 1, 1)
    sqrt_one_minus_alpha_bar_t = schedule.sqrt_one_minus_alphas_cumprod[t].view(B, 1, 1, 1)

    z_t = sqrt_alpha_bar_t * z0 + sqrt_one_minus_alpha_bar_t * eps
    return z_t, eps
