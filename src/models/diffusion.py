# src/models/diffusion.py

from typing import Tuple

import torch

from utils.schedule import DiffusionSchedule, extract


# def extract(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
#     """
#     从长度为 T 的 1D Tensor a 中，根据时间步索引 t（长度为 B），
#     取出对应的 a_t，并 reshape / broadcast 成 [B, 1, 1, 1, ...] 形状，
#     以便与 x 做逐元素相乘。

#     参数：
#         a: 形状为 [T] 的 1D Tensor，例如 sqrt_alphas_cumprod。
#         t: 形状为 [B] 的 LongTensor，包含每个样本对应的时间步索引 [0, T-1]。
#         x_shape: 目标张量的形状（通常是 x 的形状），例如 [B, C, H, W]。

#     返回：
#         out: 形状为 [B, 1, 1, 1, ...] 的 Tensor，可以通过广播机制与 x 相乘。
#     """
#     # 1. 先用 gather 从 a 中取出 a_t，得到形状 [B]
#     #    注意要确保 t 的 dtype 是 Long（整型）
#     out = a.gather(dim=0, index=t)

#     # 2. 将 [B] reshape 为 [B, 1, 1, 1, ...]，
#     #    这里 len(x_shape) - 1 是除了 batch 维之外的维度数
#     reshape_dims = [x_shape[0]] + [1] * (len(x_shape) - 1)
#     out = out.reshape(*reshape_dims)

#     return out


def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise=None):
    """
    前向扩散：x0 -> xt
    x_start: [B, C, H, W]  (latent 版里就是 z0)
    t      : [B]，每个样本自己的时间步
    noise  : 如果不传就从 N(0, I) 采一份

    公式：x_t = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε
    """
    if noise is None:
        noise = torch.randn_like(x_start)

    sqrt_alphas_cumprod_t = extract(
        self.sqrt_alphas_cumprod, t, x_start.shape
    )
    sqrt_one_minus_alphas_cumprod_t = extract(
        self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
    )

    return (
        sqrt_alphas_cumprod_t * x_start
        + sqrt_one_minus_alphas_cumprod_t * noise
    ), noise




def predict_x0_from_eps(
    schedule: DiffusionSchedule,
    x_t: torch.Tensor,
    t: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    """
    根据噪声预测 eps_hat，反推当前时间步对应的 x0 估计：

        x0_hat = 1/sqrt(alpha_bar_t) * x_t - sqrt(1/alpha_bar_t - 1) * eps

    这里利用了我们在 schedule 中预计算好的：
        sqrt_recip_alphas_cumprod = 1 / sqrt(alpha_bar_t)
        sqrt_recipm1_alphas_cumprod = sqrt(1/alpha_bar_t - 1)

    参数：
        schedule: DiffusionSchedule 实例
        x_t     : [B, C, H, W]，当前时刻的样本
        t       : [B]，时间步索引
        eps     : [B, C, H, W]，U-Net 预测的噪声 eps_hat

    返回：
        x0_hat  : [B, C, H, W]，估计的“干净样本”
    """
    sqrt_recip_alpha_bar_t = extract(
        schedule.sqrt_recip_alphas_cumprod, t, x_t.shape
    )
    sqrt_recipm1_alpha_bar_t = extract(
        schedule.sqrt_recipm1_alphas_cumprod, t, x_t.shape
    )

    x0_hat = sqrt_recip_alpha_bar_t * x_t - sqrt_recipm1_alpha_bar_t * eps
    return x0_hat


def p_mean_variance(
    schedule: DiffusionSchedule,
    x_t: torch.Tensor,
    t: torch.Tensor,
    eps_pred: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    给定当前 x_t 和模型预测的噪声 eps_pred，计算：

        - 模型估计的 x0_hat
        - q(x_{t-1} | x_t, x0_hat) 的均值 model_mean
        - posterior_variance / log_variance

    参数：
        schedule: DiffusionSchedule
        x_t     : [B, C, H, W]
        t       : [B]
        eps_pred: [B, C, H, W]

    返回：
        model_mean : [B, C, H, W]
        model_var  : [B, 1, 1, 1]
        model_log_var: [B, 1, 1, 1]
        x0_hat     : [B, C, H, W]
    """
    # 1. 先从 eps_pred 反推 x0_hat
    x0_hat = predict_x0_from_eps(schedule, x_t, t, eps_pred)

    # 2. 后验均值系数：posterior_mean = coef1 * x0_hat + coef2 * x_t
    coef1 = extract(schedule.posterior_mean_coef1, t, x_t.shape)
    coef2 = extract(schedule.posterior_mean_coef2, t, x_t.shape)
    model_mean = coef1 * x0_hat + coef2 * x_t

    # 3. 后验方差（以及 log 方差），广播到 [B, 1, 1, 1]
    model_var = extract(schedule.posterior_variance, t, x_t.shape)
    model_log_var = extract(
        schedule.posterior_log_variance_clipped, t, x_t.shape
    )

    return model_mean, model_var, model_log_var, x0_hat


@torch.no_grad()
def p_sample_ddpm(
    schedule: DiffusionSchedule,
    unet: torch.nn.Module,
    x_t: torch.Tensor,
    t: torch.Tensor,
    time_embedder: torch.nn.Module,
    text_cond: torch.Tensor | None = None,
):
    """
    一步 DDPM 采样：x_t -> x_{t-1}

    x_t      : [B, C, H, W]
    t        : [B] 当前时间步
    text_cond: [B, 1, C_txt] 或 None
    """
    B = x_t.size(0)
    device = x_t.device

    # 1. 时间嵌入
    time_emb = time_embedder(t)  # [B, time_dim]

    # 2. 预测噪声 ε̂
    eps_pred = unet(
        x_t,
        time_emb=time_emb,
        text_context=text_cond,
    )

    # 3. 取出本步需要的系数
    betas_t = extract(schedule.betas, t, x_t.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(
        schedule.sqrt_one_minus_alphas_cumprod,
        t,
        x_t.shape,
    )
    sqrt_recip_alphas_t = torch.sqrt(1.0 / (1.0 - schedule.betas))
    sqrt_recip_alphas_t = extract(
        sqrt_recip_alphas_t,
        t,
        x_t.shape,
    )

    # μ_θ(x_t, t) = 1/sqrt(α_t) * (x_t - β_t / sqrt(1-ᾱ_t) * ε̂)
    model_mean = sqrt_recip_alphas_t * (
        x_t - betas_t * eps_pred / sqrt_one_minus_alphas_cumprod_t
    )

    # 4. 对 t=0：最后一步不再加噪
    t_int = t[0].item()  # 假设整个 batch 同一个 t
    if t_int == 0:
        return model_mean

    posterior_variance_t = extract(
        schedule.posterior_variance,
        t,
        x_t.shape,
    )

    noise = torch.randn_like(x_t)
    x_prev = model_mean + torch.sqrt(posterior_variance_t) * noise
    return x_prev


@torch.no_grad()
def sample_latent_ddpm(
    schedule: DiffusionSchedule,
    unet: torch.nn.Module,
    time_embedder: torch.nn.Module,
    text_encoder: torch.nn.Module,
    vae: torch.nn.Module,
    num_samples: int,
    labels: torch.Tensor | None,
    latent_shape: tuple[int, int, int],  # (C_l, H_l, W_l)
    device: torch.device,
):
    """
    在 latent 空间用 DDPM 从 N(0,I) 采样，再 decode 成图像。

    latent_shape: 比如 (4, 8, 8)
    labels      : [B] 的 CIFAR10 标签；如果 None 就做 unconditional（text_cond=None）
    """
    unet.eval()
    vae.eval()

    B = num_samples
    C_l, H_l, W_l = latent_shape

    # 1. 初始 latent：x_T ~ N(0, I)
    x_t = torch.randn((B, C_l, H_l, W_l), device=device)

    # 2. 准备条件（如果有）
    if labels is not None:
        labels = labels.to(device)
        text_cond = text_encoder(labels)  # [B, 1, C_txt]
    else:
        text_cond = None

    # 3. 从 T-1 -> 0 逐步反推
    for step in reversed(range(schedule.num_timesteps)):
        t = torch.full(
            (B,),
            step,
            device=device,
            dtype=torch.long,
        )
        x_t = p_sample_ddpm(
            schedule=schedule,
            unet=unet,
            x_t=x_t,
            t=t,
            time_embedder=time_embedder,
            text_cond=text_cond,
        )

    # 4. 此时 x_t 是 x_0（scaled latent），除以 latent_scale 再 decode
    z0_scaled = x_t
    z0 = z0_scaled / schedule.latent_scale

    x_hat = vae.decode(z0)   # [-1,1]
    # 还原到 [0,1] 方便保存
    x_hat = (x_hat + 1.0) / 2.0
    x_hat = torch.clamp(x_hat, 0.0, 1.0)
    return x_hat

