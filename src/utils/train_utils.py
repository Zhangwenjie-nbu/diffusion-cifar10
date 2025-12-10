# src/utils/train_utils.py

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

# from models.diffusion import q_sample
# from utils.schedule import DiffusionSchedule
from utils.schedule import q_sample, DiffusionSchedule


def load_vae_checkpoint(ckpt_path, vae, optimizer_vae):
    """
    加载 VAE 的 checkpoint 并恢复优化器状态
    """
    checkpoint = torch.load(ckpt_path)
    epoch = checkpoint['epoch']
    global_step = checkpoint['global_step']

    # 加载 VAE 模型参数
    vae.load_state_dict(checkpoint['vae'])

    # 加载 VAE 优化器状态
    # optimizer_vae.load_state_dict(checkpoint['optimizer_vae'])

    return epoch, global_step


def load_diff_checkpoint(ckpt_path, unet, time_embedder, text_encoder, optimizer_diff):
    """
    加载 UNet、TimeEmbedder 和 TextEncoder 的 checkpoint，并恢复优化器状态。
    """
    checkpoint = torch.load(ckpt_path)
    epoch = checkpoint['epoch']
    global_step = checkpoint['global_step']

    # 加载 UNet 模型参数
    unet.load_state_dict(checkpoint['unet'])

    # 加载 TimeEmbedder 和 TextEncoder 模型参数
    time_embedder.load_state_dict(checkpoint['time_embedder'])
    text_encoder.load_state_dict(checkpoint['text_encoder'])

    # 加载 UNet 优化器状态
    # optimizer_unet.load_state_dict(checkpoint['optimizer_unet'])

    return epoch, global_step


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    计算 VAE 中的 KL 散度项：
        KL(q(z|x) || p(z))，其中
        q(z|x) = N(mu, sigma^2), p(z) = N(0, I)

    公式：
        KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))

    这里对所有维度取 mean，返回一个标量。
    """
    # mu, logvar: [B, C, H, W]
    # 先按元素计算 KL，shape 仍是 [B, C, H, W]
    kl_per_element = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

    # 对所有维度取平均（你也可以选择对通道/空间求和再除以 B）
    kl = kl_per_element.mean()

    return kl


def apply_cfg_dropout(
    text_tokens: torch.Tensor,
    dropout_prob: float,
) -> torch.Tensor:
    """
    对文本 / 标签条件做 classifier-free guidance 的 dropout：

    输入：
        text_tokens: [B, L, C]，例如 CIFAR10TextEncoder 的输出 [B, 1, C]
        dropout_prob: 丢弃条件的概率 p，来自 cfg.diffusion.cfg_dropout_prob

    做法：
        - 对每个样本生成一个 Bernoulli(p) 掩码：
            mask[b] = 1 表示该样本丢弃条件；
        - 对应样本的所有 text_tokens 置 0。

    输出：
        dropped_text_tokens: [B, L, C]，部分样本为 0 向量（无条件）。
    """
    if dropout_prob <= 0.0:
        return text_tokens

    B, L, C = text_tokens.shape
    device = text_tokens.device

    # mask: [B]，True 表示丢弃条件
    drop_mask = (torch.rand(B, device=device) < dropout_prob)  # bool

    # reshape 成 [B, 1, 1]，便于广播到 [B, L, C]
    drop_mask = drop_mask.view(B, 1, 1)  # True -> drop

    # 创建一个副本，避免原地修改
    dropped = text_tokens.clone()

    # 把需要丢弃条件的样本位置全部置 0
    dropped = torch.where(
        drop_mask,              # 条件
        torch.zeros_like(dropped),  # if True -> 0
        dropped,                # if False -> 原值
    )

    return dropped


def vae_train_step(
    images: torch.Tensor,
    vae: torch.nn.Module,
    cfg,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
):
    """
    Stage 1：只训练 VAE 的单步训练逻辑。

    输入：
        images   : [B, 3, 32, 32]，已经在 [-1,1]
        vae      : ConvVAE
        cfg      : 配置对象（包含 training.vae_*）
        device   : torch.device
        optimizer: 只包含 vae.parameters() 的优化器

    做的事情：
        1) images -> VAE -> z, mu, logvar, x_recon
        2) 计算 recon_loss 和 kl_loss
        3) 组装 total_loss = w_recon * recon + w_kl * kl
        4) 反向传播，只更新 VAE
    """
    images = images.to(device)

    z, mu, logvar, x_recon = vae(images)

    # 重建损失
    recon_loss = F.mse_loss(x_recon, images)
    # KL 损失
    kl = kl_loss(mu, logvar)

    w_recon = getattr(cfg.training, "vae_recon_weight", 1.0)
    w_kl = getattr(cfg.training, "vae_kl_weight", 1.0e-4)

    total_loss = w_recon * recon_loss + w_kl * kl

    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    optimizer.step()

    loss_dict = {
        "total_vae_loss": float(total_loss.detach().cpu().item()),
        "recon_loss": float(recon_loss.detach().cpu().item()),
        "kl_loss": float(kl.detach().cpu().item()),
    }
    return total_loss, loss_dict


def diffusion_train_step(
    images: torch.Tensor,
    labels: torch.Tensor,
    vae: torch.nn.Module,
    unet: torch.nn.Module,
    time_embedder: torch.nn.Module,
    text_encoder: torch.nn.Module,
    schedule: DiffusionSchedule,
    cfg,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
):
    """
    Stage 2：冻结 VAE，只训练 Diffusion U-Net 的单步训练逻辑（ε-pred）。

    核心思想：
        - 用 VAE encode 得到 mu，当作 deterministic latent 表示；
        - 用 latent_scale 把 latent 映射到合适尺度；
        - 在 latent 空间上加噪；
        - UNet 预测噪声 ε_pred，loss = MSE(ε_pred, ε_true)。

    注意：
        - VAE 参数不更新，用 no_grad() + eval()；
        - loss 里不再掺和 recon / KL。
    """
    images = images.to(device)
    labels = labels.to(device)

    # 1. 先得到 z0（用 mu），并乘以 latent_scale
    with torch.no_grad():
        vae.eval()
        z, mu, logvar, x_recon = vae(images)
        z0 = mu  # [B, latent_channels, H_l, W_l]
        z0_scaled = z0 * schedule.latent_scale

    B = images.size(0)

    # 2. 采样每个样本的时间步 t
    t = torch.randint(
        low=0,
        high=schedule.num_timesteps,
        size=(B,),
        device=device,
        dtype=torch.long,
    )

    # 3. 在 latent 空间加噪
    z_t, eps = q_sample(schedule, z0_scaled, t)  # [B, C, H_l, W_l]

    # 4. 时间 & 文本条件（先不做 CFG dropout，简化任务）
    time_emb = time_embedder(t)            # [B, time_dim]
    text_tokens = text_encoder(labels)     # [B, 1, text_dim]

    # 如果你现在 UNet 的接口是 (x_t, time_emb, text_context)
    eps_pred = unet(
        z_t,
        time_emb=time_emb,
        text_context=text_tokens,      # 先直接用 cond，不做 dropout
    )

    diffusion_loss = F.mse_loss(eps_pred, eps)

    optimizer.zero_grad(set_to_none=True)
    diffusion_loss.backward()
    optimizer.step()

    loss_dict = {
        "diffusion_loss": float(diffusion_loss.detach().cpu().item()),
    }
    return diffusion_loss, loss_dict


# def diffusion_train_step_uncond(
#     images: torch.Tensor,
#     vae: torch.nn.Module,
#     unet: torch.nn.Module,
#     time_embedder: torch.nn.Module,
#     schedule: DiffusionSchedule,
#     cfg,
#     device: torch.device,
#     optimizer: torch.optim.Optimizer,
# ):
#     """
#     Stage 2：完全无条件的 diffusion 训练（不使用 label/text，不使用 CFG）。

#     流程：
#         1) 用 VAE encode 得到 mu，当作 z0
#         2) 在 latent 空间加噪：z0 -> z_t, eps
#         3) 计算时间嵌入 time_emb(t)
#         4) U-Net(z_t, time_emb) 预测 eps_pred
#         5) diffusion_loss = MSE(eps_pred, eps)
#     """
#     images = images.to(device)

#     # 1. VAE 只做 encode，不更新
#     with torch.no_grad():
#         z, mu, logvar, x_recon = vae(images)
#         z0 = mu  # [B, C, H, W]

#     B = images.shape[0]
#     t = torch.randint(
#         low=0,
#         high=schedule.num_timesteps,
#         size=(B,),
#         device=device,
#         dtype=torch.long,
#     )

#     # 2. 加噪
#     z_t, eps = q_sample(schedule, z0, t)

#     # 3. 时间嵌入
#     time_emb = time_embedder(t)  # [B, time_emb_dim]

#     # 4. 无条件 U-Net：只传 z_t + time_emb
#     eps_pred = unet(
#         z_t,
#         time_emb=time_emb,
#         text_context=None,  # 或者直接去掉这个参数
#     )

#     diffusion_loss = F.mse_loss(eps_pred, eps)

#     optimizer.zero_grad(set_to_none=True)
#     diffusion_loss.backward()
#     optimizer.step()

#     loss_dict = {
#         "diffusion_loss": float(diffusion_loss.detach().cpu().item())
#     }
#     return diffusion_loss, loss_dict



import os
import torch

def save_vae_checkpoint(
    ckpt_path: str,
    epoch: int,
    global_step: int,
    vae: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
):
    """
    只保存 VAE 的 checkpoint。

    内容包括：
        - epoch / global_step
        - vae.state_dict()
        - 可选：optimizer.state_dict()（方便以后想继续微调 VAE）

    典型用法：
        save_vae_checkpoint("outputs/.../vae_epoch_100.pt", epoch, global_step, vae, optimizer_vae)
    """
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "vae": vae.state_dict(),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()

    torch.save(state, ckpt_path)
    print(f"[Checkpoint][VAE] Saved to {ckpt_path}")


def save_diffusion_checkpoint(
    ckpt_path: str,
    epoch: int,
    global_step: int,
    unet: torch.nn.Module,
    time_embedder: torch.nn.Module,
    text_encoder: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
):
    """
    只保存 Diffusion 相关（U-Net + 时间嵌入 + 文本编码器）的 checkpoint。

    内容包括：
        - epoch / global_step
        - unet / time_embedder / text_encoder 的权重
        - 可选：optimizer.state_dict()（方便继续训练 U-Net）

    典型用法：
        save_diffusion_checkpoint("outputs/.../diff_epoch_200.pt", epoch, global_step,
                                  unet, time_embedder, text_encoder, optimizer_diff)
    """
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    state = {
        "epoch": epoch,
        "global_step": global_step,
        "unet": unet.state_dict(),
        "time_embedder": time_embedder.state_dict(),
        "text_encoder": text_encoder.state_dict(),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()

    torch.save(state, ckpt_path)
    print(f"[Checkpoint][Diffusion] Saved to {ckpt_path}")
