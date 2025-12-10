# src/main_sample.py

import os
import torch
from torchvision.utils import save_image

from utils.config import load_config
from models.vae import ConvVAE
from models.unet import UNet2DConditionModel
from models.embeddings import TimeEmbedding, CIFAR10TextEncoder
from utils.schedule import DiffusionSchedule
from models.diffusion import sample_latent_ddpm



def build_models_and_schedule(cfg, device):
    vae = ConvVAE(
        in_channels=3,
        latent_channels=cfg.model.latent_channels,
        base_channels=64,
    ).to(device)

    latent_size = cfg.data.image_size // 4  # 32 -> 8
    unet = UNet2DConditionModel(
        image_size=latent_size,
        in_channels=cfg.model.latent_channels,
        base_channels=cfg.model.base_channels,
        channel_mults=cfg.model.channel_mults,
        num_res_blocks=cfg.model.num_res_blocks,
        time_emb_dim=cfg.model.time_emb_dim,
        text_emb_dim=cfg.model.text_emb_dim,
        num_heads=4,
        use_attention_resolutions=cfg.model.use_attention_resolutions,
        groups=32,
    ).to(device)

    time_embedder = TimeEmbedding(
        dim=cfg.model.time_emb_dim,
    ).to(device)

    text_encoder = CIFAR10TextEncoder(
        num_classes=10,
        emb_dim=cfg.model.text_emb_dim,
    ).to(device)

    schedule = DiffusionSchedule(
        num_timesteps=cfg.diffusion.timesteps,
        beta_schedule=cfg.diffusion.beta_schedule,
    ).to(device)

    return vae, unet, time_embedder, text_encoder, schedule


import torch


def load_vae_checkpoint(ckpt_path: str, vae: torch.nn.Module, device: torch.device):
    """
    加载 VAE 的 checkpoint。

    支持三种常见格式：
      1) 直接就是 state_dict
      2) {'vae': state_dict, ...}
      3) {'model': state_dict, ...}

    为了避免硬崩，这里用 strict=False，并打印 missing/unexpected keys 方便排查。
    """
    state = torch.load(ckpt_path, map_location=device)

    if isinstance(state, dict):
        if "vae" in state:
            sd = state["vae"]
        elif "model" in state:
            sd = state["model"]
        else:
            # 默认认为整个 dict 就是 state_dict
            sd = state
    else:
        # 非 dict 情况很少见，直接当成 state_dict
        sd = state

    print(f"[load_vae_checkpoint] loading from: {ckpt_path}")
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    print(f"[VAE] missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
    if len(missing) <= 20:
        print("  missing:", missing)
    if len(unexpected) <= 20:
        print("  unexpected:", unexpected)


def load_unet_checkpoint(
    ckpt_path: str,
    unet: torch.nn.Module,
    time_embedder: torch.nn.Module,
    text_encoder: torch.nn.Module,
    device: torch.device,
):
    """
    加载 Diffusion 部分的 checkpoint。

    支持几种格式：
      1) 直接是 unet 的 state_dict
      2) {'unet': sd_unet, 'time_embedder': sd_time, 'text_encoder': sd_text}
      3) {'model': sd_unet, ...}
    """
    state = torch.load(ckpt_path, map_location=device)

    print(f"[load_unet_checkpoint] loading from: {ckpt_path}")

    if isinstance(state, dict):
        # --- UNet ---
        if "unet" in state:
            sd_unet = state["unet"]
        elif "model" in state:
            sd_unet = state["model"]
        else:
            # 默认整个 dict 是 unet 的 state_dict
            sd_unet = state

        missing_u, unexp_u = unet.load_state_dict(sd_unet, strict=False)
        print(f"[UNet] missing keys: {len(missing_u)}, unexpected: {len(unexp_u)}")
        if len(missing_u) <= 20:
            print("  missing:", missing_u)
        if len(unexp_u) <= 20:
            print("  unexpected:", unexp_u)

        # --- Time embedding ---
        if "time_embedder" in state:
            sd_time = state["time_embedder"]
            missing_t, unexp_t = time_embedder.load_state_dict(sd_time, strict=False)
            print(f"[TimeEmb] missing: {len(missing_t)}, unexpected: {len(unexp_t)}")
        elif "time_embedding" in state:
            sd_time = state["time_embedding"]
            missing_t, unexp_t = time_embedder.load_state_dict(sd_time, strict=False)
            print(f"[TimeEmb] missing: {len(missing_t)}, unexpected: {len(unexp_t)}")
        else:
            print("[TimeEmb] no state found in ckpt, skip loading.")

        # --- Text encoder ---
        if "text_encoder" in state:
            sd_text = state["text_encoder"]
            missing_e, unexp_e = text_encoder.load_state_dict(sd_text, strict=False)
            print(f"[TextEnc] missing: {len(missing_e)}, unexpected: {len(unexp_e)}")
        else:
            print("[TextEnc] no state found in ckpt, skip loading.")

    else:
        # 非 dict 情况，默认只当作 unet 的 state_dict
        missing_u, unexp_u = unet.load_state_dict(state, strict=False)
        print(f"[UNet] missing keys: {len(missing_u)}, unexpected: {len(unexp_u)}")



def infer_latent_shape(vae, cfg, device):
    """
    用一张 dummy 图通过 VAE，自动推断 latent 的空间尺寸 (C_l, H_l, W_l)，
    避免我们手写 8x8 出错。
    """
    vae.eval()
    with torch.no_grad():
        dummy = torch.zeros(
            1, 3, cfg.data.image_size, cfg.data.image_size, device=device
        )
        z, mu, logvar, x_recon = vae(dummy)
        _, C_l, H_l, W_l = mu.shape
    return C_l, H_l, W_l


def main():
    # === 1. 配置 & 设备 ===
    cfg = load_config("../configs/cifar10_ldm.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === 2. 构建模型 & schedule ===
    vae, unet, time_embedder, text_encoder, schedule = build_models_and_schedule(
        cfg, device
    )

    # === 3. 加载 checkpoint ===
    vae_ckpt_path = "./outputs/cifar10_ldm/vae_epoch_100.pt"
    unet_ckpt_path = "./outputs/cifar10_ldm/diff_epoch_200.pt"

    # 分别加载
    vae_state = torch.load(vae_ckpt_path, map_location=device)
    vae.load_state_dict(vae_state["vae"])
    load_unet_checkpoint(unet_ckpt_path, unet, time_embedder, text_encoder, device)

    # === 4. 自动推断 latent 形状 ===
    latent_C, latent_H, latent_W = infer_latent_shape(vae, cfg, device)
    print(f"Latent shape: C={latent_C}, H={latent_H}, W={latent_W}")

    # === 5. 准备标签 & 采样 ===
    os.makedirs(cfg.sampling.save_dir, exist_ok=True)

    num_samples = 64  # 一次生成 64 张
    # 这里先随机标签，后面你可以改成固定某一类
    # labels = torch.randint(
    #     low=3,
    #     high=3,
    #     size=(num_samples,),
    #     dtype=torch.long,
    # )
    class_idx = 3  # 例如 3 = "cat"
    labels = torch.full(
        (num_samples,),
        fill_value=class_idx,
        dtype=torch.long,
        device=device,  # 别忘了放到同一个 device
    )

    # 用我们写的 DDPM 采样函数，在 latent 空间从 N(0,I) 采样，再 decode
    images = sample_latent_ddpm(
        schedule=schedule,
        unet=unet,
        time_embedder=time_embedder,
        text_encoder=text_encoder,
        vae=vae,
        num_samples=num_samples,
        labels=labels,
        latent_shape=(latent_C, latent_H, latent_W),
        device=device,
    )  # [B, 3, 32, 32], [0,1]

    save_path = os.path.join(
        cfg.sampling.save_dir,
        "samples_ddpm_epoch200.png",
    )
    save_image(images, save_path, nrow=8)
    print(f"Saved {num_samples} samples to {save_path}")


if __name__ == "__main__":
    main()
