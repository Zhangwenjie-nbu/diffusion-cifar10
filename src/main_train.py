import os
import argparse
import torch

# from .utils.config import load_config
# @latent_diffusion_cifar10/src/main_train.py
from utils.config import load_config
from data.cifar10 import get_cifar10_dataloaders
from utils.schedule import DiffusionSchedule
from models.diffusion import q_sample
from models.embeddings import TimeEmbedding, CIFAR10TextEncoder
from models.blocks import ResBlock 
from models.attention import SelfAttention2d, CrossAttention2d 
from models.unet import UNet2DConditionModel  
from models.vae import ConvVAE   
from utils.train_utils import (
    vae_train_step,
    diffusion_train_step,
    save_vae_checkpoint,
    save_diffusion_checkpoint,
    load_vae_checkpoint,
    load_diff_checkpoint,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
def set_seed(seed: int):
    """
    设定随机种子，保证实验在一定程度上可复现。
    """
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Training script for Latent Diffusion")
    parser.add_argument("--config", type=str, default="../configs/cifar10_ldm.yaml", help="Path to the config file")


    # 新增：可选 VAE checkpoint，用于跳过 VAE 训练阶段
    parser.add_argument(
        "--vae_ckpt",
        type=str,
        default="/home/wenjiezhang/CV/latent_diffusion_cifar10/src/outputs/cifar10_ldm/vae_epoch_100.pt",
        help="Path to a pretrained VAE checkpoint (.pt). If provided, Stage-1 VAE training can be skipped.",
    )

    parser.add_argument(
        "--diff_ckpt",
        type=str,
        default="/home/wenjiezhang/CV/latent_diffusion_cifar10/src/outputs/cifar10_ldm/diff_epoch_200.pt",
        help="Path to a pretrained diff checkpoint (.pt).",
    )

    parser.add_argument(
        "--skip_vae",
        type=bool,
        default=True,
        help="Path to a pretrained diff checkpoint (.pt).",
    )

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # === 基本信息 ===
    print(f"Experiment: {cfg.experiment.name}")
    print(f"Output dir: {cfg.experiment.output_dir}")
    print(f"Batch size: {cfg.data.batch_size}")
    print(f"U-Net base_channels: {cfg.model.base_channels}")

    # 设定随机种子
    set_seed(cfg.experiment.seed)

    # 创建输出目录
    os.makedirs(cfg.experiment.output_dir, exist_ok=True)

    # === 1. 数据 ===
    train_loader, val_loader = get_cifar10_dataloaders(cfg)
    print(f"Num train batches per epoch: {len(train_loader)}")

    # === 2. 模型：VAE / DiffusionSchedule / TimeEmbedding / TextEncoder / U-Net ===
    latent_channels = cfg.model.latent_channels

    vae = ConvVAE(
        in_channels=3,
        latent_channels=latent_channels,
        base_channels=64,
    ).to(device)

    schedule = DiffusionSchedule(
        num_timesteps=cfg.diffusion.timesteps,
        beta_schedule=cfg.diffusion.beta_schedule,  # "cosine"
        latent_scale=getattr(cfg.model, "latent_scale", 0.18215),
    ).to(device)

    time_emb_dim = cfg.model.time_emb_dim
    text_emb_dim = cfg.model.text_emb_dim

    time_embedder = TimeEmbedding(time_emb_dim).to(device)
    text_encoder = CIFAR10TextEncoder(
        num_classes=10,
        emb_dim=text_emb_dim,
    ).to(device)

    latent_size = cfg.data.image_size // 4  # 32 -> 8
    unet = UNet2DConditionModel(
        image_size=latent_size,
        in_channels=latent_channels,
        base_channels=cfg.model.base_channels,
        channel_mults=cfg.model.channel_mults,
        num_res_blocks=cfg.model.num_res_blocks,
        time_emb_dim=time_emb_dim,
        text_emb_dim=text_emb_dim,
        num_heads=4,
        use_attention_resolutions=cfg.model.use_attention_resolutions,
        groups=32,
    ).to(device)

    # === 3. 优化器 ===
    optimizer_vae = torch.optim.AdamW(
        vae.parameters(),
        lr=cfg.training.lr_vae,
        weight_decay=cfg.training.weight_decay,
    )

    optimizer_diff = torch.optim.AdamW(
        list(unet.parameters())
        + list(time_embedder.parameters())
        + list(text_encoder.parameters()),
        lr=cfg.training.lr_diffusion,
        weight_decay=cfg.training.weight_decay,
    )

    start_epoch = 1
    global_step = 0

    # === VAE 预训练加载逻辑 ===
    # 如果提供了 --vae_ckpt，就直接加载，不再训练 VAE
    if args.vae_ckpt is not None and args.skip_vae:
        start_epoch, global_step = load_vae_checkpoint(
            args.vae_ckpt,
            vae=vae,
            optimizer_vae=optimizer_vae
        )

        # 既然已经有了 VAE，可以选择跳过 VAE 阶段
        vae_only_epochs = 0
    else:
        vae_only_epochs = cfg.training.vae_only_epochs

    # === Diffusion 预训练加载逻辑 ===
    # 如果提供了 --diff_ckpt，就直接加载
    if args.diff_ckpt is not None:
        start_epoch, global_step = load_diff_checkpoint(
            args.diff_ckpt,
            unet=unet,
            time_embedder=time_embedder,
            text_encoder=text_encoder,
            optimizer_diff=optimizer_diff
        )

    # === 4. 训练循环 ===
    num_epochs = cfg.training.num_epochs
    log_interval = cfg.training.log_interval
    save_interval = cfg.training.save_interval

    for epoch in range(start_epoch, num_epochs + 1):
        # 判断当前是 VAE 阶段还是 Diffusion 阶段
        if epoch <= vae_only_epochs:
            stage = "vae"
            vae.train()
            # 其他模块先不重要，可以设成 eval
            unet.eval()
            time_embedder.eval()
            text_encoder.eval()
        else:
            stage = "diffusion"
            # 冻结 VAE（只做 encode，不更新）
            vae.eval()
            for p in vae.parameters():
                p.requires_grad = False

            unet.train()
            time_embedder.train()
            text_encoder.train()

        running_loss = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):
            global_step += 1

            if stage == "vae":
                total_loss, loss_dict = vae_train_step(
                    images=images,
                    vae=vae,
                    cfg=cfg,
                    device=device,
                    optimizer=optimizer_vae,
                )
                running_loss += total_loss.item()

                if global_step % log_interval == 0:
                    avg_loss = running_loss / (batch_idx + 1)
                    print(
                        f"[Stage VAE][Epoch {epoch}/{num_epochs}] "
                        f"Step {batch_idx + 1}/{len(train_loader)} "
                        f"GlobalStep {global_step} | "
                        f"vae_total: {loss_dict['total_vae_loss']:.4f} "
                        f"(avg {avg_loss:.4f}) | "
                        f"recon: {loss_dict['recon_loss']:.4f} "
                        f"kl: {loss_dict['kl_loss']:.4f}"
                    )

            else:  # stage == "diffusion"
                total_loss, loss_dict = diffusion_train_step(
                    images=images,
                    labels=labels,
                    vae=vae,
                    unet=unet,
                    time_embedder=time_embedder,
                    text_encoder=text_encoder,
                    schedule=schedule,
                    cfg=cfg,
                    device=device,
                    optimizer=optimizer_diff,
                )
                running_loss += total_loss.item()

                if global_step % log_interval == 0:
                    avg_loss = running_loss / (batch_idx + 1)
                    print(
                        f"[Stage Diffusion][Epoch {epoch}/{num_epochs}] "
                        f"Step {batch_idx + 1}/{len(train_loader)} "
                        f"GlobalStep {global_step} | "
                        f"diff: {loss_dict['diffusion_loss']:.6f} "
                        f"(avg {avg_loss:.6f})"
                    )

        epoch_avg = running_loss / len(train_loader)
        print(f"==> Epoch {epoch} ({stage}) finished. Avg loss: {epoch_avg:.6f}")

        if (epoch % save_interval) == 0:
            out_dir = cfg.experiment.output_dir
            os.makedirs(out_dir, exist_ok=True)

            if stage == "vae":
                ckpt_path = os.path.join(out_dir, f"vae_epoch_{epoch:03d}.pt")
                save_vae_checkpoint(
                    ckpt_path=ckpt_path,
                    epoch=epoch,
                    global_step=global_step,
                    vae=vae,
                    optimizer=optimizer_vae,
                )
            else:  # stage == "diffusion"
                ckpt_path = os.path.join(out_dir, f"diff_epoch_{epoch:03d}.pt")
                save_diffusion_checkpoint(
                    ckpt_path=ckpt_path,
                    epoch=epoch,
                    global_step=global_step,
                    unet=unet,
                    time_embedder=time_embedder,
                    text_encoder=text_encoder,
                    optimizer=optimizer_diff,
                )




if __name__ == "__main__":
    main()