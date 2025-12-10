# src/models/vae.py

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    """
    卷积 Encoder：
        输入: 图像 x ∈ [-1,1]，形状 [B, 3, 32, 32]
        输出: 均值 mu 和 logvar，形状 [B, latent_channels, 8, 8]
    """

    def __init__(self, in_channels: int = 3, latent_channels: int = 4, base_channels: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.base_channels = base_channels

        # 32x32 -> 32x32, 通道 3 -> base_channels
        self.conv1 = nn.Conv2d(
            in_channels,
            base_channels,
            kernel_size=3,
            padding=1,
        )
        # 32x32 -> 16x16, 通道 base_channels -> base_channels*2
        self.conv2 = nn.Conv2d(
            base_channels,
            base_channels * 2,
            kernel_size=4,
            stride=2,   # 下采样
            padding=1,
        )
        # 16x16 -> 8x8, 通道 base_channels*2 -> base_channels*4
        self.conv3 = nn.Conv2d(
            base_channels * 2,
            base_channels * 4,
            kernel_size=4,
            stride=2,   # 再次下采样
            padding=1,
        )

        # 映射到 mu 和 logvar，每个都是 latent_channels 通道
        '''作用：把上一步卷积提取到的特征映射成潜变量均值图, 含义：给出「在每个 latent 位置上, z 的最可能取值」'''
        self.conv_mu = nn.Conv2d(
            base_channels * 4,
            latent_channels,
            kernel_size=3,
            padding=1,
        )
        '''作用：把同一个特征 映射成 对数方差图, 含义：给出「在每个 latent 位置上，这个分布有多不确定 / 多胖」为什么用：保证方差>0、数值更稳定、后面算 KL 方便'''
        self.conv_logvar = nn.Conv2d(
            base_channels * 4,
            latent_channels,
            kernel_size=3,
            padding=1,
        )
        # 为什么选 SiLU：在 U-Net / diffusion 模型里非常常见，比 ReLU 平滑、效果通常更好
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        输入:
            x: [B, 3, 32, 32]

        输出:
            mu    : [B, latent_channels, 8, 8]
            logvar: [B, latent_channels, 8, 8]
        """
        h = self.act(self.conv1(x))   # [B, C, 32, 32]
        h = self.act(self.conv2(h))   # [B, 2C, 16, 16]
        h = self.act(self.conv3(h))   # [B, 4C, 8, 8]

        mu = self.conv_mu(h)         # [B, latent_channels, 8, 8]
        logvar = self.conv_logvar(h) # [B, latent_channels, 8, 8]

        return mu, logvar


class Decoder(nn.Module):
    """
    卷积 Decoder：
        输入: latent z，形状 [B, latent_channels, 8, 8]
        输出: 重建图像 x_recon ∈ [-1,1]，形状 [B, 3, 32, 32]
    """

    def __init__(self, out_channels: int = 3, latent_channels: int = 4, base_channels: int = 64):
        super().__init__()
        self.out_channels = out_channels
        self.latent_channels = latent_channels
        self.base_channels = base_channels

        # 先把 latent_channels 提升到 base_channels*4
        self.conv0 = nn.Conv2d(
            latent_channels,
            base_channels * 4,
            kernel_size=3,
            padding=1,
        )

        # 8x8 -> 16x16
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv1 = nn.Conv2d(
            base_channels * 4,
            base_channels * 2,
            kernel_size=3,
            padding=1,
        )

        # 16x16 -> 32x32
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv2 = nn.Conv2d(
            base_channels * 2,
            base_channels,
            kernel_size=3,
            padding=1,
        )

        # 最后一层: 映射到 3 通道，并用 tanh 输出 [-1,1]
        self.conv_out = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.act = nn.SiLU()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        输入:
            z: [B, latent_channels, 8, 8]

        输出:
            x_recon: [B, 3, 32, 32]，值域约为 [-1, 1]
        """
        h = self.act(self.conv0(z))   # [B, 4C, 8, 8]

        h = self.up1(h)               # [B, 4C, 16, 16]
        h = self.act(self.conv1(h))   # [B, 2C, 16, 16]

        h = self.up2(h)               # [B, 2C, 32, 32]
        h = self.act(self.conv2(h))   # [B, C, 32, 32]

        x_recon = torch.tanh(self.conv_out(h))  # [-1,1]

        return x_recon


class ConvVAE(nn.Module):
    """
    简单卷积 VAE 封装：
        - encode(x) -> z, mu, logvar
        - decode(z) -> x_recon
        - forward(x) -> (z, mu, logvar, x_recon)
    """

    def __init__(self, in_channels: int = 3, latent_channels: int = 4, base_channels: int = 64):
        super().__init__()
        self.encoder = Encoder(
            in_channels=in_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
        )
        self.decoder = Decoder(
            out_channels=in_channels,
            latent_channels=latent_channels,
            base_channels=base_channels,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        采用 reparameterization trick 采样 latent：
            z = mu + std * eps,  eps ~ N(0, I),  std = exp(0.5 * logvar)
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x_recon = self.decoder(z)
        return x_recon

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        便捷接口：
            输入:
                x: [B, 3, 32, 32]
            输出:
                z       : [B, latent_channels, 8, 8]
                mu      : [B, latent_channels, 8, 8]
                logvar  : [B, latent_channels, 8, 8]
                x_recon : [B, 3, 32, 32]
        """
        # Encoder 不是输出一个固定 z，而是输出「每个位置上一整个高斯分布」。
        mu, logvar = self.encoder(x) # 把图像编码成 z 的高斯分布参数
        z = self.reparameterize(mu, logvar) # 从这个分布中采一个 z（可反向传播）
        x_recon = self.decoder(z)  # 用 z 再“生成/重建”一张图像
        return z, mu, logvar, x_recon
