# src/models/blocks.py

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """
    带时间条件注入的 2D 残差块（适用于 U-Net 主干）。

    结构：
        x ── GN ─ SiLU ─ Conv ─ (+ time_emb) ─ GN ─ SiLU ─ Conv ─ + ──> y
         \________________________________________________________/

    特点：
        - 使用 GroupNorm + SiLU（常见于 DDPM / U-Net）
        - in_channels 和 out_channels 可以不同（用 1x1 Conv 调整 shortcut）
        - 可选时间嵌入：如果提供 time_emb_dim，则在中间加一条 time_mlp 支路
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        time_emb_dim: Optional[int] = None,
        groups: int = 32,
    ):
        """
        参数：
            in_channels : 输入通道数 C_in
            out_channels: 输出通道数 C_out，如果为 None，则默认为 C_in（保持通道不变）
            time_emb_dim: 时间嵌入维度，如果为 None，则本块不使用时间条件
            groups      : GroupNorm 的分组数，一般设为 32，要求能整除通道数
        """
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_emb_dim = time_emb_dim

        # -------- 分支 1：主分支（conv -> conv） --------
        # 第一个归一化 + 激活 + 卷积
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,  # 保持空间尺寸不变
        )

        # 如果需要使用时间嵌入，则建立一条 MLP 支路
        # 用于把 [B, time_emb_dim] 映射到 [B, out_channels]
        if time_emb_dim is not None:
            self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        else:
            self.time_mlp = None

        # 第二个归一化 + 激活 + 卷积
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        # -------- 分支 2：shortcut（残差连接） --------
        if in_channels != out_channels:
            # 如果输入输出通道数不同，用 1x1 卷积调整维度
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1
            )
        else:
            # 通道数相同，可以直接恒等映射
            self.shortcut = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        time_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向计算。

        输入：
            x       : [B, C_in, H, W]
            time_emb: [B, time_emb_dim]，从 TimeEmbedding 模块得到（可选）

        输出：
            y       : [B, C_out, H, W]
        """
        # 保存残差分支的输入
        residual = x

        # --- 主分支第一个 Conv 前的 GN + SiLU ---
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)  # [B, C_out, H, W]

        # --- 在中间注入时间条件 ---
        if (self.time_mlp is not None) and (time_emb is not None):
            # time_emb: [B, time_emb_dim]
            temb = self.time_mlp(time_emb)  # [B, C_out]

            # reshape 成 [B, C_out, 1, 1] 便于在空间维度上广播
            temb = temb.unsqueeze(-1).unsqueeze(-1)  # [B, C_out, 1, 1]

            # 将时间嵌入作为一个“偏置”加到特征图上
            h = h + temb

        # --- 主分支第二个 Conv ---
        h = self.norm2(h)
        h = self.act2(h)
        h = self.conv2(h)  # [B, C_out, H, W]

        # --- 残差连接：主分支 + shortcut ---
        shortcut = self.shortcut(residual)  # [B, C_out, H, W]
        out = h + shortcut

        return out
