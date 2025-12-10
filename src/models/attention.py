# src/models/attention.py

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    通用的多头注意力模块（支持 Self-Attn 和 Cross-Attn）。

    输入 / 输出形状：
        - 输入 query:  [B, N, C_q]
        - 输入 context: [B, M, C_ctx] （如果为 None，则默认 context = query，自注意力）
        - 输出:         [B, N, C_q]（和 query 的形状匹配）

    内部用法：
        - 首先用线性层把 q/k/v 都映射到同一维度 dim
        - 再拆成多头计算点积注意力
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        context_dim: Optional[int] = None,
    ):
        """
        参数：
            dim        : query 的通道维度 C_q，同时也是输出维度
            num_heads  : 注意力头数，要求 dim 能被 num_heads 整除
            context_dim: context 的通道维度 C_ctx，如果为 None，则默认等于 dim
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        if context_dim is None:
            context_dim = dim
        self.context_dim = context_dim

        # 每个头的维度 d_head = dim / num_heads
        assert (
            dim % num_heads == 0
        ), f"dim ({dim}) 必须能被 num_heads ({num_heads}) 整除"
        self.head_dim = dim // num_heads

        # 线性层：分别把 query / context 映射到 q / k / v 空间
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim, dim, bias=False)

        # 输出投影
        self.to_out = nn.Linear(dim, dim, bias=True)

        # 缩放因子：1 / sqrt(d_head)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向计算多头注意力。

        输入：
            x      : [B, N, C_q]，query 序列（例如图像 token）
            context: [B, M, C_ctx]，context 序列（例如文本 token），
                     如果为 None，则默认 context = x（自注意力）

        输出：
            out    : [B, N, C_q]，和 x 形状一致
        """
        if context is None:
            context = x

        B, N, C = x.shape
        _, M, _ = context.shape  # M 为 context token 数

        # 1. 线性映射到 q/k/v 空间
        q = self.to_q(x)        # [B, N, dim]
        k = self.to_k(context)  # [B, M, dim]
        v = self.to_v(context)  # [B, M, dim]

        # 2. 拆分多头，并把维度调整为 [B, num_heads, N, head_dim]
        #    view: 按 [B, N, num_heads, head_dim] 切，然后 transpose 到 [B, num_heads, N, head_dim]
        def reshape_for_heads(t: torch.Tensor, seq_len: int) -> torch.Tensor:
            return (
                t.view(B, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)  # [B, num_heads, seq_len, head_dim]
            )

        q = reshape_for_heads(q, N)  # [B, H, N, d]
        k = reshape_for_heads(k, M)  # [B, H, M, d]
        v = reshape_for_heads(v, M)  # [B, H, M, d]

        # 3. 点积注意力：scores = (q * k^T) / sqrt(d)
        #    q: [B, H, N, d]，k: [B, H, M, d]
        #    k^T: [B, H, d, M]，结果 scores: [B, H, N, M]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 4. 在最后一维（M）上做 softmax，得到注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, H, N, M]

        # 5. 加权求和：out = attn_weights @ v
        #    v: [B, H, M, d]
        #    out: [B, H, N, d]
        out = torch.matmul(attn_weights, v)

        # 6. 把多头维度合并回去： [B, H, N, d] -> [B, N, H*d] = [B, N, dim]
        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(B, N, C)
        )

        # 7. 最后一层线性，增加表达能力
        out = self.to_out(out)  # [B, N, C]

        return out


class SelfAttention2d(nn.Module):
    """
    作用在 2D 特征图上的自注意力模块。

    输入 / 输出：
        x: [B, C, H, W]
        y: [B, C, H, W] （shape 不变）

    实现步骤：
        1) GroupNorm 做归一化（跨通道）
        2) 把 [B, C, H, W] 展平为 [B, N, C]，其中 N = H * W
        3) 使用 MultiHeadAttention 做自注意力（context = x）
        4) reshape 回 [B, C, H, W] 并加上残差
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        groups: int = 32,
    ):
        """
        参数：
            channels : 通道数 C
            num_heads: 多头数
            groups   : GroupNorm 分组数，要求能整除 channels
        """
        super().__init__()
        self.channels = channels

        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels)
        self.attn = MultiHeadAttention(dim=channels, num_heads=num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入：
            x: [B, C, H, W]

        输出：
            out: [B, C, H, W]
        """
        B, C, H, W = x.shape
        residual = x

        # 1. 归一化
        h = self.norm(x)  # [B, C, H, W]

        # 2. 展平空间维度： [B, C, H, W] -> [B, H*W, C]
        h = h.view(B, C, H * W)          # [B, C, N]
        h = h.permute(0, 2, 1)          # [B, N, C]，N=H*W

        # 3. 自注意力：context = h 本身
        h = self.attn(h, context=None)  # [B, N, C]

        # 4. reshape 回去： [B, N, C] -> [B, C, H, W]
        h = h.permute(0, 2, 1).contiguous()  # [B, C, N]
        h = h.view(B, C, H, W)

        # 5. 残差连接
        out = h + residual

        return out


class CrossAttention2d(nn.Module):
    """
    作用在 2D 特征图上的交叉注意力模块：

    - Query: 图像特征 token（由 x 变形而来）
    - Key/Value: 文本 token（例如 CIFAR-10 标签 embedding 序列）

    输入：
        x      : [B, C, H, W]
        context: [B, L, C_ctx]，例如 TextEncoder 输出的 token 序列

    输出：
        out    : [B, C, H, W]
    """

    def __init__(
        self,
        channels: int,
        context_dim: int,
        num_heads: int = 4,
        groups: int = 32,
    ):
        """
        参数：
            channels   : 图像特征通道 C
            context_dim: 文本 / 条件特征通道 C_ctx
            num_heads  : 多头数
            groups     : GroupNorm 分组数
        """
        super().__init__()
        self.channels = channels
        self.context_dim = context_dim

        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels)
        self.attn = MultiHeadAttention(
            dim=channels,
            num_heads=num_heads,
            context_dim=context_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        输入：
            x      : [B, C, H, W]
            context: [B, L, C_ctx]

        输出：
            out    : [B, C, H, W]
        """
        B, C, H, W = x.shape
        residual = x

        # 1. 对图像特征做归一化
        h = self.norm(x)  # [B, C, H, W]

        # 2. 展平空间维度： [B, C, H, W] -> [B, H*W, C]
        h = h.view(B, C, H * W)      # [B, C, N]
        h = h.permute(0, 2, 1)      # [B, N, C]

        # 3. 交叉注意力：query = 图像，context = 文本 token
        h = self.attn(h, context=context)  # [B, N, C]

        # 4. reshape 回去
        h = h.permute(0, 2, 1).contiguous()  # [B, C, N]
        h = h.view(B, C, H, W)

        # 5. 残差连接
        out = h + residual

        return out
