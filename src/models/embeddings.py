# src/models/embeddings.py

import math
from typing import Tuple

import torch
import torch.nn as nn


def sinusoidal_time_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """
    对离散时间步 t 做正弦 / 余弦位置编码（类似 Transformer 的 positional encoding）。

    公式思想：
        对于每个时间步 t，构造一个长度为 dim 的向量：
            PE(t)[2i]   = sin( t / 10000^{2i/dim} )
            PE(t)[2i+1] = cos( t / 10000^{2i/dim} )

    参数：
        timesteps: 形状为 [B] 的 1D Tensor，元素为整型时间步（0 ~ T-1）。
        dim      : 输出嵌入的维度（必须为偶数，否则最后一个 cos 会少 1 维）。

    返回：
        emb: 形状为 [B, dim] 的时间嵌入，每个样本一个向量。
    """
    # 1. 确保是 float 类型，方便参与后续 sin/cos 运算
    #    这里不改变 device（CPU/GPU），保持与输入一致。
    device = timesteps.device
    half_dim = dim // 2

    # 2. 构造频率尺度：10000^{-2i/dim}，i = 0 ... half_dim-1
    #    通过 exp(log(10000) * (-2i/dim)) 实现，以提高数值稳定性。
    #    shape: [half_dim]
    freq_exponent = torch.arange(half_dim, device=device, dtype=torch.float32)
    freq_exponent = -math.log(10000.0) * freq_exponent / (half_dim - 1)
    freq = torch.exp(freq_exponent)  # 10000^{-2i/dim}

    # 3. 将 t 转成 float，并扩展成 [B, 1] 形状，便于与 [half_dim] 做广播
    #    t: [B] -> [B, 1]
    timesteps = timesteps.float().unsqueeze(1)

    # 4. 计算 t * freq，得到 [B, half_dim]
    #    每一列对应一个不同的频率
    args = timesteps * freq  # [B, half_dim]

    # 5. 偶数维用 sin，奇数维用 cos，然后在最后一个维度拼接
    emb_sin = torch.sin(args)
    emb_cos = torch.cos(args)
    emb = torch.cat([emb_sin, emb_cos], dim=1)  # [B, 2 * half_dim] = [B, dim]

    return emb


class TimeEmbedding(nn.Module):
    """
    时间嵌入模块：
        1) 先用 sinusoidal_time_embedding 把整数时间步 t 编码成 [B, dim]
        2) 再通过一个两层 MLP（带 SiLU 激活）做非线性变换

    典型用法：
        - 输入: t (形状 [B])
        - 输出: time_emb (形状 [B, dim])

    后续在 ResBlock / Attention 里会通过加法 / FiLM 等方式注入 time_emb。
    """

    def __init__(self, dim: int):
        """
        参数：
            dim: 时间嵌入的维度，同时也是 MLP 输入 / 输出的维度。
        """
        super().__init__()
        self.dim = dim

        # 两层全连接 + SiLU 激活，结构类似于 Transformer 的 FFN（只是没有扩展维度）
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),          # 比 ReLU 更平滑，在 Diffusion/U-Net 中很常见
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        输入：
            t: [B]，每个元素是一个离散时间步（0 ~ T-1）

        输出：
            time_emb: [B, dim]，为后续网络提供的时间条件信息。
        """
        # 1. 先做正弦时间嵌入
        emb = sinusoidal_time_embedding(t, self.dim)  # [B, dim]

        # 2. 再过一层 MLP，增加表示能力
        emb = self.mlp(emb)  # [B, dim]

        return emb


class CIFAR10TextEncoder(nn.Module):
    """
    一个简单的“文本编码器”接口，用于 CIFAR-10 的类别条件。

    设计原则：
        - 输入: 整数类别标签（0~9），形状 [B]
        - 内部: 使用 nn.Embedding 学习一个可训练的向量表示
        - 输出: 形状 [B, 1, C] 的 token 序列（长度为 1 的“句子”）

    为什么输出 [B, 1, C] 而不是 [B, C]？
        - 文生图模型（比如 Stable Diffusion）中，通常文本编码器返回的是
          一整个 token 序列 [B, L, C]，L 为 token 数。
        - 这里我们用 L=1 模拟这种接口，以便后续构造 cross-attention 时直接使用。
    """

    def __init__(self, num_classes: int, emb_dim: int):
        """
        参数：
            num_classes: 类别数量（CIFAR-10 为 10）
            emb_dim    : 文本 / 标签嵌入的维度，对应 cfg.model.text_emb_dim
        """
        super().__init__()
        self.num_classes = num_classes
        self.emb_dim = emb_dim

        # nn.Embedding 会为每个类别 id 学习一个 emb_dim 维度的向量
        self.embedding = nn.Embedding(num_classes, emb_dim)

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        """
        输入：
            labels: 形状为 [B] 的 LongTensor，每个元素为 0~num_classes-1 的类别索引

        输出：
            token_embeddings: 形状为 [B, 1, emb_dim] 的 token 序列
                              可以直接作为 cross-attention 中的键 / 值输入。
        """
        # 1. 通过 embedding 查表，把标签 id 映射为向量
        #    labels: [B] -> token_vec: [B, emb_dim]
        token_vec = self.embedding(labels)

        # 2. 在序列维度上增加一个维度，表示“长度为 1 的 token 序列”
        #    [B, emb_dim] -> [B, 1, emb_dim]
        token_embeddings = token_vec.unsqueeze(1)

        return token_embeddings

