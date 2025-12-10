# src/models/unet.py

from typing import List, Optional

import torch
import torch.nn as nn

from models.blocks import ResBlock
from models.attention import SelfAttention2d, CrossAttention2d


class Downsample2d(nn.Module):
    """
    空间下采样模块：
        使用 stride=2 的 3x3 卷积，把 (H, W) -> (H/2, W/2)，通道数不变。
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,   # 步长为 2，实现下采样
            padding=1,  # 保证 32 -> 16，16 -> 8 等
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = self.conv(x)  # [B, C, H/2, W/2]
        return x


class Upsample2d(nn.Module):
    """
    空间上采样模块：
        先用最近邻插值 (nearest) 把 (H, W) -> (2H, 2W)，
        再用 3x3 卷积做一点平滑和通道混合。
    """

    def __init__(self, channels: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = self.upsample(x)  # [B, C, 2H, 2W]
        x = self.conv(x)      # [B, C, 2H, 2W]
        return x



class DownBlock2D(nn.Module):
    """
    下采样路径中的一个 stage（不含真正的下采样操作）：

    结构：
        x ── ResBlock(带 time_emb) ─ [Attn?] ─> ...
              (重复 num_res_blocks 次)

    如果 use_attention = True，则在每个 ResBlock 后面接：
        - SelfAttention2d
        - CrossAttention2d（如果给了文本条件）
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int,
        time_emb_dim: int,
        text_emb_dim: int,
        use_attention: bool,
        num_heads: int = 4,
        groups: int = 32,
    ):
        super().__init__()
        self.use_attention = use_attention

        self.resblocks = nn.ModuleList()
        self.self_attns = nn.ModuleList() if use_attention else None
        self.cross_attns = nn.ModuleList() if use_attention else None

        # 当前 ResBlock 的输入通道数，第一层用 in_channels，后面都用 out_channels
        curr_in_channels = in_channels

        for _ in range(num_res_blocks):
            # 1) ResBlock：可能会改变通道数（第一层时 in_channels -> out_channels）
            self.resblocks.append(
                ResBlock(
                    in_channels=curr_in_channels,
                    out_channels=out_channels,
                    time_emb_dim=time_emb_dim,
                    groups=groups,
                )
            )

            # 2) 如果开启注意力，则在该 ResBlock 后跟一个 SelfAttn + CrossAttn
            if use_attention:
                self.self_attns.append(
                    SelfAttention2d(
                        channels=out_channels,
                        num_heads=num_heads,
                        groups=groups,
                    )
                )
                self.cross_attns.append(
                    CrossAttention2d(
                        channels=out_channels,
                        context_dim=text_emb_dim,
                        num_heads=num_heads,
                        groups=groups,
                    )
                )

            # 之后的 ResBlock 输入通道就是 out_channels
            curr_in_channels = out_channels

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        text_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        输入：
            x           : [B, C_in, H, W]
            time_emb    : [B, time_emb_dim]
            text_context: [B, L, text_emb_dim] 或 None

        输出：
            x           : [B, C_out, H, W] （C_out 为 out_channels）
        """
        for i, resblock in enumerate(self.resblocks):
            # 1) 先过 ResBlock，注入时间条件
            x = resblock(x, time_emb=time_emb)

            # 2) 可选注意力模块
            if self.use_attention:
                # 自注意力：全局建模图像结构
                x = self.self_attns[i](x)
                # 交叉注意力：把文本 / 标签条件注入进去（如果存在）
                if text_context is not None:
                    x = self.cross_attns[i](x, context=text_context)

        return x


class UpBlock2D(nn.Module):
    """
    上采样路径中的一个 stage（不含真正的上采样操作）：

    在调用时，通常会先把 x 和对应的 skip 特征在通道维拼接：
        x = cat([x, skip], dim=1)

    然后送入本模块：
        └─ ResBlock(带 time_emb) ─ [Attn?] ─ (重复 num_res_blocks 次)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_res_blocks: int,
        time_emb_dim: int,
        text_emb_dim: int,
        use_attention: bool,
        num_heads: int = 4,
        groups: int = 32,
    ):
        super().__init__()
        self.use_attention = use_attention

        self.resblocks = nn.ModuleList()
        self.self_attns = nn.ModuleList() if use_attention else None
        self.cross_attns = nn.ModuleList() if use_attention else None

        curr_in_channels = in_channels

        for _ in range(num_res_blocks):
            # 注意：UpBlock 里每个 ResBlock 都将输出通道变为 out_channels
            self.resblocks.append(
                ResBlock(
                    in_channels=curr_in_channels,
                    out_channels=out_channels,
                    time_emb_dim=time_emb_dim,
                    groups=groups,
                )
            )

            if use_attention:
                self.self_attns.append(
                    SelfAttention2d(
                        channels=out_channels,
                        num_heads=num_heads,
                        groups=groups,
                    )
                )
                self.cross_attns.append(
                    CrossAttention2d(
                        channels=out_channels,
                        context_dim=text_emb_dim,
                        num_heads=num_heads,
                        groups=groups,
                    )
                )

            # 后续 ResBlock 的输入通道数就是 out_channels
            curr_in_channels = out_channels

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        text_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        输入：
            x           : [B, C_in, H, W]，通常已经是 (当前 + skip) 拼接后的特征
            time_emb    : [B, time_emb_dim]
            text_context: [B, L, text_emb_dim] 或 None

        输出：
            x           : [B, C_out, H, W] （C_out 为 out_channels）
        """
        for i, resblock in enumerate(self.resblocks):
            x = resblock(x, time_emb=time_emb)

            if self.use_attention:
                x = self.self_attns[i](x)
                if text_context is not None:
                    x = self.cross_attns[i](x, context=text_context)

        return x



class UNet2DConditionModel(nn.Module):
    """
    条件 U-Net，用于预测噪声 eps_hat(x_t, t, c)。

    接口设计（简化版）：
        输入：
            x           : [B, in_channels, H, W]，这里先用图像空间的 x_t
            time_emb    : [B, time_emb_dim]，来自 TimeEmbedding
            text_context: [B, L, text_emb_dim] 或 None，来自 CIFAR10TextEncoder

        输出：
            eps_pred    : [B, in_channels, H, W]，与输入 x 同形状
    """

    def __init__(
        self,
        image_size: int,
        in_channels: int,
        base_channels: int,
        channel_mults: List[int],
        num_res_blocks: int,
        time_emb_dim: int,
        text_emb_dim: int,
        num_heads: int = 4,
        use_attention_resolutions: Optional[List[int]] = None,
        groups: int = 32,
    ):
        super().__init__()

        if use_attention_resolutions is None:
            use_attention_resolutions = []

        self.image_size = image_size
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.num_res_blocks = num_res_blocks
        self.time_emb_dim = time_emb_dim
        self.text_emb_dim = text_emb_dim
        self.num_heads = num_heads
        self.use_attention_resolutions = use_attention_resolutions
        self.groups = groups

        # ---------- 输入层：先把 in_channels 提升到 base_channels ----------
        self.input_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=base_channels,
            kernel_size=3,
            padding=1,
        )

        # ---------- Down path ----------
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.down_channels: List[int] = []   # 每个 stage 的输出通道数
        self.resolutions: List[int] = []     # 每个 stage 对应的分辨率 H=W

        curr_res = image_size
        curr_channels = base_channels

        num_stages = len(channel_mults)

        for i, mult in enumerate(channel_mults):
            out_channels = base_channels * mult

            # 记录当前 stage 的分辨率（downsample 前）
            self.resolutions.append(curr_res)

            # 是否在该分辨率上启用注意力
            use_attn = curr_res in use_attention_resolutions

            # 构造该 stage 的 DownBlock2D
            down_block = DownBlock2D(
                in_channels=curr_channels,
                out_channels=out_channels,
                num_res_blocks=num_res_blocks,
                time_emb_dim=time_emb_dim,
                text_emb_dim=text_emb_dim,
                use_attention=use_attn,
                num_heads=num_heads,
                groups=groups,
            )
            self.down_blocks.append(down_block)
            self.down_channels.append(out_channels)

            curr_channels = out_channels

            # 如果不是最后一个 stage，则再加一个 Downsample2d
            if i != num_stages - 1:
                self.downsamples.append(Downsample2d(curr_channels))
                curr_res //= 2  # 分辨率减半

        # 此时 curr_channels = 最底层通道数
        # ---------- Middle block ----------
        self.mid_block1 = ResBlock(
            in_channels=curr_channels,
            out_channels=curr_channels,
            time_emb_dim=time_emb_dim,
            groups=groups,
        )
        self.mid_self_attn = SelfAttention2d(
            channels=curr_channels,
            num_heads=num_heads,
            groups=groups,
        )
        self.mid_cross_attn = CrossAttention2d(
            channels=curr_channels,
            context_dim=text_emb_dim,
            num_heads=num_heads,
            groups=groups,
        )
        self.mid_block2 = ResBlock(
            in_channels=curr_channels,
            out_channels=curr_channels,
            time_emb_dim=time_emb_dim,
            groups=groups,
        )

        # ---------- Up path ----------
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        # 从最底层开始往上走
        num_stages = len(channel_mults)
        # curr_channels 目前是最底层通道数（与 down_channels[-1] 一致）

        for stage_idx in reversed(range(num_stages)):
            skip_channels = self.down_channels[stage_idx]
            res = self.resolutions[stage_idx]
            use_attn = res in use_attention_resolutions

            # 输入通道 = 当前特征通道 + skip 特征通道
            in_ch = curr_channels + skip_channels
            out_ch = skip_channels  # 上采样后希望回到与 down 对应的通道数

            up_block = UpBlock2D(
                in_channels=in_ch,
                out_channels=out_ch,
                num_res_blocks=num_res_blocks,
                time_emb_dim=time_emb_dim,
                text_emb_dim=text_emb_dim,
                use_attention=use_attn,
                num_heads=num_heads,
                groups=groups,
            )
            self.up_blocks.append(up_block)

            curr_channels = out_ch

            # stage_idx == 0 时已经是最高分辨率，不再上采样
            if stage_idx != 0:
                self.upsamples.append(Upsample2d(curr_channels))

        # ---------- 输出层 ----------
        self.output_norm = nn.GroupNorm(num_groups=groups, num_channels=curr_channels)
        self.output_act = nn.SiLU()
        self.output_conv = nn.Conv2d(
            in_channels=curr_channels,
            out_channels=in_channels,  # 输出通道数与输入一致（预测噪声）
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        text_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向计算：

        输入：
            x           : [B, in_channels, H, W]，这里是 x_t
            time_emb    : [B, time_emb_dim]
            text_context: [B, L, text_emb_dim] 或 None

        输出：
            eps_pred    : [B, in_channels, H, W]
        """
        # 1) 输入卷积
        x = self.input_conv(x)  # [B, base_channels, H, W]

        # 2) Down path
        skips = []  # 用于存储每个 stage 的 skip 特征

        for i, down_block in enumerate(self.down_blocks):
            # 在当前分辨率上堆若干 ResBlock + [Attn]
            x = down_block(x, time_emb=time_emb, text_context=text_context)
            skips.append(x)  # 记录 skip

            # 如果还有下采样层，就做一次空间下采样
            if i < len(self.downsamples):
                x = self.downsamples[i](x)

        # 3) Middle block
        x = self.mid_block1(x, time_emb=time_emb)
        x = self.mid_self_attn(x)
        if text_context is not None:
            x = self.mid_cross_attn(x, context=text_context)
        x = self.mid_block2(x, time_emb=time_emb)

        # 4) Up path
        for i, up_block in enumerate(self.up_blocks):
            # 从 skips 中取出对应的 skip 特征（后进先出）
            skip = skips.pop()
            # 通道拼接：[B, C_curr, H, W] + [B, C_skip, H, W] -> [B, C_curr + C_skip, H, W]
            x = torch.cat([x, skip], dim=1)

            x = up_block(x, time_emb=time_emb, text_context=text_context)

            # 如果还有上采样层，则做一次空间上采样
            if i < len(self.upsamples):
                x = self.upsamples[i](x)

        # 5) 输出层：归一化 + 激活 + 卷积
        x = self.output_norm(x)
        x = self.output_act(x)
        x = self.output_conv(x)  # [B, in_channels, H, W]

        return x
