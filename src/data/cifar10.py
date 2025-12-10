import os
from typing import Tuple
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# CIFAR-10 官方的 10 个类别名称，后面可以用于构造文本 prompt
CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

def get_cifar10_text_label(class_idx: int) -> str:
    """
    给定 CIFAR-10 的类别索引（0~9），返回一个英文文本描述。
    这里暂时用最简单的形式： "a photo of a {class_name}"

    后续你如果想要更复杂的 prompt，也可以在这里扩展，
    比如加入 style、光照等词汇。
    """
    class_name = CIFAR10_CLASSES[class_idx]
    return f"a photo of a {class_name}"


def get_cifar10_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    根据配置中的 image_size 构造训练集 / 验证集的图像预处理。
    对于 CIFAR-10，原始分辨率是 32x32，因此通常不需要真正的 resize，
    这里仍然保留 Resize 是为了接口更通用，将来换更大数据集时可以复用。

    返回:
        train_transform, val_transform
    """
    # 随机数据增强主要用于提升模型泛化，对于 CIFAR-10 不宜太激进
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),   # 保险起见，保证尺寸一致
        transforms.RandomHorizontalFlip(p=0.5),        # 随机水平翻转，常规增强
        transforms.ToTensor(),                         # [0, 255] -> [0.0, 1.0]
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],                      # 把 [0, 1] 映射到 [-1, 1]
            std=[0.5, 0.5, 0.5],
        ),
    ])

    # 验证 / 测试集不做随机增强，保持确定性
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ])

    return train_transform, val_transform


def get_cifar10_dataloaders(cfg) -> Tuple[DataLoader, DataLoader]:
    """
    根据整体配置 cfg 构造 CIFAR-10 的训练 / 验证 DataLoader。

    参数:
        cfg: 通过 load_config 读取的配置对象，要求包含:
             cfg.data.root
             cfg.data.image_size
             cfg.data.batch_size
             cfg.data.num_workers
             cfg.data.pin_memory

    返回:
        train_loader, val_loader
    """
    data_root = cfg.data.root
    image_size = cfg.data.image_size
    batch_size = cfg.data.batch_size
    num_workers = cfg.data.num_workers
    pin_memory = cfg.data.pin_memory

    # 保证数据目录存在（datasets.CIFAR10 会自动下载）
    os.makedirs(data_root, exist_ok=True)

    # 构造图像预处理
    train_transform, val_transform = get_cifar10_transforms(image_size)

    # 构造训练集
    train_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,                   # True: 使用 50000 张训练图像
        download=False,                # 如本地无数据，则从网上下载
        transform=train_transform,    # 应用训练用的数据增强
    )

    # 构造验证集（这里直接用官方 "test" 作为 val）
    val_dataset = datasets.CIFAR10(
        root=data_root,
        train=False,                  # False: 使用 10000 张测试图像
        download=False,
        transform=val_transform,
    )

    # DataLoader 封装
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,                 # 训练集通常需要打乱
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,               # 避免最后一个 batch 太小影响 BN 等
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,                # 验证集不需要打乱
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,              # 验证集可以保留所有样本
    )

    return train_loader, val_loader
