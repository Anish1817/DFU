"""
PyTorch Dataset and DataLoader module for wag5.
Strictly implements Section 3.2 data augmentation and normalization from DFU-MambaKAN paper:
- Training: Resize(224, 224), RandomHorizontalFlip, RandomRotation(degrees=15), ColorJitter(0.2, 0.2, 0.2, 0)
- Val / Test: Resize(224, 224), Normalize
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import pandas as pd
from typing import Tuple, Optional


def get_transforms(img_size: int = 224, is_train: bool = True) -> T.Compose:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if is_train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=(-15, 15)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])


class DFUDataset(Dataset):
    def __init__(
        self,
        df_or_csv_path,
        split: Optional[str] = None,
        img_size: int = 224,
        is_train: Optional[bool] = None,
        base_dir: str = "",
        task: str = "stage2_wagner",
    ):
        super().__init__()
        if isinstance(df_or_csv_path, str):
            self.df = pd.read_csv(df_or_csv_path)
        else:
            self.df = df_or_csv_path.copy()

        if split is not None:
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        else:
            self.df = self.df.reset_index(drop=True)

        if is_train is None:
            is_train = (split == "train")

        self.transform = get_transforms(img_size=img_size, is_train=is_train)
        self.base_dir = base_dir
        self.task = task

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        img_path = row["path"]
        if self.base_dir and not os.path.isabs(img_path):
            full_path = os.path.join(self.base_dir, img_path)
        else:
            full_path = img_path

        # Load image safely
        try:
            image = Image.open(full_path).convert("RGB")
        except Exception as e:
            # Fallback for corrupt files if any
            raise RuntimeError(f"Failed to open image at {full_path}: {e}")

        tensor = self.transform(image)

        # Label indexing:
        # For Wagner 4-class: Grade 1..4 -> index 0..3
        # For Screening: Normal=0, Abnormal=1
        if self.task == "stage2_wagner":
            label = int(row["grade"]) - 1  # 1-4 -> 0-3
        else:
            label = int(row["class_idx"])  # 0 or 1

        return tensor, label, full_path


def create_dataloaders(
    manifest_csv: str,
    task: str = "stage2_wagner",
    batch_size: int = 128,
    img_size: int = 224,
    num_workers: int = 4,
    base_dir: str = "",
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Creates train, val, and test dataloaders from the manifest CSV.
    Also returns inverse-frequency class weights for the training split.
    """
    df = pd.read_csv(manifest_csv)

    train_ds = DFUDataset(df, split="train", img_size=img_size, is_train=True, base_dir=base_dir, task=task)
    val_ds = DFUDataset(df, split="val", img_size=img_size, is_train=False, base_dir=base_dir, task=task)
    test_ds = DFUDataset(df, split="test", img_size=img_size, is_train=False, base_dir=base_dir, task=task)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    # Compute training class labels
    if task == "stage2_wagner":
        train_labels = torch.tensor(train_ds.df["grade"].values - 1, dtype=torch.long)
        num_classes = 4
    else:
        train_labels = torch.tensor(train_ds.df["class_idx"].values, dtype=torch.long)
        num_classes = 2

    from .loss import compute_inverse_frequency_weights
    class_weights = compute_inverse_frequency_weights(train_labels, num_classes=num_classes)

    return train_loader, val_loader, test_loader, class_weights
