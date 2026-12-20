"""
Configuration matching Table 2 of the DFU-MambaKAN paper (BioMedInformatics 2026).
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class PaperConfig:
    # Task definition
    task: str = "stage2_wagner"  # or 'stage1_screening'
    num_classes: int = 4  # 4 for Stage 2, 2 for Stage 1
    class_names: List[str] = field(default_factory=lambda: ["Grade 1", "Grade 2", "Grade 3", "Grade 4"])

    # Image specs
    img_size: int = 224
    image_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Augmentations (training only)
    hflip_prob: float = 0.5
    rotation_degrees: float = 15.0  # +/- 15 deg
    color_jitter_factor: float = 0.2  # brightness, contrast, saturation = 0.2, hue = 0.0

    # Optimization
    optimizer: str = "AdamW"
    lr: float = 3e-4  # 3 x 10^-4
    weight_decay: float = 0.05
    epochs: int = 25
    batch_size: int = 128  # 128 for Stage 2, 32 for Stage 1
    scheduler: str = "cosine"  # Cosine annealing without early stopping

    # Loss
    loss: str = "class_weighted_focal"
    focal_gamma: float = 2.0

    # Architecture specs for DFU-MambaKAN
    d_model: int = 96
    state_dim: int = 16  # n = 16 in SSM
    num_blocks: int = 4
    kan_basis_k: int = 6  # number of Gaussian basis functions per edge
    kan_grid_bound: float = 2.0
    kan_rho: float = 0.5

    # Reproducibility
    seed: int = 42

    # Paths
    stage2_manifest: str = "wag5/manifests/stage2_wagner_manifest.csv"
    stage1_manifest: str = "wag5/manifests/stage1_screening_manifest.csv"
    checkpoint_dir: str = "wag5/checkpoints"
    results_dir: str = "wag5/results"
