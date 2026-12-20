"""
DFU-MambaKAN implementation based on Section 3.3 of:
"DFU-MambaKAN: A Lightweight Hybrid Mamba-KAN Architecture for Diabetic Foot Ulcer Screening and Severity Grading"
(BioMedInformatics 2026, 6, 57).

Key Specifications:
- Input: 3 x 224 x 224
- Patch Stem: 2 convolutional layers (strides 2 and 8 -> total stride 16) -> 14x14 grid, d_model = 96
- Sequence length: L = 196, d = 96
- 4 Hybrid Blocks:
  * Parallel Minimal Mamba global mixing + Depthwise-Conv local mixing
  * Blocks 1 & 2: 2-layer MLP FFN
  * Blocks 3 & 4: Gaussian RBF-KAN FFN (Equation 5)
- Classification Head: LayerNorm -> Global Mean Pooling (196 -> 1) -> Linear(96, C)
- Parameter count with the four-class head: 1,064,020
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class PatchEmbeddingStem(nn.Module):
    """
    Two-stage convolutional stem with stride 2 and stride 8 (overall stride 16).
    Maps (3, 224, 224) -> (d_model=96, 14, 14) -> flattened to (196, 96).
    """
    def __init__(self, in_channels: int = 3, d_model: int = 96):
        super().__init__()
        # Conv 1: Stride 2 (224 -> 112)
        mid_channels = d_model // 2  # 48
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
        )
        # Conv 2: Stride 8 (112 -> 14) with non-overlapping 8x8 kernel (overall stride 16)
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, d_model, kernel_size=8, stride=8, padding=0, bias=True),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, 224, 224]
        feat = self.conv1(x)       # [B, 48, 112, 112]
        feat = self.conv2(feat)    # [B, 96, 14, 14]
        B, C, H, W = feat.shape
        # Flatten spatial grid in raster order: [B, H*W, C] = [B, 196, 96]
        tokens = feat.flatten(2).transpose(1, 2)
        return tokens


class DepthwiseConvLocalBranch(nn.Module):
    """
    Depthwise-convolution local-mixing branch preserving 2D spatial locality.
    """
    def __init__(self, d_model: int = 96, kernel_size: int = 3):
        super().__init__()
        self.d_model = d_model
        self.dw_conv = nn.Conv2d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 196, 96]
        B, L, D = x.shape
        H = W = int(math.isqrt(L))  # 14
        feat = x.transpose(1, 2).view(B, D, H, W)
        feat = self.act(self.dw_conv(feat))
        out = feat.flatten(2).transpose(1, 2)
        return out


class MinimalMambaBlock(nn.Module):
    """
    Minimal Mamba selective state-space block matching Equations (2)-(4):
    h_t = A_bar_t * h_{t-1} + Delta_t * B_t * x_t
    y_t = C_t^T h_t + D * x_t
    Pure-PyTorch sequential scan for L=196 tokens.
    """
    def __init__(self, d_model: int = 96, d_state: int = 16, expand: int = 1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state  # n = 16
        self.d_inner = int(expand * d_model)  # 96

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 1D causal depthwise conv along sequence length
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=4,
            padding=3,
            groups=self.d_inner,
            bias=True,
        )

        # Projections for Delta, B, C
        self.x_proj = nn.Linear(self.d_inner, self.d_inner + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)

        # A parameter initialized with negative continuous-time dynamics
        # A_log: [d_inner, d_state]
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: [B, L, D]
        B, L, _ = u.shape

        xz = self.in_proj(u)  # [B, L, 2 * d_inner]
        x, z = xz.chunk(2, dim=-1)  # each [B, L, d_inner]

        # 1D causal convolution
        x_conv = self.conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_act = F.silu(x_conv)

        # Compute Delta, B, C
        x_dbl = self.x_proj(x_act)  # [B, L, d_inner + 2 * d_state]
        delta_raw, B_mat, C_mat = torch.split(
            x_dbl, [self.d_inner, self.d_state, self.d_state], dim=-1
        )

        delta = F.softplus(self.dt_proj(delta_raw))  # [B, L, d_inner]
        A = -torch.exp(self.A_log)  # [d_inner, d_state]

        # Recurrent scan over sequence length L=196
        # Hidden state h: [B, d_inner, d_state]
        h = torch.zeros(B, self.d_inner, self.d_state, device=u.device, dtype=u.dtype)
        y_list = []

        for t in range(L):
            # delta_t: [B, d_inner]
            dt_t = delta[:, t, :]
            # Discretized A_bar_t: [B, d_inner, d_state]
            A_bar_t = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0))

            # xt_t: [B, d_inner], Bt_t: [B, d_state]
            xt_t = x_act[:, t, :]
            Bt_t = B_mat[:, t, :]

            # Input term: Delta_t * x_t * B_t -> [B, d_inner, d_state]
            dBx = (dt_t * xt_t).unsqueeze(-1) * Bt_t.unsqueeze(1)

            # State recurrence
            h = A_bar_t * h + dBx

            # Output yt = C_t^T h_t + D * x_t
            Ct_t = C_mat[:, t, :]  # [B, d_state]
            y_t = torch.sum(h * Ct_t.unsqueeze(1), dim=-1) + self.D * xt_t
            y_list.append(y_t)

        y = torch.stack(y_list, dim=1)  # [B, L, d_inner]
        y = y * F.silu(z)
        out = self.out_proj(y)
        return out


class RBFKANFeedForward(nn.Module):
    """
    Gaussian Radial Basis Function Kolmogorov-Arnold Network (RBF-KAN) Feed-Forward Layer
    matching Equation (5) of DFU-MambaKAN:
    KAN(x)_o = sum_{i=1}^{d_in} w_{i,o} x_i + sum_{i=1}^{d_in} sum_{k=1}^K c_{i,o,k} exp(-(x_i - g_k)^2 / (2 rho^2))
    """
    def __init__(
        self,
        d_in: int = 96,
        d_out: int = 96,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
        K: int = 6,
        rho: float = 0.5,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.K = K
        self.rho = rho

        # Base linear term
        self.base_linear = nn.Linear(d_in, d_out, bias=True)

        # Fixed grid centers gk on bounded input interval
        grid = torch.linspace(grid_range[0], grid_range[1], K)
        self.register_buffer("grid", grid)

        # Learnable RBF basis coefficients c_{i, o, k}: shape [d_out, d_in * K]
        self.rbf_linear = nn.Linear(d_in * K, d_out, bias=False)
        nn.init.normal_(self.rbf_linear.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_in]
        # 1. Base linear term
        base_out = self.base_linear(x)

        # 2. Gaussian basis expansion
        # x: [B, L, d_in, 1], grid: [1, 1, 1, K]
        x_exp = x.unsqueeze(-1)
        grid_exp = self.grid.view(1, 1, 1, self.K)
        diff = x_exp - grid_exp
        rbf_basis = torch.exp(- (diff ** 2) / (2.0 * (self.rho ** 2)))  # [B, L, d_in, K]

        # Flatten to [B, L, d_in * K] and project
        B, L, Din, K = rbf_basis.shape
        rbf_basis_flat = rbf_basis.view(B, L, Din * K)
        rbf_out = self.rbf_linear(rbf_basis_flat)

        return base_out + rbf_out


class MLPFeedForward(nn.Module):
    """Two-layer MLP FFN for Blocks 1 and 2."""
    def __init__(self, d_model: int = 96, expansion: int = 2):
        super().__init__()
        hidden_dim = int(d_model * expansion)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridBlock(nn.Module):
    """
    Hybrid Block combining Mamba global-mixing + Depthwise-conv local-mixing
    followed by FFN (MLP for blocks 1-2, RBF-KAN for blocks 3-4).
    """
    def __init__(
        self,
        d_model: int = 96,
        d_state: int = 16,
        expand: int = 2,
        use_kan: bool = False,
        kan_k: int = 6,
        kan_rho: float = 0.5,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mamba_branch = MinimalMambaBlock(d_model=d_model, d_state=d_state, expand=expand)
        self.dw_branch = DepthwiseConvLocalBranch(d_model=d_model)

        self.ln2 = nn.LayerNorm(d_model)
        if use_kan:
            self.ffn = RBFKANFeedForward(d_in=d_model, d_out=d_model, K=kan_k, rho=kan_rho)
        else:
            self.ffn = MLPFeedForward(d_model=d_model, expansion=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token mixing residual
        x_norm1 = self.ln1(x)
        x = x + self.mamba_branch(x_norm1) + self.dw_branch(x_norm1)

        # FFN residual
        x_norm2 = self.ln2(x)
        x = x + self.ffn(x_norm2)
        return x


class DFUMambaKAN(nn.Module):
    """
    Full DFU-MambaKAN Architecture:
    - Patch Stem (strides 2 & 8)
    - 4 Hybrid Blocks:
        Block 1: Mamba (expand=2) + DWConv + MLP (expansion=2)
        Block 2: Mamba (expand=2) + DWConv + MLP (expansion=2)
        Block 3: Mamba (expand=2) + DWConv + RBF-KAN
        Block 4: Mamba (expand=2) + DWConv + RBF-KAN
    - LayerNorm -> Global Mean Pooling -> Linear Classification Head
    - Six RBF centers per edge in the Wagner experiments
    """
    def __init__(
        self,
        num_classes: int = 4,
        d_model: int = 96,
        d_state: int = 16,
        expand: int = 2,
        num_blocks: int = 4,
        kan_k: int = 6,
        kan_rho: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model

        # Patch embedding stem: maps 224x224 RGB to 196 tokens of dim 96
        self.stem = PatchEmbeddingStem(in_channels=3, d_model=d_model)

        # 4 Hybrid blocks: first 2 use MLP, last 2 use RBF-KAN
        self.blocks = nn.ModuleList([
            HybridBlock(
                d_model=d_model,
                d_state=d_state,
                expand=expand,
                use_kan=(i >= 2),  # Blocks 3 and 4 (0-indexed 2 and 3)
                kan_k=kan_k,
                kan_rho=kan_rho,
            )
            for i in range(num_blocks)
        ])

        # Classification head
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

        # Keep reference to final pre-pooled token tensor for Token Grad-CAM (Section 4.5)
        self.last_tokens: Optional[torch.Tensor] = None

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract tokens up to fourth hybrid block."""
        tokens = self.stem(x)  # [B, 196, 96]
        for block in self.blocks:
            tokens = block(tokens)
        self.last_tokens = tokens
        return tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_features(x)  # [B, 196, 96]
        z = self.final_ln(tokens)          # [B, 196, 96]
        z_pooled = z.mean(dim=1)           # [B, 96]
        logits = self.head(z_pooled)       # [B, num_classes]
        return logits


def get_dfu_mambakan(num_classes: int = 4) -> DFUMambaKAN:
    """Build the six-center DFU-MambaKAN used for the random split."""
    return DFUMambaKAN(
        num_classes=num_classes,
        d_model=96,
        d_state=16,
        expand=2,
        num_blocks=4,
        kan_k=6,
        kan_rho=0.5,
    )
