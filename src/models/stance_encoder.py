import torch
import torch.nn as nn


class StanceEncoder(nn.Module):
    """
    Ma hoa vector thai do 4 chieu [support, deny, query, comment] cua tung node thanh vector d_model,
    de cong vao bieu dien node (residual).

    Lop cuoi duoc khoi tao bang 0, nen luc bat dau huan luyen mo hinh co stance hanh xu
    giong het mo hinh khong co stance (khong lam xao tron diem khoi dau), roi hoc dan.
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, output_dim: int = 768, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, stance_features: torch.Tensor) -> torch.Tensor:
        # stance_features: [B, N, input_dim] -> [B, N, output_dim]
        return self.net(stance_features)
