from typing import Optional
import torch
import torch.nn as nn

from src.data.stance_signals import STANCE_DIM


class StanceEncoder(nn.Module):
    """
    Mã hóa vector thái độ & cảm xúc 5 chiều [support, deny, query, emotion, comment]
    và dung hợp vào biểu diễn nút cây qua cơ chế Gated Attention Fusion có kiểm soát:

        beta_i = sigmoid(W_s [h_node,i ; s_i] + b_s)
        h'_i   = (1 - beta_i) * h_node,i + beta_i * s_i

    Bias của cổng Gate được khởi tạo âm (mặc định -2.5 -> beta ~ 0.076) nhằm bảo toàn
    biểu diễn Text+User lúc khởi đầu và chỉ mở rộng trọng số ở những nút mang tín hiệu
    phản biện / chất vấn / cảm xúc thực sự hữu ích, hạn chế nhiễu và overfitting LOEO.
    """

    def __init__(
        self,
        input_dim: int = STANCE_DIM,
        hidden_dim: int = 64,
        output_dim: int = 768,
        dropout: float = 0.2,
        fusion_type: str = "gated",
        gate_init_bias: float = -2.5,
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.last_gate_mean: Optional[float] = None

        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Dropout(dropout),
        )

        if fusion_type == "gated":
            gate_linear = nn.Linear(output_dim * 2, output_dim)
            nn.init.normal_(gate_linear.weight, mean=0.0, std=0.02)
            nn.init.constant_(gate_linear.bias, gate_init_bias)
            self.gate = nn.Sequential(
                gate_linear,
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def encode_stance(self, stance_features: torch.Tensor) -> torch.Tensor:
        """Chiếu vector thái độ [B, N, input_dim] -> [B, N, output_dim]."""
        return self.net(stance_features)

    def forward(
        self,
        stance_features: torch.Tensor,
        node_repr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        stance_features: [B, N, input_dim]
        node_repr: [B, N, output_dim] (biểu diễn nút sau Text+Depth+User)
        """
        s_emb = self.net(stance_features)
        if node_repr is None:
            return s_emb

        if self.fusion_type == "gated" and self.gate is not None:
            combined = torch.cat([node_repr, s_emb], dim=-1)
            beta = self.gate(combined)  # [B, N, output_dim] in (0, 1)
            self.last_gate_mean = float(beta.detach().mean().item())
            return (1.0 - beta) * node_repr + beta * s_emb

        return node_repr + s_emb
