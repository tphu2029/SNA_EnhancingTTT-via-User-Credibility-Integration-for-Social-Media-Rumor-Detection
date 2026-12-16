"""Kiến trúc Multi-Task UC-TTT (All-in-One Rumour & Misinformation/Veracity Detection).

Lấy cảm hứng từ Kochkina et al. (COLING 2018) kết hợp với backbone UC-TTT:
  - Chia sẻ toàn bộ bộ mã hóa cây lan truyền theo thời gian + uy tín người dùng + ngữ cảnh + thái độ
    trên toàn bộ 5,447 luồng PHEME v5 (tránh overfitting khi train riêng trên 1,863 luồng rumour).
  - Head 1 (Rumour Detection): phân loại nhị phân [Non-rumour, Rumour] trên 100% luồng.
  - Head 2 (Veracity / Misinformation): phân loại 3 lớp [False (Misinformation), True, Unverified]
    trên các luồng Rumour (masked CrossEntropyLoss với ignore_index=-100).
  - Xác suất phát hiện Misinformation toàn cục bằng quy tắc chuỗi xác suất:
        P(Misinformation) = P(Rumour) * P(False | Rumour)
    và phân phối 4 lớp toàn cục [Non-rumour, False(Misinfo), True, Unverified].
"""
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.data.stance_signals import STANCE_DIM
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer


class MultiTaskUCTTT(nn.Module):
    def __init__(
        self,
        text_input_dim: int = 768,
        user_input_dim: int = 12,
        d_model: int = 768,
        nhead: int = 12,
        num_tree_layers: int = 6,
        dim_feedforward: Optional[int] = None,
        num_time_windows: int = 8,
        gru_hidden_dim: int = 128,
        fc_hidden_dim: int = 600,
        veracity_hidden_dim: int = 384,
        num_veracity_classes: int = 3,
        use_user_credibility: bool = True,
        fusion_type: str = "gated",
        window_aggregation: str = "cumulative",
        use_root_user_shortcut: bool = False,
        use_tree_transformer: bool = True,
        use_temporal_gru: bool = True,
        dropout: float = 0.2,
        veracity_dropout: float = 0.3,
        use_stance: bool = False,
        stance_input_dim: int = STANCE_DIM,
    ):
        super().__init__()
        self.backbone = UserCredibilityTemporalTreeTransformer(
            text_input_dim=text_input_dim,
            user_input_dim=user_input_dim,
            d_model=d_model,
            nhead=nhead,
            num_tree_layers=num_tree_layers,
            dim_feedforward=dim_feedforward,
            num_time_windows=num_time_windows,
            gru_hidden_dim=gru_hidden_dim,
            fc_hidden_dim=fc_hidden_dim,
            num_classes=2,
            use_user_credibility=use_user_credibility,
            fusion_type=fusion_type,
            window_aggregation=window_aggregation,
            use_root_user_shortcut=use_root_user_shortcut,
            use_tree_transformer=use_tree_transformer,
            use_temporal_gru=use_temporal_gru,
            dropout=dropout,
            use_stance=use_stance,
            stance_input_dim=stance_input_dim,
        )

        repr_dim = self.backbone.repr_dim
        self.num_veracity_classes = num_veracity_classes

        # Head 2 chuyên biệt cho Veracity / Misinformation Classification (False / True / Unverified)
        self.veracity_head = nn.Sequential(
            nn.Linear(repr_dim, veracity_hidden_dim),
            nn.LayerNorm(veracity_hidden_dim),
            nn.GELU(),
            nn.Dropout(veracity_dropout),
            nn.Linear(veracity_hidden_dim, num_veracity_classes),
        )

    def load_pretrained_rumour_backbone(self, checkpoint_path: str, strict: bool = False) -> Dict[str, int]:
        """Khởi tạo backbone (và Head 1) từ checkpoint UC-TTT / TTT Stage-1 đã huấn luyện."""
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        missing, unexpected = self.backbone.load_state_dict(state, strict=strict)
        return {"missing": len(missing), "unexpected": len(unexpected)}

    def forward(
        self,
        text_features: torch.Tensor,
        depths: torch.Tensor,
        user_features: Optional[torch.Tensor] = None,
        time_window_assignments: Optional[torch.Tensor] = None,
        adj_mask: Optional[torch.Tensor] = None,
        node_padding_mask: Optional[torch.Tensor] = None,
        num_windows: Optional[torch.Tensor] = None,
        stance_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        fused_graph = self.backbone.extract_representation(
            text_features=text_features,
            depths=depths,
            user_features=user_features,
            time_window_assignments=time_window_assignments,
            adj_mask=adj_mask,
            node_padding_mask=node_padding_mask,
            num_windows=num_windows,
            stance_features=stance_features,
        )
        rumour_logits = self.backbone.classifier(fused_graph)
        veracity_logits = self.veracity_head(fused_graph)
        return {
            "rumour_logits": rumour_logits,
            "veracity_logits": veracity_logits,
        }

    @staticmethod
    def compute_joint_probabilities(
        rumour_logits: torch.Tensor,
        veracity_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Suy ra đầy đủ phân phối xác suất cho cả 2 tầng:
          - rumour_probs: [B, 2] -> [P(Non-rumour), P(Rumour)]
          - veracity_cond_probs: [B, 3] -> [P(False|R), P(True|R), P(Unverified|R)]
          - four_class_probs: [B, 4] -> [P(NR), P(False), P(True), P(Unverified)]
          - misinfo_joint_prob: [B] -> P(Rumour) * P(False | Rumour)
        """
        rumour_probs = torch.softmax(rumour_logits, dim=-1)
        veracity_cond_probs = torch.softmax(veracity_logits, dim=-1)

        p_nr = rumour_probs[:, 0:1]
        p_r = rumour_probs[:, 1:2]
        four_class_probs = torch.cat([p_nr, p_r * veracity_cond_probs], dim=-1)
        misinfo_joint_prob = four_class_probs[:, 1]
        return {
            "rumour_probs": rumour_probs,
            "veracity_cond_probs": veracity_cond_probs,
            "four_class_probs": four_class_probs,
            "misinfo_joint_prob": misinfo_joint_prob,
        }
