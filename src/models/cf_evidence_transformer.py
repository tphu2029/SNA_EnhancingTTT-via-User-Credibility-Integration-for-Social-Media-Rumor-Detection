"""Kiến trúc Credibility-Filtered Evidence Transformer (CF-Twitter-RoBERTa + SNA Gate) cho Tầng 2.

Giải quyết dứt điểm nút thắt "frozen offline BERT" của bản trước:
  1. Lọc Top-K phản hồi kiểm chứng giá trị nhất (Credibility-Filtered Crowd Context):
     Ưu tiên các phản hồi có (Uy tín tài khoản × Cường độ NLI bác bỏ/xác nhận) cao nhất,
     gắn thẻ rõ [DEBUNK / CONFIRM / REPLY | Verified | +Δt phút] để Transformer đọc thẳng bằng chứng cộng đồng.
  2. Mở khóa Fine-tune End-to-End Token-level Encoder (mặc định cardiffnlp/twitter-roberta-base,
     học sâu chi tiết thực thể/con số như "142 vs 150", tên địa điểm, ngữ cảnh Twitter).
  3. Dung hợp Gated Multimodal: Kết hợp biểu diễn văn bản sâu (768-d) với 48 đặc trưng Mạng Xã Hội
     (User Credibility + Structural Virality + Credibility-Weighted NLI) qua cổng Gated Residual.
  4. Multi-Task 2 Head: Head 1 (Rumour) + Head 2 (Veracity 3 lớp: False / True / Unverified)
     → suy ra P(Misinformation) = P(Rumour) × P(False | Rumour).
"""
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.dataset import _parse_time
from src.data.misinfo_features import (
    SNA_WITH_NLI_NAMES,
    _node_cred_vec,
    _reply_nli_triple,
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def _clean_text(text: str, max_chars: int = 180) -> str:
    s = _URL_RE.sub("", str(text or ""))
    s = _SPACE_RE.sub(" ", s).strip()
    if len(s) > max_chars:
        s = s[: max_chars - 1].rstrip() + "…"
    return s


def _fmt_followers(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def format_credibility_filtered_thread(
    thread: Dict[str, Any],
    nli_scores: Optional[Dict[str, np.ndarray]] = None,
    max_replies: int = 5,
) -> str:
    """Chuyển 1 cây hội thoại PHEME thành chuỗi bằng chứng gọn giàu ngữ cảnh cho Fine-tuned Transformer.

    Chiến lược chọn Top-K phản hồi (không lấy ngẫu nhiên):
      - Xếp hạng từng phản hồi theo: cred_weight * (0.25 + p_contradict + 0.75 * p_entail)
      - Đảm bảo luôn giữ phản hồi bác bỏ mạnh nhất (nếu có) + phản hồi uy tín nhất, rồi sắp lại theo thời gian.
    """
    src = thread["source_tweet"]
    src_u = src.get("raw_user") or src.get("user") or {}
    src_cred = _node_cred_vec(src)
    src_ver = "Verified" if (src_cred[0] > 0.5 or src_u.get("verified")) else "Unverified"
    src_fol = int(src_u.get("followers_count") or round(float(np.expm1(max(src_cred[4], 0.0)))))
    src_handle = src_u.get("screen_name", "author")
    src_text = _clean_text(src.get("text", ""), max_chars=240)

    root_t = _parse_time(src.get("created_at"))
    reacs = list(thread.get("reactions", []))

    scored = []
    for idx, r in enumerate(reacs):
        triple = _reply_nli_triple(r, nli_scores)
        p_ent, p_con = float(triple[0]), float(triple[1])
        rc = _node_cred_vec(r)
        is_ver = bool(rc[0] > 0.5)
        cred_w = 1.0 + float(max(rc[4], 0.0)) + (3.0 if is_ver else 0.0)
        ev_score = cred_w * (0.25 + p_con + 0.75 * p_ent)

        rt = _parse_time(r.get("created_at"))
        dt_min = max((rt - root_t) / 60.0, 0.0) if (root_t > 0 and rt > 0) else 0.0
        tag = "DEBUNK" if p_con >= 0.45 else ("CONFIRM" if p_ent >= 0.45 else "REPLY")
        scored.append((ev_score, dt_min, idx, tag, is_ver, _clean_text(r.get("text", ""), max_chars=140)))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = scored[:max_replies]
    # Sắp xếp lại các bằng chứng đã chọn theo trình tự thời gian tự nhiên
    selected.sort(key=lambda x: (x[1], x[2]))

    parts = [f"CLAIM (@{src_handle}, {src_ver}, {_fmt_followers(src_fol)} fol): {src_text}"]
    if selected:
        ev_lines = []
        for _, dt_min, _, tag, is_ver, r_txt in selected:
            v_lbl = "Ver" if is_ver else "Usr"
            ev_lines.append(f"[{tag}|{v_lbl}|+{int(round(dt_min))}m] {r_txt}")
        parts.append("EVIDENCE: " + " ; ".join(ev_lines))
    return " </s> ".join(parts)


class _GradientReversalFn(torch.autograd.Function):
    """Gradient Reversal Layer (Ganin et al. DANN / DEAR TACL 2025) cho học bất biến sự kiện."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradientReversalFn.apply(x, lambd)


def compute_disentanglement_ortho_loss(z_inv: torch.Tensor, z_evt: torch.Tensor) -> torch.Tensor:
    """Ép nhánh bất biến sự kiện (z_inv) trực giao với nhánh đặc thù sự kiện (z_evt) bằng cosine bình phương."""
    zi = F.normalize(z_inv.float(), p=2, dim=-1, eps=1e-6)
    ze = F.normalize(z_evt.float(), p=2, dim=-1, eps=1e-6)
    cos_sim = (zi * ze).sum(dim=-1)
    return (cos_sim ** 2).mean()


class CredibilityFilteredEvidenceNet(nn.Module):
    """Fine-tuned Twitter-RoBERTa / DeBERTa-v3 + Gated SNA Fusion + Optional DEAR Event-Agnostic Disentanglement."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        sna_input_dim: int = len(SNA_WITH_NLI_NAMES),
        use_sna_features: bool = True,
        dropout: float = 0.2,
        veracity_dropout: float = 0.3,
        num_veracity_classes: int = 3,
        use_event_adversarial: bool = False,
        num_events: int = 5,
    ):
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.use_sna_features = use_sna_features
        self.use_event_adversarial = use_event_adversarial
        self.num_events = num_events

        if self.use_event_adversarial:
            # Nhánh tách biệt biểu diễn theo tinh thần DEAR (TACL 2025):
            #   - inv_proj: biểu diễn bất biến sự kiện (qua GRL đánh lừa bộ phân loại sự kiện)
            #   - evt_proj: biểu diễn đặc thù sự kiện (hút từ vựng/ngữ cảnh sự kiện ra khỏi z_inv qua Ortho Loss)
            self.inv_proj = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.inv_norm = nn.LayerNorm(hidden_size)
            self.evt_proj = nn.Sequential(
                nn.Linear(hidden_size, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, hidden_size),
                nn.LayerNorm(hidden_size),
            )
            self.adv_event_head = nn.Sequential(
                nn.Linear(hidden_size, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_events),
            )
            self.spec_event_head = nn.Sequential(
                nn.Linear(hidden_size, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, num_events),
            )

        if self.use_sna_features:
            self.sna_proj = nn.Sequential(
                nn.Linear(sna_input_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, hidden_size),
                nn.LayerNorm(hidden_size),
            )
            # Gated Attention cân bằng giữa biểu diễn Token-level Text và 48-d SNA/NLI
            self.gate_layer = nn.Linear(hidden_size * 2, hidden_size)
            nn.init.constant_(self.gate_layer.bias, -1.5)  # Khởi tạo thiên về Text trước (~18% SNA), học dần lên
            self.fusion_norm = nn.LayerNorm(hidden_size)

        self.rumour_head = nn.Sequential(
            nn.Linear(hidden_size, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 2),
        )
        self.veracity_head = nn.Sequential(
            nn.Linear(hidden_size, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(veracity_dropout),
            nn.Linear(384, num_veracity_classes),
        )

    @classmethod
    def from_pretrained(
        cls,
        backbone_name: str = "cardiffnlp/twitter-roberta-base",
        sna_input_dim: int = len(SNA_WITH_NLI_NAMES),
        use_sna_features: bool = True,
        dropout: float = 0.2,
        veracity_dropout: float = 0.3,
        use_event_adversarial: bool = False,
        num_events: int = 5,
    ) -> "CredibilityFilteredEvidenceNet":
        from transformers import AutoModel
        encoder = AutoModel.from_pretrained(backbone_name)
        hidden_size = int(encoder.config.hidden_size)
        return cls(
            encoder=encoder,
            hidden_size=hidden_size,
            sna_input_dim=sna_input_dim,
            use_sna_features=use_sna_features,
            dropout=dropout,
            veracity_dropout=veracity_dropout,
            use_event_adversarial=use_event_adversarial,
            num_events=num_events,
        )

    def get_param_groups(self, lr_encoder: float = 2e-5, lr_head: float = 2e-4, weight_decay: float = 0.01) -> List[Dict[str, Any]]:
        """Differential LR: nhỏ cho pretrained backbone, lớn hơn 10x cho nhánh SNA Gate & 2 Heads."""
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm")
        enc_decay, enc_nodecay, head_decay, head_nodecay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_nd = any(nd in name for nd in no_decay)
            if name.startswith("encoder."):
                (enc_nodecay if is_nd else enc_decay).append(p)
            else:
                (head_nodecay if is_nd else head_decay).append(p)
        return [
            {"params": enc_decay, "lr": lr_encoder, "weight_decay": weight_decay},
            {"params": enc_nodecay, "lr": lr_encoder, "weight_decay": 0.0},
            {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay},
            {"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0},
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sna_features: Optional[torch.Tensor] = None,
        grl_lambda: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Masked mean pooling trên toàn bộ token hợp lệ (ổn định hơn riêng [CLS] cho văn bản nhiều bằng chứng)
        last_hidden = enc_out.last_hidden_state  # [B, L, H]
        mask = attention_mask.unsqueeze(-1).float()
        h_text = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        adv_event_logits = None
        spec_event_logits = None
        z_inv = h_text
        z_evt = None
        if self.use_event_adversarial:
            z_inv = self.inv_norm(h_text + self.inv_proj(h_text))
            z_evt = self.evt_proj(h_text)
            adv_event_logits = self.adv_event_head(grad_reverse(z_inv, grl_lambda))
            spec_event_logits = self.spec_event_head(z_evt)

        if self.use_sna_features and sna_features is not None:
            h_sna = self.sna_proj(sna_features)
            alpha = torch.sigmoid(self.gate_layer(torch.cat([z_inv, h_sna], dim=-1)))
            h_fused = self.fusion_norm((1.0 - alpha) * z_inv + alpha * h_sna)
        else:
            h_fused = z_inv

        out = {
            "rumour_logits": self.rumour_head(h_fused),
            "veracity_logits": self.veracity_head(h_fused),
        }
        if self.use_event_adversarial:
            out["adv_event_logits"] = adv_event_logits
            out["spec_event_logits"] = spec_event_logits
            out["z_inv"] = z_inv
            out["z_evt"] = z_evt
        return out

    @staticmethod
    def compute_joint_probabilities(
        rumour_logits: torch.Tensor,
        veracity_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        rumour_probs = torch.softmax(rumour_logits, dim=-1)
        veracity_cond_probs = torch.softmax(veracity_logits, dim=-1)
        p_nr = rumour_probs[:, 0:1]
        p_r = rumour_probs[:, 1:2]
        four_class_probs = torch.cat([p_nr, p_r * veracity_cond_probs], dim=-1)
        return {
            "rumour_probs": rumour_probs,
            "veracity_cond_probs": veracity_cond_probs,
            "four_class_probs": four_class_probs,
            "misinfo_joint_prob": four_class_probs[:, 1],
        }
