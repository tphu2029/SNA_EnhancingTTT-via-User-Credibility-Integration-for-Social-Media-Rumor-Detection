import math
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

# 3 đặc trưng tương tác cấp luồng & thời gian thực cho từng nút trong cây hội thoại:
#   0: log_delta_t_min — độ trễ thời gian thực ln(1 + Δt_phút) từ tweet gốc tới phản hồi i
#   1: cos_sim_to_root — độ tương đồng Cosine giữa embedding phản hồi i và bài gốc 0
#   2: is_self_reply   — cờ nhị phân (1.0 nếu phản hồi i do chính tác giả gốc đăng, 0.0 cho nút gốc/người khác)
INTERACTION_FEATURE_NAMES = ("log_delta_t_min", "cos_sim_to_root", "is_self_reply")
INTERACTION_DIM = len(INTERACTION_FEATURE_NAMES)


def _author_id(node: Dict[str, Any]) -> str:
    """Trích xuất định danh ổn định của tác giả bài đăng (ưu tiên id_str/id, fallback screen_name)."""
    u = node.get("raw_user") or node.get("user") or {}
    if not isinstance(u, dict):
        return ""
    uid = u.get("id_str") or u.get("id")
    if uid is not None and str(uid).strip():
        return str(uid).strip()
    sname = u.get("screen_name")
    if sname is not None and str(sname).strip():
        return str(sname).strip().lower()
    return ""


def extract_interaction_features(
    nodes: Sequence[Dict[str, Any]],
    times: np.ndarray,
    text_embeddings: torch.Tensor,
) -> np.ndarray:
    """
    Tính ma trận đặc trưng tương tác [N, 3] (float32) cho một luồng hội thoại:
      - Node 0 (source tweet): [0.0, 1.0, 0.0]
      - Node i >= 1 (reaction):
          [log1p(max(0, (t_i - t_0) / 60)), cos(e_i, e_0), 1.0 if author_i == author_0 else 0.0]
    """
    n = len(nodes)
    feats = np.zeros((n, INTERACTION_DIM), dtype=np.float32)
    if n == 0:
        return feats

    # Node 0: gốc của cây
    feats[0, 0] = 0.0
    feats[0, 1] = 1.0
    feats[0, 2] = 0.0

    if n == 1:
        return feats

    t0 = float(times[0]) if len(times) > 0 else 0.0
    root_author = _author_id(nodes[0])

    # Cosine similarity chuẩn hóa L2 so với vector bài gốc
    emb = text_embeddings.detach().float()
    norms = emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    emb_norm = emb / norms
    cos_sims = torch.matmul(emb_norm, emb_norm[0]).clamp(-1.0, 1.0).cpu().numpy()

    for i in range(1, n):
        ti = float(times[i]) if i < len(times) else 0.0
        dt_min = max(0.0, (ti - t0) / 60.0) if (t0 > 0.0 and ti > 0.0) else 0.0
        feats[i, 0] = math.log1p(dt_min)
        feats[i, 1] = float(cos_sims[i])
        auth_i = _author_id(nodes[i])
        feats[i, 2] = 1.0 if (root_author and auth_i and auth_i == root_author) else 0.0

    return feats
