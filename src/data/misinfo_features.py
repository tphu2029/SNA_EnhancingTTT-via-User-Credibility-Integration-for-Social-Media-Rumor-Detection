"""Bộ trích xuất đặc trưng Mạng Xã Hội (SNA) & NLI Crowd-Debunking cho Tầng 2 (Misinformation Detection).

Hỗ trợ 4 nhóm đặc trưng cấp luồng (tổng 48 chiều) để đối chứng bóc tách rõ ràng:
  - Nhóm A (user_cred, 16 chiều): 12 đặc trưng uy tín tác giả gốc + 4 chỉ số uy tín đám đông phản hồi.
  - Nhóm B (topology, 12 chiều): Hình thái cây lan truyền & động lực thời gian, bao gồm
    Structural Virality (chỉ số Wiener chính xác trong O(N) — Goel et al., Management Science 2016).
  - Nhóm C (nli_crowd, 10 chiều): Tín hiệu NLI bác bỏ/xác nhận (Contradiction / Entailment / Neutral)
    của toàn bộ đám đông phản hồi (hoặc fallback sang bộ luật stance khi chưa nạp NLI).
  - Nhóm D (nli_cred_temporal, 10 chiều): Đóng góp đặc thù môn Mạng Xã Hội — Credibility-Weighted Debunking
    (trọng số hóa mức bác bỏ theo uy tín tài khoản + độ tăng bác bỏ theo thời gian + thời điểm bác bỏ đầu tiên).

Hỗ trợ cắt sớm theo thời gian (cutoff_minutes) hoặc số phản hồi (cutoff_reactions)
cho thực nghiệm Phát hiện sớm Misinformation (Early Misinformation Detection).
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.dataset import _parse_time, build_tree
from src.data.interaction_features import _author_id
from src.data.stance_signals import stance_vector

USER_CRED_NAMES: Tuple[str, ...] = (
    "src_verified",
    "src_has_desc",
    "src_default_img",
    "src_account_age_log",
    "src_log_followers",
    "src_log_friends",
    "src_log_statuses",
    "src_log_favourites",
    "src_log_listed",
    "src_reputation_ratio",
    "src_activity_rate",
    "src_engagement_ratio",
    "crowd_verified_rate",
    "crowd_mean_log_followers",
    "crowd_max_log_followers",
    "src_minus_crowd_followers",
)

TOPOLOGY_NAMES: Tuple[str, ...] = (
    "log_num_reactions",
    "max_depth",
    "mean_depth",
    "max_breadth",
    "direct_reply_ratio",
    "structural_virality",
    "log_first_reply_min",
    "log_median_reply_min",
    "log_duration_min",
    "reply_velocity_per_hr",
    "self_reply_rate",
    "unique_user_ratio",
)

NLI_CROWD_NAMES: Tuple[str, ...] = (
    "nli_mean_contradict",
    "nli_max_contradict",
    "nli_p90_contradict",
    "nli_frac_strong_contradict",
    "nli_mean_entail",
    "nli_max_entail",
    "nli_frac_strong_entail",
    "nli_mean_neutral",
    "nli_contradict_to_entail_ratio",
    "nli_net_debunk_score",
)

NLI_CRED_TEMPORAL_NAMES: Tuple[str, ...] = (
    "cred_weighted_contradict",
    "cred_weighted_entail",
    "cred_weighted_net_debunk",
    "verified_contradict_mean",
    "verified_contradict_log_count",
    "debunker_vs_source_cred_diff",
    "early_half_contradict",
    "late_half_contradict",
    "debunk_escalation",
    "log_first_debunk_min",
)

SNA_NO_NLI_NAMES: Tuple[str, ...] = USER_CRED_NAMES + TOPOLOGY_NAMES
SNA_WITH_NLI_NAMES: Tuple[str, ...] = USER_CRED_NAMES + TOPOLOGY_NAMES + NLI_CROWD_NAMES + NLI_CRED_TEMPORAL_NAMES


def load_nli_scores(path: str) -> Dict[str, np.ndarray]:
    """Nạp file data/processed/nli_stance_scores.pt thành dict reply_id -> np.ndarray([entail, contradict, neutral])."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    raw = payload["scores"] if isinstance(payload, dict) and "scores" in payload else payload
    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if torch.is_tensor(v):
            out[str(k)] = v.float().numpy()
        else:
            out[str(k)] = np.asarray(v, dtype=np.float32)
    return out


def compute_structural_virality(parent: np.ndarray) -> float:
    """Tính chính xác chỉ số Structural Virality (Wiener index — Goel et al. 2016) trong O(N).

    v(T) = (1 / (N * (N - 1))) * sum_{u != v} d(u, v)
         = (2 / (N * (N - 1))) * sum_{v=1..N-1} subtree_size(v) * (N - subtree_size(v)).
    - Cây sao (broadcast thuần túy, mọi nút nối trực tiếp vào gốc): v -> 2*(N-1)/N ~ 2.0
    - Cây sâu phân nhánh nhiều tầng (viral cascade): v tăng cao hơn nhiều (> 2.5 - 6.0).
    """
    n = len(parent)
    if n <= 1:
        return 0.0

    # Đếm bậc con (in-degree từ phía lá lên gốc) để duyệt topo bottom-up không đệ quy
    children_count = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        p = int(parent[i])
        if 0 <= p < n:
            children_count[p] += 1

    subtree = np.ones(n, dtype=np.int64)
    queue = [i for i in range(1, n) if children_count[i] == 0]
    head = 0
    while head < len(queue):
        v = queue[head]
        head += 1
        p = int(parent[v])
        if 0 <= p < n:
            subtree[p] += subtree[v]
            children_count[p] -= 1
            if p != 0 and children_count[p] == 0:
                queue.append(p)

    # Tổng khoảng cách mọi cặp có thứ tự = 2 * sum_{e=(p,v)} s_v * (N - s_v)
    wiener_sum = 0.0
    for v in range(1, n):
        sv = float(subtree[v])
        wiener_sum += sv * (float(n) - sv)
    return float((2.0 * wiener_sum) / (float(n) * float(n - 1)))


def filter_thread_reactions_early(
    thread: Dict[str, Any],
    cutoff_minutes: Optional[float] = None,
    cutoff_reactions: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Lọc danh sách phản hồi theo mốc thời gian (phút từ bài gốc) hoặc k phản hồi đầu tiên."""
    src = thread["source_tweet"]
    root_t = _parse_time(src.get("created_at"))
    reacs = list(thread.get("reactions", []))

    scored = []
    for idx, r in enumerate(reacs):
        rt = _parse_time(r.get("created_at"))
        dt_min = max((rt - root_t) / 60.0, 0.0) if (root_t > 0 and rt > 0) else 0.0
        scored.append((dt_min, idx, r))
    scored.sort(key=lambda x: (x[0], x[1]))

    if cutoff_minutes is not None:
        scored = [x for x in scored if x[0] <= cutoff_minutes]
    if cutoff_reactions is not None:
        scored = scored[: max(0, int(cutoff_reactions))]

    kept_reacs = [x[2] for x in scored]
    kept_dt = np.array([x[0] for x in scored], dtype=np.float64)
    return kept_reacs, kept_dt


def _reply_nli_triple(reply: Dict[str, Any], nli_scores: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """Trả về [p_entail, p_contradict, p_neutral] cho 1 phản hồi (dùng NLI nếu có, fallback regex stance)."""
    if nli_scores is not None:
        rid = str(reply.get("id", ""))
        vec = nli_scores.get(rid)
        if vec is not None and len(vec) == 3:
            return np.asarray(vec, dtype=np.float32)

    # Fallback nhẹ nhàng nếu chưa có file nli_stance_scores.pt
    st = stance_vector(reply.get("text", ""), is_source=False)
    p_ent = 0.75 if st[0] > 0.5 else 0.05
    p_con = 0.80 if st[1] > 0.5 else (0.45 if st[2] > 0.5 else 0.05)
    p_neu = max(1.0 - p_ent - p_con, 0.05)
    s = p_ent + p_con + p_neu
    return np.array([p_ent / s, p_con / s, p_neu / s], dtype=np.float32)


def _node_cred_vec(node: Dict[str, Any]) -> np.ndarray:
    if "credibility_features" in node:
        return np.asarray(node["credibility_features"], dtype=np.float32)
    return np.zeros(12, dtype=np.float32)


def extract_misinfo_thread_features(
    thread: Dict[str, Any],
    nli_scores: Optional[Dict[str, np.ndarray]] = None,
    include_nli: bool = True,
    cutoff_minutes: Optional[float] = None,
    cutoff_reactions: Optional[int] = None,
) -> np.ndarray:
    """Rút trích vector đặc trưng SNA cấp luồng (28 chiều nếu include_nli=False, 48 chiều nếu include_nli=True)."""
    src = thread["source_tweet"]
    reacs, dt_min = filter_thread_reactions_early(
        thread, cutoff_minutes=cutoff_minutes, cutoff_reactions=cutoff_reactions
    )
    nodes = [src] + reacs
    n_r = len(reacs)

    # --- Nhóm A: User Credibility (16 chiều) ---
    src_cred = _node_cred_vec(src)  # 12 chiều chuẩn
    if n_r > 0:
        r_creds = np.stack([_node_cred_vec(r) for r in reacs], axis=0)
        crowd_verified_rate = float(np.mean(r_creds[:, 0] > 0.5))
        crowd_mean_log_fol = float(np.mean(r_creds[:, 4]))
        crowd_max_log_fol = float(np.max(r_creds[:, 4]))
    else:
        r_creds = np.zeros((0, 12), dtype=np.float32)
        crowd_verified_rate = 0.0
        crowd_mean_log_fol = 0.0
        crowd_max_log_fol = 0.0
    src_minus_crowd_fol = float(src_cred[4] - crowd_mean_log_fol)

    group_a = np.concatenate([
        src_cred,
        np.array([crowd_verified_rate, crowd_mean_log_fol, crowd_max_log_fol, src_minus_crowd_fol], dtype=np.float32),
    ])

    # --- Nhóm B: Cascade Topology & Temporal Dynamics (12 chiều) ---
    parent, depths, _ = build_tree(nodes, thread.get("edges", []))
    max_depth = float(depths.max()) if len(depths) > 0 else 0.0
    mean_depth = float(depths[1:].mean()) if n_r > 0 else 0.0

    # Độ rộng cực đại (số nút tối đa ở cùng 1 tầng độ sâu >= 1)
    if n_r > 0:
        _, cnts = np.unique(depths[1:], return_counts=True)
        max_breadth = float(cnts.max())
        direct_reply_ratio = float(np.mean(depths[1:] == 1))
    else:
        max_breadth = 0.0
        direct_reply_ratio = 0.0

    virality = compute_structural_virality(parent)
    log_n_r = math.log1p(n_r)
    first_dt = float(dt_min.min()) if n_r > 0 else 0.0
    med_dt = float(np.median(dt_min)) if n_r > 0 else 0.0
    dur_dt = float(dt_min.max()) if n_r > 0 else 0.0
    velocity_hr = float(n_r / max(dur_dt / 60.0, 0.25)) if n_r > 0 else 0.0

    src_uid = _author_id(src)
    r_uids = [_author_id(r) for r in reacs]
    self_reply_rate = float(sum(1 for u in r_uids if src_uid and u == src_uid) / max(n_r, 1)) if n_r > 0 else 0.0
    non_empty_uids = [u for u in r_uids if u]
    unique_user_ratio = float(len(set(non_empty_uids)) / max(len(non_empty_uids), 1)) if non_empty_uids else 1.0

    group_b = np.array([
        log_n_r,
        max_depth,
        mean_depth,
        math.log1p(max_breadth),
        direct_reply_ratio,
        virality,
        math.log1p(first_dt),
        math.log1p(med_dt),
        math.log1p(dur_dt),
        math.log1p(velocity_hr),
        self_reply_rate,
        unique_user_ratio,
    ], dtype=np.float32)

    if not include_nli:
        return np.concatenate([group_a, group_b]).astype(np.float32)

    # --- Nhóm C: NLI Crowd-Debunking (10 chiều) ---
    if n_r > 0:
        nli_mat = np.stack([_reply_nli_triple(r, nli_scores) for r in reacs], axis=0)  # [n_r, 3]
        p_ent = nli_mat[:, 0]
        p_con = nli_mat[:, 1]
        p_neu = nli_mat[:, 2]

        mean_con = float(np.mean(p_con))
        max_con = float(np.max(p_con))
        p90_con = float(np.percentile(p_con, 90))
        frac_strong_con = float(np.mean(p_con > 0.6))

        mean_ent = float(np.mean(p_ent))
        max_ent = float(np.max(p_ent))
        frac_strong_ent = float(np.mean(p_ent > 0.6))
        mean_neu = float(np.mean(p_neu))
        con_to_ent = float(mean_con / (mean_ent + 0.05))
        net_debunk = float(mean_con - mean_ent)
    else:
        p_ent = np.zeros(0, dtype=np.float32)
        p_con = np.zeros(0, dtype=np.float32)
        mean_con = max_con = p90_con = frac_strong_con = 0.0
        mean_ent = max_ent = frac_strong_ent = mean_neu = 0.0
        con_to_ent = net_debunk = 0.0

    group_c = np.array([
        mean_con,
        max_con,
        p90_con,
        frac_strong_con,
        mean_ent,
        max_ent,
        frac_strong_ent,
        mean_neu,
        con_to_ent,
        net_debunk,
    ], dtype=np.float32)

    # --- Nhóm D: Credibility-Weighted Debunking & Temporal Trajectory (10 chiều) ---
    if n_r > 0:
        # Trọng số uy tín từng người phản hồi: 1 + log1p(followers) + thưởng 3.0 nếu có tick xanh
        cred_w = 1.0 + np.maximum(r_creds[:, 4], 0.0) + 3.0 * (r_creds[:, 0] > 0.5).astype(np.float32)
        w_sum = float(np.sum(cred_w)) + 1e-8
        cw_con = float(np.sum(cred_w * p_con) / w_sum)
        cw_ent = float(np.sum(cred_w * p_ent) / w_sum)
        cw_net = float(cw_con - cw_ent)

        ver_mask = r_creds[:, 0] > 0.5
        ver_con_mean = float(np.mean(p_con[ver_mask])) if np.any(ver_mask) else 0.0
        ver_con_log_cnt = math.log1p(int(np.sum(ver_mask & (p_con > 0.5))))

        con_mask = p_con > 0.5
        if np.any(con_mask):
            debunker_cred_diff = float(np.mean(r_creds[con_mask, 4]) - src_cred[4])
        else:
            debunker_cred_diff = 0.0

        # Động lực bác bỏ theo thời gian (reacs đã được sắp xếp theo dt_min tăng dần)
        half = max(1, n_r // 2)
        early_con = float(np.mean(p_con[:half]))
        late_con = float(np.mean(p_con[half:])) if n_r > 1 else early_con
        debunk_esc = float(late_con - early_con)

        strong_idx = np.where(p_con > 0.6)[0]
        first_debunk_min = float(dt_min[strong_idx[0]]) if len(strong_idx) > 0 else 1440.0
    else:
        cw_con = cw_ent = cw_net = ver_con_mean = ver_con_log_cnt = 0.0
        debunker_cred_diff = early_con = late_con = debunk_esc = 0.0
        first_debunk_min = 1440.0

    group_d = np.array([
        cw_con,
        cw_ent,
        cw_net,
        ver_con_mean,
        ver_con_log_cnt,
        debunker_cred_diff,
        early_con,
        late_con,
        debunk_esc,
        math.log1p(first_debunk_min),
    ], dtype=np.float32)

    return np.concatenate([group_a, group_b, group_c, group_d]).astype(np.float32)


def get_top_debunking_replies(
    thread: Dict[str, Any],
    nli_scores: Optional[Dict[str, np.ndarray]] = None,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Tìm Top-K bình luận bác bỏ (debunking) có trọng số uy tín × NLI Contradiction cao nhất để hiển thị trên Demo."""
    src = thread["source_tweet"]
    root_t = _parse_time(src.get("created_at"))
    reacs = list(thread.get("reactions", []))
    scored = []
    for r in reacs:
        triple = _reply_nli_triple(r, nli_scores)
        p_ent, p_con, p_neu = float(triple[0]), float(triple[1]), float(triple[2])
        cred = _node_cred_vec(r)
        is_ver = bool(cred[0] > 0.5)
        log_fol = float(max(cred[4], 0.0))
        cred_weight = 1.0 + log_fol + (3.0 if is_ver else 0.0)
        debunk_score = p_con * cred_weight

        u = r.get("raw_user") or r.get("user") or {}
        rt = _parse_time(r.get("created_at"))
        dt_min = max((rt - root_t) / 60.0, 0.0) if (root_t > 0 and rt > 0) else 0.0
        scored.append({
            "reply_id": str(r.get("id", "")),
            "screen_name": u.get("screen_name", "user"),
            "verified": is_ver,
            "followers_count": int(u.get("followers_count", 0) or 0),
            "text": r.get("text", ""),
            "delta_t_min": round(dt_min, 1),
            "p_contradict": round(p_con, 4),
            "p_entail": round(p_ent, 4),
            "p_neutral": round(p_neu, 4),
            "credibility_weight": round(cred_weight, 2),
            "debunk_score": round(debunk_score, 3),
            "using_real_nli": bool(nli_scores is not None and str(r.get("id", "")) in nli_scores),
        })

    scored.sort(key=lambda x: (x["p_contradict"] > 0.5, x["debunk_score"]), reverse=True)
    return scored[:top_k]


def build_node_nli_matrix(
    thread: Dict[str, Any],
    nli_scores: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Tạo ma trận đặc trưng NLI cấp nút [N, 5] cho UC-TTT + NLI:
      [p_entail, p_contradict, p_neutral, cred_x_contradict_norm, is_source].
    Khớp chính xác STANCE_DIM = 5 nên cắm thẳng vào StanceEncoder Gated của UC-TTT!
    """
    src = thread["source_tweet"]
    reacs = list(thread.get("reactions", []))
    nodes = [src] + reacs
    mat = np.zeros((len(nodes), 5), dtype=np.float32)
    # Node 0 (bài gốc): is_source = 1.0, tự entail chính nó
    mat[0] = np.array([1.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for i, r in enumerate(reacs, start=1):
        triple = _reply_nli_triple(r, nli_scores)
        cred = _node_cred_vec(r)
        # Chuẩn hóa cred weight về ~[0, 1] bằng / 15.0 (log1p(1e6)~13.8 + verified~3 -> ~16.8)
        cred_norm = min((float(max(cred[4], 0.0)) + (3.0 if cred[0] > 0.5 else 0.0)) / 15.0, 1.5)
        mat[i] = np.array([
            float(triple[0]),
            float(triple[1]),
            float(triple[2]),
            float(triple[1] * cred_norm),
            0.0,
        ], dtype=np.float32)
    return mat
