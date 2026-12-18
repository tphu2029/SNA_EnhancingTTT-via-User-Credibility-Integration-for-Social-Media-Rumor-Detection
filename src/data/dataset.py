"""PHEMETreeDataset va collate_tree_batch (Issue #2)."""
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.stance_signals import stance_vector, STANCE_DIM
from src.data.interaction_features import extract_interaction_features, INTERACTION_DIM
from src.data.veracity_labels import (
    extract_veracity_label,
    extract_misinformation_binary_label,
)

NUM_WINDOWS = 4
MAX_DEPTH = 99                      # SinusoidalPositionalEncoding(max_len=100)
_TIME_FMT = "%a %b %d %H:%M:%S %z %Y"


def _parse_time(s):
    try:
        return datetime.strptime(s, _TIME_FMT).timestamp()
    except (TypeError, ValueError):
        return 0.0


def build_tree(nodes, edges):
    """Tra ve (parent[N], depth[N], reach[N,N]).
    reach[i, j] = True neu j la to tien cua i hoac j == i.
    Node 0 la tweet goc. Node mo coi duoc gan vao goc."""
    n = len(nodes)
    id2idx = {str(x["id"]): i for i, x in enumerate(nodes)}
    parent = np.full(n, -1, dtype=np.int64)
    for p, c in edges:
        pi, ci = id2idx.get(str(p)), id2idx.get(str(c))
        if pi is None or ci is None or ci == 0 or pi == ci:
            continue
        parent[ci] = pi
    for i in range(1, n):
        if parent[i] == -1:
            parent[i] = 0

    depth = np.zeros(n, dtype=np.int64)
    reach = np.eye(n, dtype=bool)
    for i in range(1, n):
        cur, d, steps = i, 0, 0
        while cur != 0 and steps < n:          # steps: chong vong lap
            cur = parent[cur]
            reach[i, cur] = True
            d += 1
            steps += 1
        depth[i] = d
    return parent, depth, reach


def equal_depth_windows(times, k=NUM_WINDOWS):
    """Chia node thanh k cua so co so node xap xi bang nhau, theo thu tu thoi gian (Equal-depth)."""
    n = len(times)
    order = np.argsort(times, kind="stable")
    win = np.zeros(n, dtype=np.int64)
    win[order] = np.minimum(np.arange(n) * k // n, k - 1)
    return win


def paper_time_windows(times, window_size=8):
    """
    Chia node theo bai bao goc Wu et al. (PLOS ONE 2025):
    Moi cua so gom k bai dang (mac dinh k = 8).
    So cua so thuc te = ceil(N / window_size).
    """
    n = len(times)
    order = np.argsort(times, kind="stable")
    win = np.zeros(n, dtype=np.int64)
    win[order] = np.arange(n) // max(1, window_size)
    return win


class PHEMETreeDataset(Dataset):
    def __init__(
        self,
        threads_data,
        text_embeddings,
        user_feature_extractor=None,
        num_windows=None,
        window_size=8,
        window_mode="fixed_posts", 
        feature_group="all",        # 'all', 'without_profile', 'without_counts', 'without_ratios', 'profile_only', 'counts_only', 'ratios_only', 'source_only'
        use_stance=False,           # True: them 5 tin hieu thai do & cam xuc [support, deny, query, emotion, comment] cho tung node
        use_interaction_features=False,  # True: noi them 3 dac trung tuong tac [log_delta_t_min, cos_sim_to_root, is_self_reply] vao node_users
        nli_scores=None,            # Optional dict reply_id -> [p_entail, p_contradict, p_neutral] cho UC-TTT + NLI
    ):
        self.threads = threads_data
        self.emb = text_embeddings
        self.uext = user_feature_extractor
        self.window_mode = window_mode
        self.window_size = window_size
        self.k = num_windows if num_windows is not None else NUM_WINDOWS
        self.feature_group = feature_group
        self.use_stance = use_stance
        self.use_interaction_features = use_interaction_features
        self.nli_scores = nli_scores

    def __len__(self):
        return len(self.threads)

    def _user_feat(self, node):
        # pkl da luu san 12 dac trung trong node["credibility_features"]
        if "credibility_features" in node:
            return np.asarray(node["credibility_features"], dtype=np.float32)
        if self.uext is not None:
            return np.asarray(self.uext.extract_from_tweet(node), dtype=np.float32)
        raise KeyError("Node khong co credibility_features va khong co extractor")

    def __getitem__(self, idx):
        th = self.threads[idx]
        nodes = [th["source_tweet"]] + list(th["reactions"])
        n = len(nodes)

        text = torch.stack([self.emb[str(x["id"])] for x in nodes]).float()      # [N, D]
        user = torch.from_numpy(np.stack([self._user_feat(x) for x in nodes]))   # [N, 12]

        if self.feature_group and self.feature_group not in ("all", "full"):
            from src.data.user_feature_builder import UserCredibilityExtractor
            norm_fg = UserCredibilityExtractor.normalize_mode(self.feature_group)
            if norm_fg == "source_only":
                # Giu nguyen tweet goc (node 0), dat toan bo user phan hoi ve 0
                if n > 1:
                    user[1:] = 0.0
            else:
                user = UserCredibilityExtractor().select_feature_group(user, mode=norm_fg)

        parent, depth, reach = build_tree(nodes, th["edges"])
        times = np.array([_parse_time(x.get("created_at")) for x in nodes])

        if self.use_interaction_features:
            # Noi 3 dac trung tuong tac [log_delta_t_min, cos_sim_to_root, is_self_reply] vao nhanh User/Node Gate
            inter_np = extract_interaction_features(nodes, times, text)
            user = torch.cat([user.float(), torch.from_numpy(inter_np)], dim=-1)

        if self.window_mode == "fixed_posts":
            win = paper_time_windows(times, window_size=self.window_size)
        else:
            win = equal_depth_windows(times, self.k)

        num_win = int(win.max()) + 1 if len(win) > 0 else 1

        related = reach | reach.T                              # to tien <-> con chau
        same_win = win[:, None] == win[None, :]
        adj = related | same_win                               # True = duoc attend

        edges = [(int(parent[i]), i) for i in range(1, n)]
        item = {
            "node_texts_emb": text,
            "node_users": user.float(),
            "tree_structure": {"edges": edges, "depth": torch.from_numpy(depth)},
            "timestamps": torch.from_numpy(times),
            "time_windows": torch.from_numpy(win),
            "num_windows": num_win,
            "adj_mask": torch.from_numpy(adj),
            "label": int(th["label"]),
            "veracity_label": extract_veracity_label(th),
            "misinfo_label": extract_misinformation_binary_label(th),
            "event": th["event"],
            "thread_id": th["thread_id"],
            "num_nodes": n,
        }
        if self.use_stance:
            if self.nli_scores is not None:
                from src.data.misinfo_features import build_node_nli_matrix
                # [N, 5]: [p_entail, p_contradict, p_neutral, cred_x_contradict_norm, is_source]
                item["node_stance"] = torch.from_numpy(build_node_nli_matrix(th, self.nli_scores))
            else:
                # [N, 5]: node 0 (tweet goc) co dinh la support, cac phan hoi suy ra bang luat tu khoa phan bien & cam xuc
                item["node_stance"] = torch.from_numpy(
                    np.stack([stance_vector(x.get("text", ""), is_source=(i == 0)) for i, x in enumerate(nodes)])
                )
        return item


def collate_tree_batch(batch):
    B = len(batch)
    max_n = max(b["num_nodes"] for b in batch)
    d_text = batch[0]["node_texts_emb"].shape[1]
    d_user = batch[0]["node_users"].shape[1]

    text = torch.zeros(B, max_n, d_text)
    user = torch.zeros(B, max_n, d_user)
    depths = torch.zeros(B, max_n, dtype=torch.long)
    windows = torch.zeros(B, max_n, dtype=torch.long)
    padding = torch.ones(B, max_n, dtype=torch.bool)           # True = node padding
    adj = torch.zeros(B, max_n, max_n, dtype=torch.bool)       # True = duoc attend
    num_windows_list = []
    use_stance = "node_stance" in batch[0]
    stance = torch.zeros(B, max_n, STANCE_DIM) if use_stance else None

    for b, item in enumerate(batch):
        n = item["num_nodes"]
        text[b, :n] = item["node_texts_emb"]
        user[b, :n] = item["node_users"]
        depths[b, :n] = item["tree_structure"]["depth"].clamp(max=MAX_DEPTH)
        windows[b, :n] = item["time_windows"]
        padding[b, :n] = False
        adj[b, :n, :n] = item["adj_mask"]
        if use_stance:
            stance[b, :n] = item["node_stance"]
        nw = item.get("num_windows", int(item["time_windows"].max().item()) + 1 if n > 0 else 1)
        num_windows_list.append(nw)

    idx = torch.arange(max_n)
    adj[:, idx, idx] = True        # node padding tu attend chinh no, tranh softmax ra NaN

    out = {
        "text_features": text,                       # [B, N, D_text]
        "user_features": user,                       # [B, N, 12]
        "depths": depths,                            # [B, N]
        "time_window_assignments": windows,          # [B, N] gia tri window index
        "num_windows": torch.tensor(num_windows_list, dtype=torch.long), # [B] so cua so thuc te
        "adj_mask": adj,                             # [B, N, N] bool
        "attention_mask": adj,                       # ten theo issue (cung tensor)
        "node_padding_mask": padding,                # [B, N] True = padding
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "veracity_labels": torch.tensor([b.get("veracity_label", -100) for b in batch], dtype=torch.long),
        "misinfo_labels": torch.tensor([b.get("misinfo_label", 0) for b in batch], dtype=torch.long),
        "num_nodes": torch.tensor([b["num_nodes"] for b in batch]),
        "events": [b["event"] for b in batch],
        "thread_ids": [b["thread_id"] for b in batch],
    }
    if use_stance:
        out["stance_features"] = stance              # [B, N, 5] [support, deny, query, emotion, comment]
    return out


def to_additive_mask(adj_mask, nhead, dtype=torch.float32):
    """bool [B,N,N] (True = duoc attend) -> float [B*nhead,N,N] (0 / -inf)
    dung cho nn.MultiheadAttention (xem tree_transformer.py)."""
    m = torch.zeros(adj_mask.shape, dtype=dtype, device=adj_mask.device).masked_fill(~adj_mask, float("-inf"))
    return m.repeat_interleave(nhead, dim=0)