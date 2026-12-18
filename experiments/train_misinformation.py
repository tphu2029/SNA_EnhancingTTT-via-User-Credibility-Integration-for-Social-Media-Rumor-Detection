"""Huấn luyện & Đánh giá Bài toán Chính: Phát hiện Thông tin Sai lệch (Misinformation / Veracity Detection).

Hỗ trợ 3 chế độ thực nghiệm trên chuẩn PHEME v5 (5,447 luồng, min_reactions >= 1):
  1. --task multitask (Khuyên dùng - Flagship, theo Kochkina et al. COLING 2018 + UC-TTT):
     Huấn luyện đồng thời 2 đầu ra trên backbone UC-TTT (hoặc TTT Baseline khi bật --no_user_credibility):
       - Head 1 (Rumour Detection): Non-rumour vs Rumour trên toàn bộ 5,447 luồng.
       - Head 2 (Veracity / Misinformation): False (Misinformation) vs True vs Unverified trên 1,863 luồng Rumour.
     Suy ra đồng thời 4 bảng đánh giá chuẩn khoa học:
       (a) Tầng 1 Rumour Detection (5,447 luồng)
       (b) Tầng 2 Veracity 3 lớp: False / True / Unverified (1,863 luồng Rumour)
       (c) Tầng 2b Resolved Veracity: False (360) vs True (963) (1,323 luồng đã ngã ngũ)
       (d) End-to-End Misinformation Detection: P(Misinfo) = P(Rumour) * P(False|Rumour) trên toàn bộ 5,447 luồng
           (AUROC, AUPRC, Misinfo F1/P/R với ngưỡng tối ưu thuần trên tập Validation, tránh data leakage)
       (e) Phân loại 4 lớp toàn cục: Non-rumour / False / True / Unverified (5,447 luồng).
  2. --task veracity_3class:
     Huấn luyện đơn tác vụ 3 lớp (False / True / Unverified) chỉ trên các luồng Rumour (để đối chứng với Multi-task).
  3. --task misinfo_binary:
     Huấn luyện đơn tác vụ nhị phân trực tiếp: Misinformation (360) vs Non-misinformation (5,087).

Hỗ trợ 2 giao thức đánh giá:
  - --eval_protocol loeo (mặc định): 5-Fold Leave-One-Event-Out chuẩn liên sự kiện,
    tự động báo cáo cả Mean 5-events lẫn Mean 4-events (loại Ferguson khỏi trung bình Veracity vì Ferguson chỉ có 6 False / 10 True).
  - --eval_protocol stratified_cv: 5-Fold Stratified Cross-Validation theo nhãn 4 lớp trên toàn bộ 5,447 luồng.
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import PHEMETreeDataset, collate_tree_batch
from src.data.interaction_features import INTERACTION_DIM
from src.data.veracity_labels import (
    IGNORE_VERACITY_INDEX,
    MISINFO_BINARY_NAMES,
    VERACITY_3CLASS_NAMES,
    VERACITY_4CLASS_NAMES,
    extract_four_class_label,
    extract_misinformation_binary_label,
    extract_veracity_label,
    summarize_veracity_distribution,
)
from src.models.multitask_ucttt import MultiTaskUCTTT
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer
from src.training.engine import EarlyStopping
from src.utils.metrics import (
    compute_all_metrics,
    compute_binary_prob_metrics,
    find_best_f1_threshold,
    print_metrics_summary,
)

PHEME_5_EVENTS = ["charliehebdo", "sydneysiege", "ferguson", "ottawashooting", "germanwings-crash"]
PHEME_4_RESOLVED_EVENTS = {"charliehebdo", "sydneysiege", "ottawashooting", "germanwings-crash"}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_class_weights(labels: List[int], num_classes: int, mode: str = "sqrt") -> Optional[torch.Tensor]:
    """Tính trọng số lớp cho CrossEntropyLoss:
      - 'none': không cân trọng số
      - 'sqrt': căn bậc 2 của inverse frequency (êm, tránh bùng nổ FP ở lớp thiểu số)
      - 'balanced': inverse frequency chuẩn (N / (C * n_c))
    """
    if mode == "none":
        return None
    valid = [y for y in labels if 0 <= y < num_classes]
    total = max(len(valid), 1)
    counts = [max(sum(1 for y in valid if y == c), 1) for c in range(num_classes)]
    if mode == "sqrt":
        raw = [np.sqrt(total / float(c)) for c in counts]
    else:
        raw = [total / float(num_classes * c) for c in counts]
    mean_w = float(np.mean(raw))
    normed = [w / max(mean_w, 1e-8) for w in raw]
    return torch.tensor(normed, dtype=torch.float32)


def stratified_split_by_key(threads: List[Dict[str, Any]], val_ratio: float, seed: int, key_fn) -> Tuple[List, List]:
    """Chia train/val phân tầng nghiêm ngặt theo nhãn (4-class hoặc veracity) để val luôn đủ mẫu False."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for th in threads:
        buckets[key_fn(th)].append(th)

    train_threads, val_threads = [], []
    for _, items in sorted(buckets.items()):
        items = list(items)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        val_threads.extend(items[:n_val])
        train_threads.extend(items[n_val:])

    rng.shuffle(train_threads)
    rng.shuffle(val_threads)
    return train_threads, val_threads


class FocalLoss(nn.Module):
    """Focal Loss tùy chọn cho bài toán Misinformation mất cân bằng nặng (360 vs 5,087)."""
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0, ignore_index: int = -100):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = targets != self.ignore_index
        if not valid_mask.any():
            return logits.sum() * 0.0
        ce = F.cross_entropy(
            logits, targets, weight=self.weight, ignore_index=self.ignore_index, reduction="none"
        )
        ce_valid = ce[valid_mask]
        pt = torch.exp(-ce_valid)
        focal = ((1.0 - pt) ** self.gamma) * ce_valid
        return focal.mean()


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        "text_features": batch["text_features"].to(device),
        "depths": batch["depths"].to(device),
        "node_padding_mask": batch["node_padding_mask"].to(device),
        "time_window_assignments": batch["time_window_assignments"].to(device),
        "num_windows": batch["num_windows"].to(device) if "num_windows" in batch else None,
        "user_features": batch["user_features"].to(device) if "user_features" in batch else None,
        "adj_mask": batch["adj_mask"].to(device) if "adj_mask" in batch else None,
        "stance_features": batch["stance_features"].to(device) if "stance_features" in batch else None,
    }


def train_epoch_multitask(
    model: MultiTaskUCTTT,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    rumour_criterion: nn.Module,
    veracity_criterion: nn.Module,
    loss_weight_veracity: float,
    device: torch.device,
    scheduler: Optional[Any] = None,
    clip_grad_norm: float = 1.0,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_r_loss = 0.0
    total_v_loss = 0.0
    n_samples = 0

    for batch in dataloader:
        inputs = _move_batch(batch, device)
        r_labels = batch["labels"].to(device)
        v_labels = batch["veracity_labels"].to(device)

        optimizer.zero_grad()
        outputs = model(**inputs)
        r_loss = rumour_criterion(outputs["rumour_logits"], r_labels)

        has_veracity = (v_labels != IGNORE_VERACITY_INDEX).any()
        if has_veracity:
            v_loss = veracity_criterion(outputs["veracity_logits"], v_labels)
        else:
            v_loss = outputs["veracity_logits"].sum() * 0.0

        loss = r_loss + loss_weight_veracity * v_loss
        loss.backward()

        if clip_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
        optimizer.step()

        bs = len(r_labels)
        total_loss += float(loss.item()) * bs
        total_r_loss += float(r_loss.item()) * bs
        total_v_loss += float(v_loss.item()) * bs
        n_samples += bs

    if scheduler is not None:
        scheduler.step()

    denom = max(n_samples, 1)
    return {
        "loss": total_loss / denom,
        "rumour_loss": total_r_loss / denom,
        "veracity_loss": total_v_loss / denom,
    }


@torch.no_grad()
def evaluate_multitask(
    model: MultiTaskUCTTT,
    dataloader: DataLoader,
    rumour_criterion: nn.Module,
    veracity_criterion: nn.Module,
    loss_weight_veracity: float,
    device: torch.device,
    misinfo_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_r_loss = 0.0
    total_v_loss = 0.0
    n_samples = 0

    r_targets, r_preds, r_probs_pos = [], [], []
    v_targets_all, v_cond_probs_all = [], []
    four_targets, four_preds = [], []
    misinfo_targets, misinfo_probs = [], []
    thread_ids, events = [], []

    for batch in dataloader:
        inputs = _move_batch(batch, device)
        r_labels = batch["labels"].to(device)
        v_labels = batch["veracity_labels"].to(device)
        m_labels = batch["misinfo_labels"].to(device)

        outputs = model(**inputs)
        r_logits = outputs["rumour_logits"]
        v_logits = outputs["veracity_logits"]

        r_loss = rumour_criterion(r_logits, r_labels)
        has_veracity = (v_labels != IGNORE_VERACITY_INDEX).any()
        v_loss = veracity_criterion(v_logits, v_labels) if has_veracity else (v_logits.sum() * 0.0)
        loss = r_loss + loss_weight_veracity * v_loss

        bs = len(r_labels)
        total_loss += float(loss.item()) * bs
        total_r_loss += float(r_loss.item()) * bs
        total_v_loss += float(v_loss.item()) * bs
        n_samples += bs

        probs = MultiTaskUCTTT.compute_joint_probabilities(r_logits, v_logits)
        rp = probs["rumour_probs"].cpu().numpy()
        vp = probs["veracity_cond_probs"].cpu().numpy()
        fp = probs["four_class_probs"].cpu().numpy()
        mp = probs["misinfo_joint_prob"].cpu().numpy()

        r_np = r_labels.cpu().numpy()
        v_np = v_labels.cpu().numpy()
        m_np = m_labels.cpu().numpy()
        four_np = np.where(v_np == IGNORE_VERACITY_INDEX, 0, v_np + 1)

        r_targets.extend(r_np.tolist())
        r_preds.extend(np.argmax(rp, axis=-1).tolist())
        r_probs_pos.extend(rp[:, 1].tolist())
        v_targets_all.extend(v_np.tolist())
        v_cond_probs_all.extend(vp.tolist())
        four_targets.extend(four_np.tolist())
        four_preds.extend(np.argmax(fp, axis=-1).tolist())
        misinfo_targets.extend(m_np.tolist())
        misinfo_probs.extend(mp.tolist())
        thread_ids.extend(batch["thread_ids"])
        events.extend(batch["events"])

    denom = max(n_samples, 1)
    r_targets_arr = np.array(r_targets, dtype=np.int64)
    r_preds_arr = np.array(r_preds, dtype=np.int64)
    v_targets_arr = np.array(v_targets_all, dtype=np.int64)
    v_probs_arr = np.array(v_cond_probs_all, dtype=np.float64)
    four_targets_arr = np.array(four_targets, dtype=np.int64)
    four_preds_arr = np.array(four_preds, dtype=np.int64)
    m_targets_arr = np.array(misinfo_targets, dtype=np.int64)
    m_probs_arr = np.array(misinfo_probs, dtype=np.float64)

    rumour_metrics = compute_all_metrics(r_targets_arr, r_preds_arr, target_names=("Non-rumour", "Rumour"))
    four_class_metrics = compute_all_metrics(four_targets_arr, four_preds_arr, target_names=VERACITY_4CLASS_NAMES)

    # Veracity 3 lớp chỉ trên các luồng Rumour thật (v_target != -100)
    r_mask = v_targets_arr != IGNORE_VERACITY_INDEX
    if r_mask.any():
        v_y = v_targets_arr[r_mask]
        v_p = np.argmax(v_probs_arr[r_mask], axis=-1)
        veracity_3class_metrics = compute_all_metrics(v_y, v_p, target_names=VERACITY_3CLASS_NAMES)
    else:
        veracity_3class_metrics = None

    # Resolved Veracity: False (0) vs True (1) trên các tin đồn đã ngã ngũ (loại Unverified=2)
    res_mask = (v_targets_arr == 0) | (v_targets_arr == 1)
    if res_mask.any():
        res_y_false_pos = (v_targets_arr[res_mask] == 0).astype(np.int64)  # 1 = False (Misinformation), 0 = True
        p_false_rel = v_probs_arr[res_mask, 0] / np.clip(v_probs_arr[res_mask, 0] + v_probs_arr[res_mask, 1], 1e-8, None)
        resolved_veracity_metrics = compute_binary_prob_metrics(
            res_y_false_pos, p_false_rel, threshold=0.5, target_names=("True Rumour", "False (Misinformation)")
        )
    else:
        resolved_veracity_metrics = None

    # End-to-end Misinformation (False vs Rest trên toàn bộ 5,447 luồng)
    tuned_thresh = find_best_f1_threshold(m_targets_arr, m_probs_arr) if misinfo_threshold is None else misinfo_threshold
    misinfo_e2e_metrics = compute_binary_prob_metrics(
        m_targets_arr, m_probs_arr, threshold=tuned_thresh, target_names=MISINFO_BINARY_NAMES
    )

    predictions = [
        {
            "thread_id": str(thread_ids[i]),
            "event": str(events[i]),
            "rumour_true": int(r_targets_arr[i]),
            "veracity_true": int(v_targets_arr[i]),
            "four_class_true": int(four_targets_arr[i]),
            "misinfo_true": int(m_targets_arr[i]),
            "p_rumour": round(float(r_probs_pos[i]), 6),
            "p_false_given_rumour": round(float(v_probs_arr[i, 0]), 6),
            "p_true_given_rumour": round(float(v_probs_arr[i, 1]), 6),
            "p_unverified_given_rumour": round(float(v_probs_arr[i, 2]), 6),
            "p_misinfo_joint": round(float(m_probs_arr[i]), 6),
            "four_class_pred": int(four_preds_arr[i]),
            "misinfo_pred": int(m_probs_arr[i] >= tuned_thresh),
        }
        for i in range(len(thread_ids))
    ]

    return {
        "loss": total_loss / denom,
        "rumour_loss": total_r_loss / denom,
        "veracity_loss": total_v_loss / denom,
        "rumour_metrics": rumour_metrics,
        "veracity_3class_metrics": veracity_3class_metrics,
        "resolved_veracity_metrics": resolved_veracity_metrics,
        "misinfo_e2e_metrics": misinfo_e2e_metrics,
        "four_class_metrics": four_class_metrics,
        "tuned_misinfo_threshold": float(tuned_thresh),
        "predictions": predictions,
    }


def train_epoch_single_task(
    model: UserCredibilityTemporalTreeTransformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    target_key: str,
    device: torch.device,
    scheduler: Optional[Any] = None,
    clip_grad_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    n_samples = 0
    for batch in dataloader:
        inputs = _move_batch(batch, device)
        targets = batch[target_key].to(device)
        optimizer.zero_grad()
        logits = model(**inputs)
        loss = criterion(logits, targets)
        loss.backward()
        if clip_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)
        optimizer.step()
        bs = len(targets)
        total_loss += float(loss.item()) * bs
        n_samples += bs
    if scheduler is not None:
        scheduler.step()
    return total_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate_single_task(
    model: UserCredibilityTemporalTreeTransformer,
    dataloader: DataLoader,
    criterion: nn.Module,
    target_key: str,
    target_names: Tuple[str, ...],
    device: torch.device,
    is_binary_misinfo: bool = False,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_targets, all_probs, thread_ids, events = [], [], [], []
    for batch in dataloader:
        inputs = _move_batch(batch, device)
        targets = batch[target_key].to(device)
        logits = model(**inputs)
        loss = criterion(logits, targets)
        bs = len(targets)
        total_loss += float(loss.item()) * bs
        n_samples += bs
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_targets.extend(targets.cpu().numpy().tolist())
        thread_ids.extend(batch["thread_ids"])
        events.extend(batch["events"])

    y_true = np.array(all_targets, dtype=np.int64)
    probs_arr = np.array(all_probs, dtype=np.float64)
    if is_binary_misinfo:
        t = find_best_f1_threshold(y_true, probs_arr[:, 1]) if threshold is None else threshold
        metrics = compute_binary_prob_metrics(y_true, probs_arr[:, 1], threshold=t, target_names=target_names)
        preds = (probs_arr[:, 1] >= t).astype(np.int64)
    else:
        t = 0.5
        preds = np.argmax(probs_arr, axis=-1)
        metrics = compute_all_metrics(y_true, preds, target_names=target_names)

    predictions = [
        {
            "thread_id": str(thread_ids[i]),
            "event": str(events[i]),
            "target": int(y_true[i]),
            "pred": int(preds[i]),
            "probs": [round(float(x), 6) for x in probs_arr[i]],
        }
        for i in range(len(thread_ids))
    ]
    return {
        "loss": total_loss / max(n_samples, 1),
        "metrics": metrics,
        "threshold": float(t),
        "predictions": predictions,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Huấn luyện & Đánh giá Bài toán Phát hiện Thông tin Sai lệch (Misinformation / Veracity Detection)"
    )
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--embeddings_path", type=str, default=str(ROOT / "data/processed/text_embeddings_bert.pt"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "results/misinformation"))
    parser.add_argument(
        "--task",
        type=str,
        choices=["multitask", "veracity_3class", "misinfo_binary"],
        default="multitask",
        help="'multitask' (Rumour + Veracity 3-class + E2E Misinfo), 'veracity_3class' (chỉ Rumour), 'misinfo_binary' (False vs Rest)",
    )
    parser.add_argument(
        "--eval_protocol",
        type=str,
        choices=["loeo", "stratified_cv"],
        default="loeo",
        help="'loeo' (5-fold Leave-One-Event-Out) hoặc 'stratified_cv' (5-fold Stratified CV theo nhãn 4 lớp)",
    )
    parser.add_argument("--events_mode", type=str, choices=["5", "9"], default="5")
    parser.add_argument("--min_reactions", type=int, default=1)
    parser.add_argument("--no_user_credibility", action="store_true", default=False,
                        help="Tắt nhánh User Credibility để chạy đối chứng Multi-task TTT Baseline")
    parser.add_argument("--fusion_type", type=str, choices=["gated", "concat", "additive"], default="gated")
    parser.add_argument("--use_interaction_features", action="store_true", default=False,
                        help="Bổ sung 3 đặc trưng ngữ cảnh tương tác (log_delta_t_min, cos_sim_to_root, is_self_reply)")
    parser.add_argument("--use_stance", action="store_true", default=False,
                        help="Bổ sung 5 tín hiệu thái độ & cảm xúc Gated (support/deny/query/emotion/comment)")
    parser.add_argument("--nli_path", type=str, default=None,
                        help="Đường dẫn tới nli_stance_scores.pt (DeBERTa-v3-FEVER): khi truyền sẽ thay regex stance bằng 5-d NLI + Credibility-Weighted Debunking")
    parser.add_argument("--loss_weight_veracity", type=float, default=1.0,
                        help="Trọng số lambda của Veracity loss trong Multi-task: L = L_rumour + lambda * L_veracity")
    parser.add_argument("--veracity_weight_mode", type=str, choices=["sqrt", "balanced", "none"], default="sqrt",
                        help="Chiến lược cân bằng lớp cho Veracity/Misinformation loss (mặc định 'sqrt')")
    parser.add_argument("--use_focal_loss", action="store_true", default=False,
                        help="Dùng Focal Loss (gamma=2.0) cho đầu ra Veracity/Misinformation")
    parser.add_argument("--pretrained_ucttt_dir", type=str, default=None,
                        help="Tùy chọn: thư mục chứa checkpoint Stage-1 ucttt_fold_<k>.pt để warm-start backbone")
    parser.add_argument("--checkpoint_criterion", type=str, choices=["loss_stabilize", "min_loss", "max_f1"], default="max_f1")
    parser.add_argument("--stabilize_threshold", type=float, default=0.015)
    parser.add_argument("--val_ratio", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4.2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--veracity_dropout", type=float, default=0.3)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--nhead", type=int, default=12)
    parser.add_argument("--num_tree_layers", type=int, default=6)
    parser.add_argument("--num_time_windows", type=int, default=8)
    parser.add_argument("--window_mode", type=str, default="fixed_posts", choices=["fixed_posts", "fixed_windows"])
    parser.add_argument("--window_size", type=int, default=8)
    parser.add_argument("--window_aggregation", type=str, default="cumulative", choices=["cumulative", "disjoint"])
    parser.add_argument("--gru_hidden_dim", type=int, default=128)
    parser.add_argument("--fc_hidden_dim", type=int, default=600)
    parser.add_argument("--veracity_hidden_dim", type=int, default=384)
    parser.add_argument("--user_input_dim", type=int, default=12)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=str, default="all")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_checkpoints", action="store_true", default=True)
    return parser.parse_args()


def build_folds(threads: List[Dict[str, Any]], protocol: str, val_ratio: float, seed: int) -> List[Dict[str, Any]]:
    if protocol == "loeo":
        events_in_data = sorted(list(set(th["event"] for th in threads)))
        folds = []
        for idx, test_ev in enumerate(events_in_data):
            test_threads = [th for th in threads if th["event"] == test_ev]
            other_threads = [th for th in threads if th["event"] != test_ev]
            train_threads, val_threads = stratified_split_by_key(
                other_threads, val_ratio=val_ratio, seed=seed + idx, key_fn=extract_four_class_label
            )
            folds.append({
                "fold_idx": idx,
                "fold_name": test_ev,
                "train_threads": train_threads,
                "val_threads": val_threads,
                "test_threads": test_threads,
            })
        return folds

    # Stratified 5-fold CV theo nhãn 4 lớp (Non-rumour / False / True / Unverified)
    y4 = np.array([extract_four_class_label(th) for th in threads], dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for idx, (trainval_idx, test_idx) in enumerate(skf.split(np.zeros(len(threads)), y4)):
        test_threads = [threads[i] for i in test_idx]
        trainval_threads = [threads[i] for i in trainval_idx]
        train_threads, val_threads = stratified_split_by_key(
            trainval_threads, val_ratio=val_ratio, seed=seed + idx, key_fn=extract_four_class_label
        )
        folds.append({
            "fold_idx": idx,
            "fold_name": f"stratified_fold_{idx}",
            "train_threads": train_threads,
            "val_threads": val_threads,
            "test_threads": test_threads,
        })
    return folds


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    use_user = not args.no_user_credibility
    nli_scores = None
    use_nli = False
    if args.nli_path and os.path.exists(args.nli_path):
        from src.data.misinfo_features import load_nli_scores
        nli_scores = load_nli_scores(args.nli_path)
        use_nli = True
        args.use_stance = True
    effective_user_dim = args.user_input_dim + (INTERACTION_DIM if args.use_interaction_features else 0)
    backbone_tag = "ucttt" if use_user else "ttt"
    variant_suffix = (
        ("_ctx" if args.use_interaction_features else "")
        + ("_nli" if use_nli else ("_stance" if args.use_stance else ""))
    )
    run_tag = f"{args.task}_{backbone_tag}_{args.fusion_type}{variant_suffix}_{args.eval_protocol}_e{args.events_mode}"

    print("=" * 84)
    print(f" MISINFORMATION & VERACITY DETECTION BENCHMARK [{run_tag}]")
    print("=" * 84)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.type == 'cuda' else 'CPU'})")
    print(f"Task: {args.task} | Protocol: {args.eval_protocol} | Backbone: {backbone_tag.upper()} (user={use_user}, dim={effective_user_dim})")
    print(f"Features: Context3D={args.use_interaction_features} | Stance5D={args.use_stance} | RealNLI={use_nli} ({len(nli_scores) if nli_scores else 0} pairs) | WeightMode={args.veracity_weight_mode} | Focal={args.use_focal_loss}")

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = str(ROOT / "results/checkpoints/misinformation")
    os.makedirs(ckpt_dir, exist_ok=True)

    with open(args.data_path, "rb") as f:
        threads = pickle.load(f)
    embeddings = torch.load(args.embeddings_path, weights_only=False)

    if args.events_mode == "5":
        threads = [th for th in threads if th["event"] in PHEME_5_EVENTS]
    if args.min_reactions > 0:
        threads = [th for th in threads if len(th.get("reactions", [])) >= args.min_reactions]

    if args.task == "veracity_3class":
        threads = [th for th in threads if extract_veracity_label(th) != IGNORE_VERACITY_INDEX]
        print(f"Lọc riêng tập Rumour cho veracity_3class: {len(threads):,} threads.")

    dist = summarize_veracity_distribution(threads)
    print(f"Phân bố dữ liệu ({dist['total_threads']:,} threads, {dist['total_rumours']:,} rumours): {dist['overall']}")

    folds = build_folds(threads, protocol=args.eval_protocol, val_ratio=args.val_ratio, seed=args.seed)
    selected_folds = (
        list(range(len(folds)))
        if args.folds == "all"
        else [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    )

    sample_emb = next(iter(embeddings.values()))
    text_dim = int(sample_emb.shape[0]) if torch.is_tensor(sample_emb) else 768

    all_fold_results = []
    all_predictions = []
    total_start = time.time()

    for fold in folds:
        fold_idx = fold["fold_idx"]
        if fold_idx not in selected_folds:
            continue

        fold_name = fold["fold_name"]
        train_threads = fold["train_threads"]
        val_threads = fold["val_threads"]
        test_threads = fold["test_threads"]

        print("\n" + "-" * 74)
        print(f">>> FOLD {fold_idx + 1}/{len(folds)} [{fold_name}] | Train={len(train_threads)}, Val={len(val_threads)}, Test={len(test_threads)}")

        ds_kwargs = dict(
            num_windows=args.num_time_windows,
            window_size=args.window_size,
            window_mode=args.window_mode,
            use_stance=args.use_stance,
            use_interaction_features=args.use_interaction_features,
            nli_scores=nli_scores,
        )
        train_loader = DataLoader(PHEMETreeDataset(train_threads, embeddings, **ds_kwargs), batch_size=args.batch_size, shuffle=True, collate_fn=collate_tree_batch)
        val_loader = DataLoader(PHEMETreeDataset(val_threads, embeddings, **ds_kwargs), batch_size=args.batch_size, shuffle=False, collate_fn=collate_tree_batch)
        test_loader = DataLoader(PHEMETreeDataset(test_threads, embeddings, **ds_kwargs), batch_size=args.batch_size, shuffle=False, collate_fn=collate_tree_batch)

        ckpt_path = os.path.join(ckpt_dir, f"{run_tag}_fold_{fold_idx}.pt")
        early_stopping = EarlyStopping(
            patience=args.patience,
            mode=args.checkpoint_criterion,
            stabilize_threshold=args.stabilize_threshold,
            save_path=ckpt_path if args.save_checkpoints else None,
        )
        fold_start = time.time()

        if args.task == "multitask":
            model = MultiTaskUCTTT(
                text_input_dim=text_dim,
                user_input_dim=effective_user_dim,
                d_model=args.d_model,
                nhead=args.nhead,
                num_tree_layers=args.num_tree_layers,
                num_time_windows=args.num_time_windows,
                gru_hidden_dim=args.gru_hidden_dim,
                fc_hidden_dim=args.fc_hidden_dim,
                veracity_hidden_dim=args.veracity_hidden_dim,
                num_veracity_classes=3,
                use_user_credibility=use_user,
                fusion_type=args.fusion_type,
                window_aggregation=args.window_aggregation,
                dropout=args.dropout,
                veracity_dropout=args.veracity_dropout,
                use_stance=args.use_stance,
            ).to(device)

            if args.pretrained_ucttt_dir:
                cand = os.path.join(args.pretrained_ucttt_dir, f"ucttt_fold_{fold_idx}.pt")
                if os.path.exists(cand):
                    info = model.load_pretrained_rumour_backbone(cand, strict=False)
                    print(f"    [Warm-start] Loaded {cand} (missing={info['missing']}, unexpected={info['unexpected']})")

            rumour_criterion = nn.CrossEntropyLoss()
            train_v_labels = [extract_veracity_label(th) for th in train_threads]
            v_weights = compute_class_weights(train_v_labels, num_classes=3, mode=args.veracity_weight_mode)
            if v_weights is not None:
                v_weights = v_weights.to(device)
            if args.use_focal_loss:
                veracity_criterion = FocalLoss(weight=v_weights, gamma=2.0, ignore_index=IGNORE_VERACITY_INDEX)
            else:
                veracity_criterion = nn.CrossEntropyLoss(weight=v_weights, ignore_index=IGNORE_VERACITY_INDEX)

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

            best_val_thresh = 0.5
            for epoch in range(1, args.epochs + 1):
                tr = train_epoch_multitask(
                    model, train_loader, optimizer, rumour_criterion, veracity_criterion,
                    args.loss_weight_veracity, device, scheduler=scheduler,
                )
                val = evaluate_multitask(
                    model, val_loader, rumour_criterion, veracity_criterion,
                    args.loss_weight_veracity, device, misinfo_threshold=None,
                )
                val_r_f1 = val["rumour_metrics"]["macro_f1"]
                val_v_f1 = val["veracity_3class_metrics"]["macro_f1"] if val["veracity_3class_metrics"] else 0.0
                val_m_f1 = val["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"]
                # Điểm tổng hợp ưu tiên Veracity + Rumour cân bằng cho chọn checkpoint max_f1
                joint_f1 = 0.5 * val_r_f1 + 0.5 * val_v_f1
                score = val["loss"] if args.checkpoint_criterion in ("loss_stabilize", "min_loss") else joint_f1
                improved = early_stopping(score, model, epoch=epoch)
                if improved:
                    best_val_thresh = val["tuned_misinfo_threshold"]

                if epoch % 5 == 0 or improved or epoch == args.epochs:
                    mark = "*" if improved else " "
                    print(
                        f"  Ep {epoch:02d}/{args.epochs:02d} {mark} | TrLoss={tr['loss']:.4f} | "
                        f"ValLoss={val['loss']:.4f} | R-F1={val_r_f1:.4f} | V3-F1={val_v_f1:.4f} | Misinfo-F1={val_m_f1:.4f}"
                    )
                if early_stopping.early_stop:
                    print(f"  [EarlyStop] Stop ep {epoch} -> Best ep {early_stopping.best_epoch}")
                    break

            early_stopping.load_best_weights(model)
            # Chốt lại ngưỡng Misinformation tối ưu trên tập Validation từ best weights
            val_best = evaluate_multitask(
                model, val_loader, rumour_criterion, veracity_criterion,
                args.loss_weight_veracity, device, misinfo_threshold=None,
            )
            best_val_thresh = val_best["tuned_misinfo_threshold"]

            test_res = evaluate_multitask(
                model, test_loader, rumour_criterion, veracity_criterion,
                args.loss_weight_veracity, device, misinfo_threshold=best_val_thresh,
            )
            fold_time = time.time() - fold_start
            print(f"  >>> TEST [{fold_name}] (Best Ep {early_stopping.best_epoch}, {fold_time:.1f}s):")
            print("    [Stage 1 - Rumour Detection]")
            print_metrics_summary(test_res["rumour_metrics"], prefix="      ")
            if test_res["veracity_3class_metrics"]:
                print("    [Stage 2 - Veracity 3-Class (False / True / Unverified)]")
                print_metrics_summary(test_res["veracity_3class_metrics"], prefix="      ")
            if test_res["resolved_veracity_metrics"]:
                print("    [Stage 2b - Resolved Veracity (False vs True)]")
                print_metrics_summary(test_res["resolved_veracity_metrics"], prefix="      ")
            print(f"    [End-to-End - Misinformation Detection (val_thresh={best_val_thresh:.3f})]")
            print_metrics_summary(test_res["misinfo_e2e_metrics"], prefix="      ")

            all_fold_results.append({
                "fold_idx": fold_idx,
                "fold_name": fold_name,
                "best_epoch": early_stopping.best_epoch,
                "val_tuned_misinfo_threshold": best_val_thresh,
                "rumour_metrics": test_res["rumour_metrics"],
                "veracity_3class_metrics": test_res["veracity_3class_metrics"],
                "resolved_veracity_metrics": test_res["resolved_veracity_metrics"],
                "misinfo_e2e_metrics": test_res["misinfo_e2e_metrics"],
                "four_class_metrics": test_res["four_class_metrics"],
                "training_time_seconds": round(fold_time, 2),
            })
            all_predictions.extend(test_res["predictions"])

        else:
            # Single-task: veracity_3class (3 lớp trên Rumours) hoặc misinfo_binary (2 lớp trên toàn bộ 5,447 luồng)
            is_bin = args.task == "misinfo_binary"
            num_cls = 2 if is_bin else 3
            target_key = "misinfo_labels" if is_bin else "veracity_labels"
            target_names = MISINFO_BINARY_NAMES if is_bin else VERACITY_3CLASS_NAMES

            model = UserCredibilityTemporalTreeTransformer(
                text_input_dim=text_dim,
                user_input_dim=effective_user_dim,
                d_model=args.d_model,
                nhead=args.nhead,
                num_tree_layers=args.num_tree_layers,
                num_time_windows=args.num_time_windows,
                gru_hidden_dim=args.gru_hidden_dim,
                fc_hidden_dim=args.fc_hidden_dim,
                num_classes=num_cls,
                use_user_credibility=use_user,
                fusion_type=args.fusion_type,
                window_aggregation=args.window_aggregation,
                dropout=args.dropout,
                use_stance=args.use_stance,
            ).to(device)

            train_lbls = [extract_misinformation_binary_label(th) if is_bin else extract_veracity_label(th) for th in train_threads]
            cls_w = compute_class_weights(train_lbls, num_classes=num_cls, mode=args.veracity_weight_mode)
            if cls_w is not None:
                cls_w = cls_w.to(device)
            criterion = FocalLoss(weight=cls_w, gamma=2.0) if args.use_focal_loss else nn.CrossEntropyLoss(weight=cls_w)

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

            for epoch in range(1, args.epochs + 1):
                tr_loss = train_epoch_single_task(model, train_loader, optimizer, criterion, target_key, device, scheduler=scheduler)
                val_res = evaluate_single_task(model, val_loader, criterion, target_key, target_names, device, is_binary_misinfo=is_bin)
                val_score = val_res["metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] if is_bin else val_res["metrics"]["macro_f1"]
                score = val_res["loss"] if args.checkpoint_criterion in ("loss_stabilize", "min_loss") else val_score
                improved = early_stopping(score, model, epoch=epoch)
                if epoch % 5 == 0 or improved or epoch == args.epochs:
                    mark = "*" if improved else " "
                    print(f"  Ep {epoch:02d}/{args.epochs:02d} {mark} | TrLoss={tr_loss:.4f} | ValLoss={val_res['loss']:.4f} | ValScore={val_score:.4f}")
                if early_stopping.early_stop:
                    break

            early_stopping.load_best_weights(model)
            val_best = evaluate_single_task(model, val_loader, criterion, target_key, target_names, device, is_binary_misinfo=is_bin)
            test_res = evaluate_single_task(
                model, test_loader, criterion, target_key, target_names, device,
                is_binary_misinfo=is_bin, threshold=val_best["threshold"] if is_bin else None,
            )
            fold_time = time.time() - fold_start
            print(f"  >>> TEST [{fold_name}] (Best Ep {early_stopping.best_epoch}, {fold_time:.1f}s):")
            print_metrics_summary(test_res["metrics"], prefix="      ")

            all_fold_results.append({
                "fold_idx": fold_idx,
                "fold_name": fold_name,
                "best_epoch": early_stopping.best_epoch,
                "threshold": val_best["threshold"],
                "metrics": test_res["metrics"],
                "training_time_seconds": round(fold_time, 2),
            })
            all_predictions.extend(test_res["predictions"])

    # Tổng hợp Pooled & Mean metrics
    total_time = time.time() - total_start
    summary: Dict[str, Any] = {
        "run_tag": run_tag,
        "task": args.task,
        "eval_protocol": args.eval_protocol,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_distribution": dist,
        "hyperparameters": {
            "use_user_credibility": use_user,
            "user_input_dim": effective_user_dim,
            "fusion_type": args.fusion_type,
            "use_interaction_features": args.use_interaction_features,
            "use_stance": args.use_stance,
            "loss_weight_veracity": args.loss_weight_veracity,
            "veracity_weight_mode": args.veracity_weight_mode,
            "use_focal_loss": args.use_focal_loss,
            "checkpoint_criterion": args.checkpoint_criterion,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_tree_layers": args.num_tree_layers,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "seed": args.seed,
        },
        "folds": all_fold_results,
        "total_time_seconds": round(total_time, 2),
    }

    if args.task == "multitask" and all_predictions:
        r_y = np.array([p["rumour_true"] for p in all_predictions])
        r_hat = np.array([1 if p["p_rumour"] >= 0.5 else 0 for p in all_predictions])
        v_y_all = np.array([p["veracity_true"] for p in all_predictions])
        v_probs = np.array([[p["p_false_given_rumour"], p["p_true_given_rumour"], p["p_unverified_given_rumour"]] for p in all_predictions])
        f_y = np.array([p["four_class_true"] for p in all_predictions])
        f_hat = np.array([p["four_class_pred"] for p in all_predictions])
        m_y = np.array([p["misinfo_true"] for p in all_predictions])
        m_p = np.array([p["p_misinfo_joint"] for p in all_predictions])
        m_hat = np.array([p["misinfo_pred"] for p in all_predictions])

        r_mask = v_y_all != IGNORE_VERACITY_INDEX
        res_mask = (v_y_all == 0) | (v_y_all == 1)
        p_false_rel = v_probs[res_mask, 0] / np.clip(v_probs[res_mask, 0] + v_probs[res_mask, 1], 1e-8, None)

        pooled_misinfo_at_fold_thresh = compute_all_metrics(m_y, m_hat, target_names=MISINFO_BINARY_NAMES)
        pooled_misinfo_prob = compute_binary_prob_metrics(m_y, m_p, threshold=0.5, target_names=MISINFO_BINARY_NAMES)
        pooled_misinfo_at_fold_thresh["auroc"] = pooled_misinfo_prob["auroc"]
        pooled_misinfo_at_fold_thresh["auprc"] = pooled_misinfo_prob["auprc"]

        summary["pooled"] = {
            "rumour": compute_all_metrics(r_y, r_hat, target_names=("Non-rumour", "Rumour")),
            "veracity_3class": compute_all_metrics(v_y_all[r_mask], np.argmax(v_probs[r_mask], axis=-1), target_names=VERACITY_3CLASS_NAMES),
            "resolved_veracity": compute_binary_prob_metrics(
                (v_y_all[res_mask] == 0).astype(np.int64), p_false_rel, threshold=0.5, target_names=("True Rumour", "False (Misinformation)")
            ),
            "misinfo_e2e_fold_val_thresh": pooled_misinfo_at_fold_thresh,
            "misinfo_e2e_thresh_0.5": pooled_misinfo_prob,
            "four_class": compute_all_metrics(f_y, f_hat, target_names=VERACITY_4CLASS_NAMES),
        }

        def _mean_std(vals):
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals))} if vals else None

        summary["mean_all_folds"] = {
            "rumour_macro_f1": _mean_std([f["rumour_metrics"]["macro_f1"] for f in all_fold_results]),
            "veracity_3class_macro_f1": _mean_std([f["veracity_3class_metrics"]["macro_f1"] for f in all_fold_results if f["veracity_3class_metrics"]]),
            "resolved_veracity_macro_f1": _mean_std([f["resolved_veracity_metrics"]["macro_f1"] for f in all_fold_results if f["resolved_veracity_metrics"]]),
            "misinfo_e2e_auroc": _mean_std([f["misinfo_e2e_metrics"]["auroc"] for f in all_fold_results if f["misinfo_e2e_metrics"]["auroc"] is not None]),
            "misinfo_e2e_auprc": _mean_std([f["misinfo_e2e_metrics"]["auprc"] for f in all_fold_results if f["misinfo_e2e_metrics"]["auprc"] is not None]),
            "misinfo_e2e_false_f1": _mean_std([f["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] for f in all_fold_results]),
            "four_class_macro_f1": _mean_std([f["four_class_metrics"]["macro_f1"] for f in all_fold_results]),
        }

        if args.eval_protocol == "loeo":
            f4 = [f for f in all_fold_results if f["fold_name"] in PHEME_4_RESOLVED_EVENTS]
            if f4:
                summary["mean_4_resolved_events_excl_ferguson"] = {
                    "note": "Loại Ferguson khỏi trung bình Veracity vì Ferguson chỉ có 6 False / 10 True (241 Unverified).",
                    "veracity_3class_macro_f1": _mean_std([f["veracity_3class_metrics"]["macro_f1"] for f in f4 if f["veracity_3class_metrics"]]),
                    "resolved_veracity_macro_f1": _mean_std([f["resolved_veracity_metrics"]["macro_f1"] for f in f4 if f["resolved_veracity_metrics"]]),
                    "misinfo_e2e_auroc": _mean_std([f["misinfo_e2e_metrics"]["auroc"] for f in f4 if f["misinfo_e2e_metrics"]["auroc"] is not None]),
                    "misinfo_e2e_false_f1": _mean_std([f["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] for f in f4]),
                }
    elif all_predictions:
        is_bin = args.task == "misinfo_binary"
        y_all = np.array([p["target"] for p in all_predictions])
        hat_all = np.array([p["pred"] for p in all_predictions])
        probs_all = np.array([p["probs"] for p in all_predictions])
        if is_bin:
            pooled = compute_all_metrics(y_all, hat_all, target_names=MISINFO_BINARY_NAMES)
            prob_m = compute_binary_prob_metrics(y_all, probs_all[:, 1], threshold=0.5, target_names=MISINFO_BINARY_NAMES)
            pooled["auroc"] = prob_m["auroc"]
            pooled["auprc"] = prob_m["auprc"]
            summary["pooled"] = pooled
        else:
            summary["pooled"] = compute_all_metrics(y_all, hat_all, target_names=VERACITY_3CLASS_NAMES)
        summary["mean_all_folds"] = {
            "macro_f1": {
                "mean": float(np.mean([f["metrics"]["macro_f1"] for f in all_fold_results])),
                "std": float(np.std([f["metrics"]["macro_f1"] for f in all_fold_results])),
            }
        }

    res_path = os.path.join(args.output_dir, f"{run_tag}_results.json")
    pred_path = os.path.join(args.output_dir, f"{run_tag}_predictions.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 84)
    print(f" HOÀN TẤT [{run_tag}] trong {total_time:.1f}s ({total_time/60:.2f} phút)")
    if args.task == "multitask" and "pooled" in summary:
        p = summary["pooled"]
        print(f"  [Pooled] Stage 1 Rumour Macro-F1     : {p['rumour']['macro_f1']*100:.2f}% (Acc {p['rumour']['accuracy']*100:.2f}%)")
        print(f"  [Pooled] Stage 2 Veracity 3-class F1 : {p['veracity_3class']['macro_f1']*100:.2f}% (Acc {p['veracity_3class']['accuracy']*100:.2f}%)")
        print(f"  [Pooled] Stage 2b False vs True F1   : {p['resolved_veracity']['macro_f1']*100:.2f}% (AUROC {p['resolved_veracity']['auroc']:.4f})")
        print(f"  [Pooled] E2E Misinfo (5,447 threads) : False-F1 {p['misinfo_e2e_fold_val_thresh']['class_metrics'][MISINFO_BINARY_NAMES[1]]['f1']*100:.2f}% | AUROC {p['misinfo_e2e_fold_val_thresh']['auroc']:.4f} | AUPRC {p['misinfo_e2e_fold_val_thresh']['auprc']:.4f}")
        print(f"  [Pooled] Unified 4-Class Macro-F1    : {p['four_class']['macro_f1']*100:.2f}% (Acc {p['four_class']['accuracy']*100:.2f}%)")
    print(f"  Results saved to: {res_path}")
    print("=" * 84)


if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    main()
