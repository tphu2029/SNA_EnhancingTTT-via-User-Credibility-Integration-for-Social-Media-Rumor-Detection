"""Huấn luyện End-to-End Fine-tuning: Credibility-Filtered Evidence Transformer (CF-Twitter-RoBERTa + SNA Gate).

Mở khóa hoàn toàn Token-level Encoder (cardiffnlp/twitter-roberta-base hoặc microsoft/deberta-v3-base)
trên đầu vào chọn lọc bằng Mạng Xã Hội + NLI:
  [CLAIM (@author, Verified, followers)] + [Top-5 Evidence Replies (DEBUNK/CONFIRM/REPLY)]
  + Gated Fusion với 48 đặc trưng SNA (User Credibility + Structural Virality + NLI Crowd-Debunking).

Chạy song song cả 2 giao thức chuẩn trên 2 GPU T4 Kaggle (~15-20 phút tổng cộng):
  - GPU 0: --eval_protocol stratified_cv (Giám sát trong sự kiện — chuẩn BiGCN AAAI 2020)
  - GPU 1: --eval_protocol loeo          (Sự kiện mới hoàn toàn — chuẩn Kochkina COLING 2018)

Đầu ra tương thích 100% với Demo 2 Tầng (demo/app.py & demo/inference_engine.py).
"""
import argparse
import json
import math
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_misinformation import (
    PHEME_4_RESOLVED_EVENTS,
    PHEME_5_EVENTS,
    build_folds,
    compute_class_weights,
)
from experiments.train_stage2_misinfo import compute_topk_ranking_metrics
from src.data.misinfo_features import (
    SNA_WITH_NLI_NAMES,
    extract_misinfo_thread_features,
    load_nli_scores,
)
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
from src.models.cf_evidence_transformer import (
    CredibilityFilteredEvidenceNet,
    compute_disentanglement_ortho_loss,
    format_credibility_filtered_thread,
)
from src.utils.metrics import (
    compute_all_metrics,
    compute_binary_prob_metrics,
    find_best_f1_threshold,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


IGNORE_EVENT_INDEX = -100


class CFEvidenceDataset(Dataset):
    """Pre-tokenized dataset siêu nhanh (không re-tokenize mỗi epoch)."""

    def __init__(
        self,
        encodings: Dict[str, torch.Tensor],
        sna_matrix: np.ndarray,
        r_labels: np.ndarray,
        v_labels: np.ndarray,
        m_labels: np.ndarray,
        thread_ids: List[str],
        events: List[str],
        event_ids: Optional[np.ndarray] = None,
    ):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.sna = torch.from_numpy(np.asarray(sna_matrix, dtype=np.float32))
        self.r_labels = torch.from_numpy(np.asarray(r_labels, dtype=np.int64))
        self.v_labels = torch.from_numpy(np.asarray(v_labels, dtype=np.int64))
        self.m_labels = torch.from_numpy(np.asarray(m_labels, dtype=np.int64))
        if event_ids is None:
            event_ids = np.full(len(thread_ids), IGNORE_EVENT_INDEX, dtype=np.int64)
        self.event_ids = torch.from_numpy(np.asarray(event_ids, dtype=np.int64))
        self.thread_ids = thread_ids
        self.events = events

    def __len__(self) -> int:
        return len(self.thread_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "sna_features": self.sna[idx],
            "r_label": self.r_labels[idx],
            "v_label": self.v_labels[idx],
            "m_label": self.m_labels[idx],
            "event_id": self.event_ids[idx],
            "thread_id": self.thread_ids[idx],
            "event": self.events[idx],
        }


def make_warmup_cosine_scheduler(optimizer, num_warmup_steps: int, num_training_steps: int):
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def dann_grl_lambda(progress: float, max_lambda: float) -> float:
    """Lịch tăng dần trơn DANN: λ(p) = λ_max * (2 / (1 + exp(-10*p)) - 1), p ∈ [0, 1]."""
    p = min(max(float(progress), 0.0), 1.0)
    return float(max_lambda) * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)


def train_one_epoch_cf(
    model: CredibilityFilteredEvidenceNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    r_crit: nn.Module,
    v_crit: nn.Module,
    loss_weight_v: float,
    grad_accum_steps: int,
    device: torch.device,
    ev_crit: Optional[nn.Module] = None,
    event_adv_lambda: float = 0.0,
    event_loss_weight: float = 0.2,
    event_ortho_weight: float = 0.1,
    epoch_idx: int = 0,
    total_epochs: int = 1,
) -> float:
    model.train()
    use_amp = device.type == "cuda"
    use_adv = bool(getattr(model, "use_event_adversarial", False)) and (ev_crit is not None)
    total_loss = 0.0
    n_samples = 0
    optimizer.zero_grad()
    num_batches = max(len(loader), 1)

    for step, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        sna = batch["sna_features"].to(device, non_blocking=True)
        r_y = batch["r_label"].to(device, non_blocking=True)
        v_y = batch["v_label"].to(device, non_blocking=True)
        ev_y = batch["event_id"].to(device, non_blocking=True) if use_adv else None

        prog = (float(epoch_idx) + float(step - 1) / float(num_batches)) / float(max(total_epochs, 1))
        cur_grl = dann_grl_lambda(prog, event_adv_lambda) if use_adv else 0.0

        def _compute_batch_loss():
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sna_features=sna,
                grl_lambda=cur_grl,
            )
            r_loss = r_crit(out["rumour_logits"], r_y)
            has_v = (v_y != IGNORE_VERACITY_INDEX).any()
            v_loss = v_crit(out["veracity_logits"], v_y) if has_v else (out["veracity_logits"].sum() * 0.0)
            total_b = r_loss + loss_weight_v * v_loss
            if use_adv and ev_y is not None and (ev_y != IGNORE_EVENT_INDEX).any():
                l_adv = ev_crit(out["adv_event_logits"], ev_y)
                l_spec = ev_crit(out["spec_event_logits"], ev_y)
                l_ortho = compute_disentanglement_ortho_loss(out["z_inv"], out["z_evt"])
                total_b = total_b + event_loss_weight * (l_adv + l_spec) + event_ortho_weight * l_ortho
            return total_b / grad_accum_steps

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = _compute_batch_loss()
            scaler.scale(loss).backward()
        else:
            loss = _compute_batch_loss()
            loss.backward()

        bs = len(r_y)
        total_loss += float(loss.item()) * grad_accum_steps * bs
        n_samples += bs

        if step % grad_accum_steps == 0 or step == len(loader):
            if use_amp:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

    return total_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate_cf(
    model: CredibilityFilteredEvidenceNet,
    loader: DataLoader,
    r_crit: nn.Module,
    v_crit: nn.Module,
    loss_weight_v: float,
    device: torch.device,
    misinfo_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    model.eval()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    n_samples = 0

    r_targets, r_preds, r_probs_pos = [], [], []
    v_targets_all, v_probs_all = [], []
    four_targets, four_preds = [], []
    m_targets, m_probs = [], []
    thread_ids, events = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        sna = batch["sna_features"].to(device, non_blocking=True)
        r_y = batch["r_label"].to(device, non_blocking=True)
        v_y = batch["v_label"].to(device, non_blocking=True)
        m_y = batch["m_label"].to(device, non_blocking=True)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, sna_features=sna)
                r_loss = r_crit(out["rumour_logits"].float(), r_y)
                has_v = (v_y != IGNORE_VERACITY_INDEX).any()
                v_loss = v_crit(out["veracity_logits"].float(), v_y) if has_v else (out["veracity_logits"].float().sum() * 0.0)
                loss = r_loss + loss_weight_v * v_loss
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, sna_features=sna)
            r_loss = r_crit(out["rumour_logits"], r_y)
            has_v = (v_y != IGNORE_VERACITY_INDEX).any()
            v_loss = v_crit(out["veracity_logits"], v_y) if has_v else (out["veracity_logits"].sum() * 0.0)
            loss = r_loss + loss_weight_v * v_loss

        bs = len(r_y)
        total_loss += float(loss.item()) * bs
        n_samples += bs

        probs = CredibilityFilteredEvidenceNet.compute_joint_probabilities(
            out["rumour_logits"].float(), out["veracity_logits"].float()
        )
        rp = probs["rumour_probs"].cpu().numpy()
        vp = probs["veracity_cond_probs"].cpu().numpy()
        fp = probs["four_class_probs"].cpu().numpy()
        mp = probs["misinfo_joint_prob"].cpu().numpy()

        r_np = r_y.cpu().numpy()
        v_np = v_y.cpu().numpy()
        m_np = m_y.cpu().numpy()
        four_np = np.where(v_np == IGNORE_VERACITY_INDEX, 0, v_np + 1)

        r_targets.extend(r_np.tolist())
        r_preds.extend(np.argmax(rp, axis=-1).tolist())
        r_probs_pos.extend(rp[:, 1].tolist())
        v_targets_all.extend(v_np.tolist())
        v_probs_all.extend(vp.tolist())
        four_targets.extend(four_np.tolist())
        four_preds.extend(np.argmax(fp, axis=-1).tolist())
        m_targets.extend(m_np.tolist())
        m_probs.extend(mp.tolist())
        thread_ids.extend(batch["thread_id"])
        events.extend(batch["event"])

    r_arr = np.array(r_targets, dtype=np.int64)
    r_hat = np.array(r_preds, dtype=np.int64)
    v_arr = np.array(v_targets_all, dtype=np.int64)
    vp_arr = np.array(v_probs_all, dtype=np.float64)
    f_arr = np.array(four_targets, dtype=np.int64)
    f_hat = np.array(four_preds, dtype=np.int64)
    m_arr = np.array(m_targets, dtype=np.int64)
    mp_arr = np.array(m_probs, dtype=np.float64)

    r_metrics = compute_all_metrics(r_arr, r_hat, ("Non-rumour", "Rumour"))
    f4_metrics = compute_all_metrics(f_arr, f_hat, VERACITY_4CLASS_NAMES)

    r_mask = v_arr != IGNORE_VERACITY_INDEX
    v3_metrics = compute_all_metrics(v_arr[r_mask], np.argmax(vp_arr[r_mask], axis=-1), VERACITY_3CLASS_NAMES) if r_mask.any() else None

    res_mask = (v_arr == 0) | (v_arr == 1)
    if res_mask.any():
        p_false_rel = vp_arr[res_mask, 0] / np.clip(vp_arr[res_mask, 0] + vp_arr[res_mask, 1], 1e-8, None)
        res_metrics = compute_binary_prob_metrics(
            (v_arr[res_mask] == 0).astype(np.int64), p_false_rel, 0.5, ("True Rumour", "False (Misinformation)")
        )
    else:
        res_metrics = None

    tuned_t = find_best_f1_threshold(m_arr, mp_arr) if misinfo_threshold is None else misinfo_threshold
    m_metrics = compute_binary_prob_metrics(m_arr, mp_arr, tuned_t, MISINFO_BINARY_NAMES)

    predictions = [
        {
            "thread_id": str(thread_ids[i]),
            "event": str(events[i]),
            "rumour_true": int(r_arr[i]),
            "veracity_true": int(v_arr[i]),
            "four_class_true": int(f_arr[i]),
            "misinfo_true": int(m_arr[i]),
            "p_rumour": round(float(r_probs_pos[i]), 6),
            "p_false_given_rumour": round(float(vp_arr[i, 0]), 6),
            "p_true_given_rumour": round(float(vp_arr[i, 1]), 6),
            "p_unverified_given_rumour": round(float(vp_arr[i, 2]), 6),
            "p_misinfo_joint": round(float(mp_arr[i]), 6),
            "four_class_pred": int(f_hat[i]),
            "misinfo_pred": int(mp_arr[i] >= tuned_t),
        }
        for i in range(len(thread_ids))
    ]
    return {
        "loss": total_loss / max(n_samples, 1),
        "rumour_metrics": r_metrics,
        "veracity_3class_metrics": v3_metrics,
        "resolved_veracity_metrics": res_metrics,
        "misinfo_e2e_metrics": m_metrics,
        "four_class_metrics": f4_metrics,
        "tuned_misinfo_threshold": float(tuned_t),
        "predictions": predictions,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-End Fine-Tuning CF-Twitter-RoBERTa + SNA Gate")
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--nli_path", type=str, default=str(ROOT / "data/processed/nli_stance_scores.pt"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "results/cf_evidence"))
    parser.add_argument("--backbone", type=str, default="cardiffnlp/twitter-roberta-base",
                        help="Pretrained encoder (mặc định cardiffnlp/twitter-roberta-base, hoặc microsoft/deberta-v3-base)")
    parser.add_argument("--eval_protocol", type=str, choices=["stratified_cv", "loeo"], default="stratified_cv")
    parser.add_argument("--events_mode", type=str, choices=["5", "9"], default="5")
    parser.add_argument("--min_reactions", type=int, default=1)
    parser.add_argument("--max_replies", type=int, default=5, help="Số phản hồi bằng chứng uy tín tối đa đưa vào prompt")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--no_sna", action="store_true", default=False, help="Tắt nhánh 48-d SNA Gate để đối chứng ablation")
    parser.add_argument("--use_event_adversarial", action="store_true", default=False,
                        help="Bật tách biệt bất biến sự kiện DEAR-style (GRL + Event-Specific Branch + Ortho Loss)")
    parser.add_argument("--event_adv_lambda", type=float, default=0.15,
                        help="Hệ số cực đại λ của Gradient Reversal Layer (DANN schedule)")
    parser.add_argument("--event_loss_weight", type=float, default=0.20,
                        help="Trọng số hàm mất mát phân loại sự kiện (L_adv + L_spec)")
    parser.add_argument("--event_ortho_weight", type=float, default=0.10,
                        help="Trọng số hàm mất mát trực giao giữa nhánh bất biến và nhánh đặc thù sự kiện")
    parser.add_argument("--run_suffix", type=str, default="",
                        help="Hậu tố tùy chọn cho tên file output để không ghi đè kết quả cũ")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr_encoder", type=float, default=2e-5)
    parser.add_argument("--lr_head", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--loss_weight_veracity", type=float, default=1.2)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--val_ratio", type=float, default=0.20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    from transformers import AutoTokenizer

    use_sna = not args.no_sna
    short_bb = "twroberta" if "twitter-roberta" in args.backbone.lower() else ("deberta" if "deberta" in args.backbone.lower() else "encoder")
    dear_tag = "_dear" if args.use_event_adversarial else ""
    suf_tag = f"_{args.run_suffix.strip('_')}" if args.run_suffix.strip() else ""
    run_tag = f"cf_{short_bb}_{'sna_nli' if use_sna else 'textonly'}{dear_tag}_{args.eval_protocol}_e{args.events_mode}{suf_tag}"

    print("=" * 88)
    print(f" END-TO-END FINE-TUNING: CREDIBILITY-FILTERED EVIDENCE TRANSFORMER [{run_tag}]")
    print("=" * 88)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.type == 'cuda' else 'CPU'})")
    print(
        f"Backbone: {args.backbone} | Protocol: {args.eval_protocol} | SNA48={use_sna} | "
        f"DEAR_Adv={args.use_event_adversarial} (lam={args.event_adv_lambda}, ev_w={args.event_loss_weight}, ortho_w={args.event_ortho_weight}) | "
        f"MaxLen={args.max_length} | TopK_Replies={args.max_replies}"
    )

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.data_path, "rb") as f:
        threads = pickle.load(f)
    if args.events_mode == "5":
        threads = [th for th in threads if th["event"] in PHEME_5_EVENTS]
    if args.min_reactions > 0:
        threads = [th for th in threads if len(th.get("reactions", [])) >= args.min_reactions]

    nli_scores = load_nli_scores(args.nli_path) if (args.nli_path and os.path.exists(args.nli_path)) else None
    print(f"Loaded {len(threads):,} threads | Real NLI scores: {len(nli_scores) if nli_scores else 0:,} pairs")

    # Chuẩn bị prompt chọn lọc bằng chứng & 48 đặc trưng SNA 1 lần duy nhất (không rò rỉ nhãn)
    t_prep = time.time()
    prompts_by_id: Dict[str, str] = {}
    sna_by_id: Dict[str, np.ndarray] = {}
    for th in threads:
        tid = str(th["thread_id"])
        prompts_by_id[tid] = format_credibility_filtered_thread(th, nli_scores=nli_scores, max_replies=args.max_replies)
        sna_by_id[tid] = extract_misinfo_thread_features(th, nli_scores=nli_scores, include_nli=True)
    print(f"Formatted {len(prompts_by_id):,} credibility-filtered evidence prompts & 48-d SNA features in {time.time() - t_prep:.1f}s.")

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    folds = build_folds(threads, protocol=args.eval_protocol, val_ratio=args.val_ratio, seed=args.seed)

    def _build_ds(
        split_threads: List[Dict[str, Any]],
        scaler_obj: StandardScaler,
        fit_scaler: bool,
        event_to_idx: Optional[Dict[str, int]] = None,
    ) -> CFEvidenceDataset:
        tids = [str(th["thread_id"]) for th in split_threads]
        evs = [str(th["event"]) for th in split_threads]
        texts = [prompts_by_id[tid] for tid in tids]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        sna_mat = np.stack([sna_by_id[tid] for tid in tids], axis=0)
        sna_mat = scaler_obj.fit_transform(sna_mat) if fit_scaler else scaler_obj.transform(sna_mat)
        sna_mat = np.clip(sna_mat, -6.0, 6.0)
        r_y = np.array([int(th["label"]) for th in split_threads], dtype=np.int64)
        v_y = np.array([extract_veracity_label(th) for th in split_threads], dtype=np.int64)
        m_y = np.array([extract_misinformation_binary_label(th) for th in split_threads], dtype=np.int64)
        if event_to_idx is not None:
            ev_ids = np.array([event_to_idx.get(e, IGNORE_EVENT_INDEX) for e in evs], dtype=np.int64)
        else:
            ev_ids = None
        return CFEvidenceDataset(enc, sna_mat, r_y, v_y, m_y, tids, evs, event_ids=ev_ids)

    all_fold_results = []
    all_predictions = []
    t_total = time.time()

    for fold in folds:
        fold_idx = fold["fold_idx"]
        fold_name = fold["fold_name"]
        tr_th, val_th, te_th = fold["train_threads"], fold["val_threads"], fold["test_threads"]
        print(f"\n>>> FOLD {fold_idx + 1}/{len(folds)} [{fold_name}] | Train={len(tr_th)}, Val={len(val_th)}, Test={len(te_th)}")

        train_events_sorted = sorted({str(th["event"]) for th in tr_th})
        event_to_idx = {ev: i for i, ev in enumerate(train_events_sorted)}
        num_train_events = max(len(train_events_sorted), 2)

        scaler_sna = StandardScaler()
        tr_ds = _build_ds(tr_th, scaler_sna, fit_scaler=True, event_to_idx=event_to_idx)
        val_ds = _build_ds(val_th, scaler_sna, fit_scaler=False, event_to_idx=event_to_idx)
        te_ds = _build_ds(te_th, scaler_sna, fit_scaler=False, event_to_idx=event_to_idx)

        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        te_loader = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

        set_seed(args.seed + fold_idx)
        model = CredibilityFilteredEvidenceNet.from_pretrained(
            backbone_name=args.backbone,
            sna_input_dim=len(SNA_WITH_NLI_NAMES),
            use_sna_features=use_sna,
            use_event_adversarial=args.use_event_adversarial,
            num_events=num_train_events,
        ).to(device)

        r_crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        v_w = compute_class_weights([extract_veracity_label(th) for th in tr_th], num_classes=3, mode="sqrt").to(device)
        v_crit = nn.CrossEntropyLoss(weight=v_w, ignore_index=IGNORE_VERACITY_INDEX, label_smoothing=args.label_smoothing)
        ev_crit = nn.CrossEntropyLoss(ignore_index=IGNORE_EVENT_INDEX) if args.use_event_adversarial else None

        optimizer = torch.optim.AdamW(model.get_param_groups(args.lr_encoder, args.lr_head, args.weight_decay))
        steps_per_ep = math.ceil(len(tr_loader) / max(args.grad_accum, 1))
        total_steps = steps_per_ep * args.epochs
        scheduler = make_warmup_cosine_scheduler(optimizer, max(1, int(total_steps * 0.1)), total_steps)
        amp_scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        best_score = -1.0
        best_state = None
        best_epoch = 0
        no_improve = 0
        t_fold = time.time()

        for ep in range(1, args.epochs + 1):
            tr_loss = train_one_epoch_cf(
                model, tr_loader, optimizer, scheduler, amp_scaler,
                r_crit, v_crit, args.loss_weight_veracity, args.grad_accum, device,
                ev_crit=ev_crit,
                event_adv_lambda=args.event_adv_lambda,
                event_loss_weight=args.event_loss_weight,
                event_ortho_weight=args.event_ortho_weight,
                epoch_idx=ep - 1,
                total_epochs=args.epochs,
            )
            val_res = evaluate_cf(model, val_loader, r_crit, v_crit, args.loss_weight_veracity, device)
            vr_f1 = val_res["rumour_metrics"]["macro_f1"]
            vv_f1 = val_res["veracity_3class_metrics"]["macro_f1"] if val_res["veracity_3class_metrics"] else 0.0
            vm_f1 = val_res["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"]
            joint = 0.4 * vr_f1 + 0.6 * vv_f1

            improved = joint > best_score + 1e-4
            if improved:
                best_score = joint
                best_epoch = ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            mark = "*" if improved else " "
            print(
                f"  Ep {ep:02d}/{args.epochs:02d} {mark} | TrLoss={tr_loss:.4f} | "
                f"Val R-F1={vr_f1*100:5.2f}% | V3-F1={vv_f1*100:5.2f}% | E2E-Misinfo-F1={vm_f1*100:5.2f}%"
            )
            if no_improve >= args.patience:
                print(f"  [EarlyStop] Stop ep {ep} -> Best ep {best_epoch}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        val_best = evaluate_cf(model, val_loader, r_crit, v_crit, args.loss_weight_veracity, device)
        best_th = val_best["tuned_misinfo_threshold"]
        test_res = evaluate_cf(model, te_loader, r_crit, v_crit, args.loss_weight_veracity, device, misinfo_threshold=best_th)

        fold_sec = time.time() - t_fold
        v3_f1_t = test_res["veracity_3class_metrics"]["macro_f1"] * 100 if test_res["veracity_3class_metrics"] else 0.0
        res_f1_t = test_res["resolved_veracity_metrics"]["macro_f1"] * 100 if test_res["resolved_veracity_metrics"] else 0.0
        e2e_auc = test_res["misinfo_e2e_metrics"]["auroc"] or 0.0
        e2e_f1 = test_res["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] * 100
        print(
            f"  >>> TEST [{fold_name}] ({fold_sec:.1f}s) | R-F1={test_res['rumour_metrics']['macro_f1']*100:.2f}% | "
            f"V3-F1={v3_f1_t:.2f}% | F-vs-T={res_f1_t:.2f}% | E2E-F1={e2e_f1:.2f}% | E2E-AUC={e2e_auc:.4f}"
        )

        all_fold_results.append({
            "fold_idx": fold_idx,
            "fold_name": fold_name,
            "best_epoch": best_epoch,
            "val_tuned_misinfo_threshold": best_th,
            "rumour_metrics": test_res["rumour_metrics"],
            "veracity_3class_metrics": test_res["veracity_3class_metrics"],
            "resolved_veracity_metrics": test_res["resolved_veracity_metrics"],
            "misinfo_e2e_metrics": test_res["misinfo_e2e_metrics"],
            "four_class_metrics": test_res["four_class_metrics"],
            "training_time_seconds": round(fold_sec, 2),
        })
        all_predictions.extend(test_res["predictions"])

        del model, optimizer, scheduler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Tổng kết Pooled + Top-K Ranking
    r_y = np.array([p["rumour_true"] for p in all_predictions])
    r_hat = np.array([1 if p["p_rumour"] >= 0.5 else 0 for p in all_predictions])
    v_y_all = np.array([p["veracity_true"] for p in all_predictions])
    vp = np.array([[p["p_false_given_rumour"], p["p_true_given_rumour"], p["p_unverified_given_rumour"]] for p in all_predictions])
    f_y = np.array([p["four_class_true"] for p in all_predictions])
    f_hat = np.array([p["four_class_pred"] for p in all_predictions])
    m_y = np.array([p["misinfo_true"] for p in all_predictions])
    m_p = np.array([p["p_misinfo_joint"] for p in all_predictions])
    m_hat = np.array([p["misinfo_pred"] for p in all_predictions])

    r_mask = v_y_all != IGNORE_VERACITY_INDEX
    res_mask = (v_y_all == 0) | (v_y_all == 1)
    p_false_rel = vp[res_mask, 0] / np.clip(vp[res_mask, 0] + vp[res_mask, 1], 1e-8, None)

    m_oof = compute_all_metrics(m_y, m_hat, MISINFO_BINARY_NAMES)
    m_prob = compute_binary_prob_metrics(m_y, m_p, 0.5, MISINFO_BINARY_NAMES)
    m_oof["auroc"] = m_prob["auroc"]
    m_oof["auprc"] = m_prob["auprc"]
    ranking = compute_topk_ranking_metrics(m_y, m_p)

    def _ms(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))} if vals else None

    summary = {
        "run_tag": run_tag,
        "backbone": args.backbone,
        "eval_protocol": args.eval_protocol,
        "use_sna_features": use_sna,
        "using_real_nli": nli_scores is not None,
        "use_event_adversarial": bool(args.use_event_adversarial),
        "event_adv_lambda": float(args.event_adv_lambda) if args.use_event_adversarial else 0.0,
        "event_loss_weight": float(args.event_loss_weight) if args.use_event_adversarial else 0.0,
        "event_ortho_weight": float(args.event_ortho_weight) if args.use_event_adversarial else 0.0,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_distribution": summarize_veracity_distribution(threads),
        "pooled": {
            "rumour": compute_all_metrics(r_y, r_hat, ("Non-rumour", "Rumour")),
            "veracity_3class": compute_all_metrics(v_y_all[r_mask], np.argmax(vp[r_mask], axis=-1), VERACITY_3CLASS_NAMES),
            "resolved_veracity": compute_binary_prob_metrics((v_y_all[res_mask] == 0).astype(int), p_false_rel, 0.5, ("True Rumour", "False (Misinformation)")),
            "misinfo_e2e_fold_val_thresh": m_oof,
            "misinfo_e2e_ranking": ranking,
            "four_class": compute_all_metrics(f_y, f_hat, VERACITY_4CLASS_NAMES),
        },
        "mean_all_folds": {
            "rumour_macro_f1": _ms([f["rumour_metrics"]["macro_f1"] for f in all_fold_results]),
            "veracity_3class_macro_f1": _ms([f["veracity_3class_metrics"]["macro_f1"] for f in all_fold_results if f["veracity_3class_metrics"]]),
            "resolved_veracity_macro_f1": _ms([f["resolved_veracity_metrics"]["macro_f1"] for f in all_fold_results if f["resolved_veracity_metrics"]]),
            "misinfo_e2e_auroc": _ms([f["misinfo_e2e_metrics"]["auroc"] for f in all_fold_results if f["misinfo_e2e_metrics"]["auroc"] is not None]),
            "misinfo_e2e_auprc": _ms([f["misinfo_e2e_metrics"]["auprc"] for f in all_fold_results if f["misinfo_e2e_metrics"]["auprc"] is not None]),
            "misinfo_e2e_false_f1": _ms([f["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] for f in all_fold_results]),
            "four_class_macro_f1": _ms([f["four_class_metrics"]["macro_f1"] for f in all_fold_results]),
        },
        "folds": all_fold_results,
        "total_time_seconds": round(time.time() - t_total, 2),
    }

    if args.eval_protocol == "loeo":
        f4 = [f for f in all_fold_results if f["fold_name"] in PHEME_4_RESOLVED_EVENTS]
        if f4:
            summary["mean_4_resolved_events_excl_ferguson"] = {
                "veracity_3class_macro_f1": _ms([f["veracity_3class_metrics"]["macro_f1"] for f in f4 if f["veracity_3class_metrics"]]),
                "resolved_veracity_macro_f1": _ms([f["resolved_veracity_metrics"]["macro_f1"] for f in f4 if f["resolved_veracity_metrics"]]),
                "misinfo_e2e_auroc": _ms([f["misinfo_e2e_metrics"]["auroc"] for f in f4 if f["misinfo_e2e_metrics"]["auroc"] is not None]),
                "misinfo_e2e_false_f1": _ms([f["misinfo_e2e_metrics"]["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] for f in f4]),
            }

    res_path = os.path.join(args.output_dir, f"{run_tag}_results.json")
    pred_path = os.path.join(args.output_dir, f"{run_tag}_predictions.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2, ensure_ascii=False)

    p = summary["pooled"]
    print("\n" + "=" * 88)
    print(f" HOÀN TẤT [{run_tag}] trong {summary['total_time_seconds']/60:.1f} phút!")
    print(f"  1. Rumour Detection   : Acc={p['rumour']['accuracy']*100:.2f}% | Macro-F1={p['rumour']['macro_f1']*100:.2f}%")
    print(f"  2. Veracity 3-Class   : Acc={p['veracity_3class']['accuracy']*100:.2f}% | Macro-F1={p['veracity_3class']['macro_f1']*100:.2f}% | False-F1={p['veracity_3class']['class_metrics']['False (Misinformation)']['f1']*100:.2f}%")
    print(f"  3. False vs True      : Acc={p['resolved_veracity']['accuracy']*100:.2f}% | Macro-F1={p['resolved_veracity']['macro_f1']*100:.2f}% | AUROC={p['resolved_veracity']['auroc']:.4f}")
    print(f"  4. E2E Misinfo (5,447): Acc={p['misinfo_e2e_fold_val_thresh']['accuracy']*100:.2f}% | Misinfo-F1={p['misinfo_e2e_fold_val_thresh']['class_metrics'][MISINFO_BINARY_NAMES[1]]['f1']*100:.2f}% | AUROC={p['misinfo_e2e_fold_val_thresh']['auroc']:.4f} | AUPRC={p['misinfo_e2e_fold_val_thresh']['auprc']:.4f}")
    print(f"     Triage Ranking     : Top-5% Rec={ranking['top_5pct']['recall']*100:.1f}% (Lift {ranking['top_5pct']['lift']:.2f}x) | Top-10% Rec={ranking['top_10pct']['recall']*100:.1f}% (Lift {ranking['top_10pct']['lift']:.2f}x)")
    print(f"  5. Unified 4-Class    : Acc={p['four_class']['accuracy']*100:.2f}% | Macro-F1={p['four_class']['macro_f1']*100:.2f}%")
    print(f"  Saved -> {res_path}")
    print("=" * 88)


if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    main()
