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
    ):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.sna = torch.from_numpy(np.asarray(sna_matrix, dtype=np.float32))
        self.r_labels = torch.from_numpy(np.asarray(r_labels, dtype=np.int64))
        self.v_labels = torch.from_numpy(np.asarray(v_labels, dtype=np.int64))
        self.m_labels = torch.from_numpy(np.asarray(m_labels, dtype=np.int64))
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
) -> float:
    model.train()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    n_samples = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        sna = batch["sna_features"].to(device, non_blocking=True)
        r_y = batch["r_label"].to(device, non_blocking=True)
        v_y = batch["v_label"].to(device, non_blocking=True)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, sna_features=sna)
                r_loss = r_crit(out["rumour_logits"], r_y)
                has_v = (v_y != IGNORE_VERACITY_INDEX).any()
                v_loss = v_crit(out["veracity_logits"], v_y) if has_v else (out["veracity_logits"].sum() * 0.0)
                loss = (r_loss + loss_weight_v * v_loss) / grad_accum_steps
            scaler.scale(loss).backward()
        else:
            out = model(input_ids=input_ids, attention_mask=attention_mask, sna_features=sna)
            r_loss = r_crit(out["rumour_logits"], r_y)
            has_v = (v_y != IGNORE_VERACITY_INDEX).any()
            v_loss = v_crit(out["veracity_logits"], v_y) if has_v else (out["veracity_logits"].sum() * 0.0)
            loss = (r_loss + loss_weight_v * v_loss) / grad_accum_steps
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
    run_tag = f"cf_{short_bb}_{'sna_nli' if use_sna else 'textonly'}_{args.eval_protocol}_e{args.events_mode}"

    print("=" * 88)
    print(f" END-TO-END FINE-TUNING: CREDIBILITY-FILTERED EVIDENCE TRANSFORMER [{run_tag}]")
    print("=" * 88)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() and device.type == 'cuda' else 'CPU'})")
    print(f"Backbone: {args.backbone} | Protocol: {args.eval_protocol} | SNA48={use_sna} | MaxLen={args.max_length} | TopK_Replies={args.max_replies}")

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

    def _build_ds(split_threads: List[Dict[str, Any]], scaler_obj: StandardScaler, fit_scaler: bool) -> CFEvidenceDataset:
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
        return CFEvidenceDataset(enc, sna_mat, r_y, v_y, m_y, tids, evs)

    all_fold_results = []
    all_predictions = []
    t_total = time.time()

    for fold in folds:
        fold_idx = fold["fold_idx"]
        fold_name = fold["fold_name"]
        tr_th, val_th, te_th = fold["train_threads"], fold["val_threads"], fold["test_threads"]
        print(f"\n>>> FOLD {fold_idx + 1}/{len(folds)} [{fold_name}] | Train={len(tr_th)}, Val={len(val_th)}, Test={len(te_th)}")

        scaler_sna = StandardScaler()
        tr_ds = _build_ds(tr_th, scaler_sna, fit_scaler=True)
        val_ds = _build_ds(val_th, scaler_sna, fit_scaler=False)
        te_ds = _build_ds(te_th, scaler_sna, fit_scaler=False)

        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        te_loader = DataLoader(te_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

        set_seed(args.seed + fold_idx)
        model = CredibilityFilteredEvidenceNet.from_pretrained(
            backbone_name=args.backbone,
            sna_input_dim=len(SNA_WITH_NLI_NAMES),
            use_sna_features=use_sna,
        ).to(device)

        r_crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        v_w = compute_class_weights([extract_veracity_label(th) for th in tr_th], num_classes=3, mode="sqrt").to(device)
        v_crit = nn.CrossEntropyLoss(weight=v_w, ignore_index=IGNORE_VERACITY_INDEX, label_smoothing=args.label_smoothing)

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
