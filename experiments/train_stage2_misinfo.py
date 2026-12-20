"""Benchmark Tầng 2: Phát hiện Thông tin Sai lệch (Misinformation / Veracity Detection) & Nối khép kín 2 Tầng.

Đối chứng thực chất 5+ họ mô hình trên đúng chuẩn PHEME v5 (5,447 luồng, min_reactions >= 1):
  1. Content-Only (TF-IDF + LR)                         : Chỉ đọc bài gốc (không cây, không User, không NLI)
  2. Content-Only (BERT-768 + LR)                       : Chỉ đọc BERT embedding bài gốc
  3. SNA-LightGBM (User + Cascade Topology, w/o NLI)    : 28 đặc trưng uy tín + cấu trúc cây (KHÔNG NLI)
  4. SNA-LightGBM (+ NLI Crowd-Debunking + Cred-Weight) : 48 đặc trưng SNA + NLI + Credibility-Weighted Debunking
  5. SNA-XGBoost  (+ NLI Crowd-Debunking + Cred-Weight) : Đối chứng chéo họ GBDT trên cùng 48 đặc trưng
  6. Hybrid (Content BERT + SNA-LightGBM + NLI)         : Kết hợp ngữ nghĩa bài gốc + cộng đồng bác bỏ uy tín
  7. [Tùy chọn --run_deep trên GPU] UC-TTT + NLI        : Mạng sâu Tree Transformer + User Cred + 5-d NLI Gate

Đánh giá đồng bộ 3 bài toán Misinformation chuẩn quốc tế:
  - Task A (Trọng tâm): Resolved Veracity — False (Misinformation, 360) vs True Rumour (963)
  - Task B            : Veracity 3 lớp — False / True / Unverified (1,863 luồng Rumour)
  - Task C (2 Tầng)   : End-to-End Misinformation trên toàn bộ 5,447 luồng:
                        P(Misinfo) = P_Stage1_UCTTT(Rumour) * P_Stage2(False | Rumour)
                        báo cáo AUROC, AUPRC, Recall@Top-5%/10%, Lift@Top-10%, và F1!

Tùy chọn --include_extra_events:
  Bổ sung thêm +145 mẫu False từ 4 sự kiện phụ PHEME 9 (prince-toronto, ebola-essien, putinmissing, gurlitt)
  CHỈ vào tập train của các fold LOEO (tập test vẫn giữ nguyên 100% PHEME v5, không rò rỉ dữ liệu).
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import PHEMETreeDataset, collate_tree_batch
from src.data.misinfo_features import (
    SNA_NO_NLI_NAMES,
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
)
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer
from src.training.engine import EarlyStopping
from src.utils.metrics import (
    compute_all_metrics,
    compute_binary_prob_metrics,
    find_best_f1_threshold,
)

PHEME_5_EVENTS = ["charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege"]
PHEME_4_RESOLVED_EVENTS = ["charliehebdo", "germanwings-crash", "ottawashooting", "sydneysiege"]
EVENT_FOLD_MAP = {ev: i for i, ev in enumerate(PHEME_5_EVENTS)}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_topk_ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Đánh giá hiệu quả xếp hạng ưu tiên kiểm duyệt (Triage Ranking): Recall@K%, Precision@K%, Lift@K%."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    base_rate = float(y.mean()) if n > 0 else 0.0
    pos_total = max(int(y.sum()), 1)
    order = np.argsort(-s)

    out = {"base_rate": round(base_rate, 4)}
    for pct in (5, 10, 20):
        k = max(1, int(round(n * pct / 100.0)))
        top_y = y[order[:k]]
        rec = float(top_y.sum() / pos_total)
        prec = float(top_y.mean())
        lift = float(prec / base_rate) if base_rate > 0 else 0.0
        out[f"top_{pct}pct"] = {
            "k_threads": k,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "lift": round(lift, 2),
        }
    return out


def compute_sample_weights(y: np.ndarray, mode: str = "sqrt") -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    w_map = {}
    for c, cnt in zip(classes, counts):
        w_map[int(c)] = np.sqrt(total / float(cnt)) if mode == "sqrt" else (total / (len(classes) * float(cnt)))
    mean_w = float(np.mean(list(w_map.values())))
    return np.array([w_map[int(lbl)] / mean_w for lbl in y], dtype=np.float32)


def make_gbm_classifier(backend: str, num_classes: int, seed: int = 42):
    if backend == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="binary" if num_classes == 2 else "multiclass",
            num_class=None if num_classes == 2 else num_classes,
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=15,
            max_depth=4,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
    elif backend == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(
            objective="binary:logistic" if num_classes == 2 else "multi:softprob",
            num_class=None if num_classes == 2 else num_classes,
            n_estimators=220,
            learning_rate=0.035,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=2.0,
            eval_metric="logloss" if num_classes == 2 else "mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def build_feature_cache(
    threads: List[Dict[str, Any]],
    embeddings: Optional[Dict[str, torch.Tensor]],
    nli_scores: Optional[Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """Rút trích 1 lần toàn bộ đặc trưng cho danh sách threads để chạy siêu nhanh mọi mô hình."""
    texts = [th["source_tweet"].get("text", "") for th in threads]
    sna_full = np.stack([
        extract_misinfo_thread_features(th, nli_scores=nli_scores, include_nli=True)
        for th in threads
    ], axis=0)
    n_no_nli = len(SNA_NO_NLI_NAMES)
    sna_no_nli = sna_full[:, :n_no_nli]

    bert_src = None
    if embeddings is not None:
        sample_dim = int(next(iter(embeddings.values())).shape[0])
        rows = []
        for th in threads:
            sid = str(th["source_tweet"].get("id", ""))
            v = embeddings.get(sid)
            rows.append(v.float().numpy() if v is not None else np.zeros(sample_dim, dtype=np.float32))
        bert_src = np.stack(rows, axis=0)

    return {
        "texts": texts,
        "bert_src": bert_src,
        "sna_no_nli": sna_no_nli,
        "sna_with_nli": sna_full,
    }


def fit_predict_tabular_model(
    model_key: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    y_all: np.ndarray,
    cache: Dict[str, Any],
    num_classes: int,
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Huấn luyện và dự đoán xác suất [N_test, num_classes] + optional feature_importances."""
    y_tr = y_all[train_idx]
    sw_tr = compute_sample_weights(y_tr, mode="sqrt")

    if model_key == "tfidf_lr":
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)),
        ])
        tr_texts = [cache["texts"][i] for i in train_idx]
        te_texts = [cache["texts"][i] for i in test_idx]
        pipe.fit(tr_texts, y_tr)
        return pipe.predict_proba(te_texts), None

    if model_key == "bert_lr":
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced", random_state=seed)),
        ])
        pipe.fit(cache["bert_src"][train_idx], y_tr)
        return pipe.predict_proba(cache["bert_src"][test_idx]), None

    if model_key == "sna_lgbm_no_nli":
        clf = make_gbm_classifier("lgbm", num_classes=num_classes, seed=seed)
        clf.fit(cache["sna_no_nli"][train_idx], y_tr, sample_weight=sw_tr)
        return clf.predict_proba(cache["sna_no_nli"][test_idx]), clf.feature_importances_

    if model_key == "sna_lgbm_nli":
        clf = make_gbm_classifier("lgbm", num_classes=num_classes, seed=seed)
        clf.fit(cache["sna_with_nli"][train_idx], y_tr, sample_weight=sw_tr)
        return clf.predict_proba(cache["sna_with_nli"][test_idx]), clf.feature_importances_

    if model_key == "sna_xgb_nli":
        clf = make_gbm_classifier("xgb", num_classes=num_classes, seed=seed)
        clf.fit(cache["sna_with_nli"][train_idx], y_tr, sample_weight=sw_tr)
        return clf.predict_proba(cache["sna_with_nli"][test_idx]), clf.feature_importances_

    raise ValueError(f"Unknown model_key: {model_key}")


def train_predict_deep_ucttt_nli(
    train_threads: List[Dict[str, Any]],
    test_threads: List[Dict[str, Any]],
    embeddings: Dict[str, torch.Tensor],
    nli_scores: Optional[Dict[str, np.ndarray]],
    num_classes: int,
    target_key: str,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 4.2e-5,
    seed: int = 42,
) -> np.ndarray:
    """Huấn luyện UC-TTT + NLI Crowd-Debunking cho Tầng 2 (3-class Veracity hoặc 2-class False-vs-True)."""
    set_seed(seed)
    # Tách 20% train làm validation phân tầng theo target
    rng = random.Random(seed)
    buckets: Dict[int, List[Dict[str, Any]]] = {}
    for th in train_threads:
        lbl = extract_veracity_label(th) if target_key == "veracity_labels" else (1 if extract_veracity_label(th) == 0 else 0)
        buckets.setdefault(lbl, []).append(th)

    tr_sub, val_sub = [], []
    for _, items in sorted(buckets.items()):
        items = list(items)
        rng.shuffle(items)
        nv = max(1, int(round(len(items) * 0.2))) if len(items) > 1 else 0
        val_sub.extend(items[:nv])
        tr_sub.extend(items[nv:])
    rng.shuffle(tr_sub)
    rng.shuffle(val_sub)

    ds_kw = dict(num_windows=8, window_size=8, window_mode="fixed_posts", use_stance=True, nli_scores=nli_scores)
    tr_loader = DataLoader(PHEMETreeDataset(tr_sub, embeddings, **ds_kw), batch_size=batch_size, shuffle=True, collate_fn=collate_tree_batch)
    val_loader = DataLoader(PHEMETreeDataset(val_sub, embeddings, **ds_kw), batch_size=batch_size, shuffle=False, collate_fn=collate_tree_batch)
    te_loader = DataLoader(PHEMETreeDataset(test_threads, embeddings, **ds_kw), batch_size=batch_size, shuffle=False, collate_fn=collate_tree_batch)

    text_dim = int(next(iter(embeddings.values())).shape[0])
    model = UserCredibilityTemporalTreeTransformer(
        text_input_dim=text_dim,
        user_input_dim=12,
        d_model=768,
        nhead=12,
        num_tree_layers=6,
        num_time_windows=8,
        gru_hidden_dim=128,
        fc_hidden_dim=600,
        num_classes=num_classes,
        use_user_credibility=True,
        fusion_type="gated",
        window_aggregation="cumulative",
        dropout=0.25,
        use_stance=True,
    ).to(device)

    def _get_y(batch):
        if target_key == "veracity_labels":
            return batch["veracity_labels"].to(device)
        # Binary False (1) vs True (0)
        return (batch["veracity_labels"] == 0).long().to(device)

    tr_ys = np.array([
        extract_veracity_label(th) if target_key == "veracity_labels" else (1 if extract_veracity_label(th) == 0 else 0)
        for th in tr_sub
    ])
    cls_counts = [max(int(np.sum(tr_ys == c)), 1) for c in range(num_classes)]
    raw_w = [np.sqrt(len(tr_ys) / float(c)) for c in cls_counts]
    cw = torch.tensor([w / np.mean(raw_w) for w in raw_w], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    es = EarlyStopping(patience=6, mode="max_f1")

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            opt.zero_grad()
            logits = model(
                text_features=batch["text_features"].to(device),
                depths=batch["depths"].to(device),
                user_features=batch["user_features"].to(device),
                time_window_assignments=batch["time_window_assignments"].to(device),
                adj_mask=batch["adj_mask"].to(device),
                node_padding_mask=batch["node_padding_mask"].to(device),
                num_windows=batch["num_windows"].to(device),
                stance_features=batch["stance_features"].to(device),
            )
            loss = criterion(logits, _get_y(batch))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vy, vp = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    text_features=batch["text_features"].to(device),
                    depths=batch["depths"].to(device),
                    user_features=batch["user_features"].to(device),
                    time_window_assignments=batch["time_window_assignments"].to(device),
                    adj_mask=batch["adj_mask"].to(device),
                    node_padding_mask=batch["node_padding_mask"].to(device),
                    num_windows=batch["num_windows"].to(device),
                    stance_features=batch["stance_features"].to(device),
                )
                vy.extend(_get_y(batch).cpu().numpy().tolist())
                vp.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
        tnames = VERACITY_3CLASS_NAMES if num_classes == 3 else ("True", "False")
        vf1 = compute_all_metrics(vy, vp, target_names=tnames)["macro_f1"]
        es(vf1, model, epoch=ep)
        if es.early_stop:
            break

    es.load_best_weights(model)
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in te_loader:
            logits = model(
                text_features=batch["text_features"].to(device),
                depths=batch["depths"].to(device),
                user_features=batch["user_features"].to(device),
                time_window_assignments=batch["time_window_assignments"].to(device),
                adj_mask=batch["adj_mask"].to(device),
                node_padding_mask=batch["node_padding_mask"].to(device),
                num_windows=batch["num_windows"].to(device),
                stance_features=batch["stance_features"].to(device),
            )
            all_probs.extend(torch.softmax(logits, dim=-1).cpu().numpy().tolist())
    return np.array(all_probs, dtype=np.float64)


def get_or_compute_stage1_ucttt_oof(
    threads_v5: List[Dict[str, Any]],
    embeddings: Optional[Dict[str, torch.Tensor]],
    cache_path: Path,
    device: torch.device,
) -> Dict[str, float]:
    """Lấy (hoặc tính 1 lần từ 5 checkpoint thật ucttt_fold_0..4.pt) xác suất P_Stage1(Rumour) cho toàn bộ 5,447 luồng."""
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    ckpt_dir = ROOT / "results/checkpoints/ucttt"
    if embeddings is None or not (ckpt_dir / "ucttt_fold_0.pt").exists():
        print("[WARN] Không tìm thấy checkpoint Tầng 1 ucttt_fold_0..4.pt -> bỏ qua tính OOF Tầng 1 live.")
        return {}

    print("[Stage 1 Cache] Đang tính xác suất OOF P(Rumour) từ 5 checkpoint thật UC-TTT Full (12-d)...")
    oof: Dict[str, float] = {}
    text_dim = int(next(iter(embeddings.values())).shape[0])

    for ev, fold_idx in EVENT_FOLD_MAP.items():
        ev_threads = [th for th in threads_v5 if th["event"] == ev]
        ckpt_path = ckpt_dir / f"ucttt_fold_{fold_idx}.pt"
        model = UserCredibilityTemporalTreeTransformer(
            text_input_dim=text_dim, user_input_dim=12, d_model=768, nhead=12,
            num_tree_layers=6, num_time_windows=8, gru_hidden_dim=128, fc_hidden_dim=600,
            use_user_credibility=True, fusion_type="gated", window_aggregation="cumulative",
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        model.eval()

        loader = DataLoader(
            PHEMETreeDataset(ev_threads, embeddings, num_windows=8, window_size=8, window_mode="fixed_posts"),
            batch_size=32, shuffle=False, collate_fn=collate_tree_batch,
        )
        with torch.no_grad():
            for batch in loader:
                logits = model(
                    text_features=batch["text_features"].to(device),
                    depths=batch["depths"].to(device),
                    user_features=batch["user_features"].to(device),
                    time_window_assignments=batch["time_window_assignments"].to(device),
                    adj_mask=batch["adj_mask"].to(device),
                    node_padding_mask=batch["node_padding_mask"].to(device),
                    num_windows=batch["num_windows"].to(device),
                )
                pr = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                for tid, p in zip(batch["thread_ids"], pr):
                    oof[str(tid)] = round(float(p), 6)

    os.makedirs(cache_path.parent, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(oof, f, indent=2)
    print(f"[Stage 1 Cache] Đã lưu {len(oof):,} xác suất OOF UC-TTT Full -> {cache_path}")
    return oof


def run_benchmark_task(
    task_name: str,
    threads_all: List[Dict[str, Any]],
    cache_all: Dict[str, Any],
    y_all: np.ndarray,
    num_classes: int,
    target_names: Tuple[str, ...],
    model_keys: List[str],
    eval_events: List[str],
    include_extra_events: bool,
    seed: int,
    run_deep: bool = False,
    embeddings: Optional[Dict[str, torch.Tensor]] = None,
    nli_scores: Optional[Dict[str, np.ndarray]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Chạy benchmark đồng bộ trên cả LOEO và Stratified 5-Fold CV cho toàn bộ model_keys."""
    is_v5 = np.array([th["event"] in PHEME_5_EVENTS for th in threads_all], dtype=bool)
    is_eval = np.array([th["event"] in eval_events for th in threads_all], dtype=bool)
    eval_indices = np.where(is_eval)[0]

    results: Dict[str, Any] = {"loeo": {}, "stratified_cv": {}, "oof_probs_loeo": {}, "feature_importances": {}}

    # --- 1. Cross-Event LOEO ---
    loeo_probs: Dict[str, np.ndarray] = {mk: np.zeros((len(threads_all), num_classes), dtype=np.float64) for mk in model_keys}
    fi_accum: Dict[str, List[np.ndarray]] = {}

    for ev in eval_events:
        test_mask = np.array([th["event"] == ev for th in threads_all], dtype=bool)
        if include_extra_events:
            train_mask = ~test_mask
        else:
            train_mask = is_v5 & (~test_mask)

        tr_idx = np.where(train_mask)[0]
        te_idx = np.where(test_mask)[0]
        if len(te_idx) == 0:
            continue

        for mk in model_keys:
            if mk == "hybrid_bert_sna_nli":
                continue
            if mk == "ucttt_nli":
                if run_deep and embeddings is not None and device is not None:
                    probs = train_predict_deep_ucttt_nli(
                        [threads_all[i] for i in tr_idx],
                        [threads_all[i] for i in te_idx],
                        embeddings=embeddings,
                        nli_scores=nli_scores,
                        num_classes=num_classes,
                        target_key="veracity_labels" if num_classes == 3 else "resolved_false",
                        device=device,
                        seed=seed,
                    )
                    loeo_probs[mk][te_idx] = probs
                continue

            probs, fi = fit_predict_tabular_model(mk, tr_idx, te_idx, y_all, cache_all, num_classes=num_classes, seed=seed)
            loeo_probs[mk][te_idx] = probs
            if fi is not None:
                fi_accum.setdefault(mk, []).append(fi)

    # Hybrid Ensemble (Content BERT + SNA-LightGBM+NLI [+ UC-TTT+NLI nếu chạy deep])
    if "hybrid_bert_sna_nli" in model_keys and "bert_lr" in loeo_probs and "sna_lgbm_nli" in loeo_probs:
        if run_deep and "ucttt_nli" in model_keys and loeo_probs["ucttt_nli"][eval_indices].sum() > 0:
            loeo_probs["hybrid_bert_sna_nli"] = (
                0.30 * loeo_probs["bert_lr"] + 0.45 * loeo_probs["sna_lgbm_nli"] + 0.25 * loeo_probs["ucttt_nli"]
            )
        else:
            loeo_probs["hybrid_bert_sna_nli"] = 0.35 * loeo_probs["bert_lr"] + 0.65 * loeo_probs["sna_lgbm_nli"]

    # Tổng hợp kết quả LOEO
    for mk in model_keys:
        if mk == "ucttt_nli" and not run_deep:
            continue
        probs_eval = loeo_probs[mk][eval_indices]
        y_eval = y_all[eval_indices]

        if num_classes == 2:
            # 1 = False (Misinformation), 0 = True Rumour
            pooled_m = compute_binary_prob_metrics(y_eval, probs_eval[:, 1], threshold=0.5, target_names=target_names)
        else:
            pooled_m = compute_all_metrics(y_eval, np.argmax(probs_eval, axis=-1), target_names=target_names)

        per_ev = {}
        ev_f1s, ev_aucs = [], []
        for ev in eval_events:
            idx_e = np.where(np.array([th["event"] == ev for th in threads_all]))[0]
            if num_classes == 2:
                em = compute_binary_prob_metrics(y_all[idx_e], loeo_probs[mk][idx_e, 1], threshold=0.5, target_names=target_names)
                if em["auroc"] is not None:
                    ev_aucs.append(em["auroc"])
            else:
                em = compute_all_metrics(y_all[idx_e], np.argmax(loeo_probs[mk][idx_e], axis=-1), target_names=target_names)
            per_ev[ev] = em
            ev_f1s.append(em["macro_f1"])

        results["loeo"][mk] = {
            "pooled": pooled_m,
            "mean_macro_f1": float(np.mean(ev_f1s)),
            "std_macro_f1": float(np.std(ev_f1s)),
            "mean_auroc": float(np.mean(ev_aucs)) if ev_aucs else None,
            "per_event": per_ev,
        }
        results["oof_probs_loeo"][mk] = {
            str(threads_all[i]["thread_id"]): loeo_probs[mk][i].tolist()
            for i in eval_indices
        }

    for mk, fis in fi_accum.items():
        mean_fi = np.mean(np.stack(fis, axis=0), axis=0)
        names = SNA_NO_NLI_NAMES if mk == "sna_lgbm_no_nli" else SNA_WITH_NLI_NAMES
        ranked = sorted(zip(names, mean_fi.tolist()), key=lambda x: x[1], reverse=True)
        results["feature_importances"][mk] = [{"feature": f, "importance": round(float(v), 3)} for f, v in ranked[:15]]

    # --- 2. Stratified 5-Fold CV trên PHEME v5 (bổ sung song song cho LOEO) ---
    v5_eval_idx = eval_indices
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_probs: Dict[str, np.ndarray] = {
        mk: np.zeros((len(v5_eval_idx), num_classes), dtype=np.float64)
        for mk in model_keys if mk != "ucttt_nli"
    }

    for tr_rel, te_rel in skf.split(np.zeros(len(v5_eval_idx)), y_all[v5_eval_idx]):
        tr_idx = v5_eval_idx[tr_rel]
        te_idx = v5_eval_idx[te_rel]
        for mk in cv_probs:
            if mk == "hybrid_bert_sna_nli":
                continue
            probs, _ = fit_predict_tabular_model(mk, tr_idx, te_idx, y_all, cache_all, num_classes=num_classes, seed=seed)
            cv_probs[mk][te_rel] = probs

    if "hybrid_bert_sna_nli" in cv_probs:
        cv_probs["hybrid_bert_sna_nli"] = 0.35 * cv_probs["bert_lr"] + 0.65 * cv_probs["sna_lgbm_nli"]

    for mk, pmat in cv_probs.items():
        y_cv = y_all[v5_eval_idx]
        if num_classes == 2:
            results["stratified_cv"][mk] = compute_binary_prob_metrics(y_cv, pmat[:, 1], threshold=0.5, target_names=target_names)
        else:
            results["stratified_cv"][mk] = compute_all_metrics(y_cv, np.argmax(pmat, axis=-1), target_names=target_names)

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Stage-2 Misinformation Benchmark (5+ Models + 2-Stage E2E)")
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--embeddings_path", type=str, default=str(ROOT / "data/processed/text_embeddings_bert.pt"))
    parser.add_argument("--nli_path", type=str, default=str(ROOT / "data/processed/nli_stance_scores.pt"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "results/stage2_misinformation"))
    parser.add_argument("--include_extra_events", action="store_true", default=True,
                        help="Bổ sung +145 mẫu False từ PHEME 9 vào tập TRAIN các fold LOEO (test vẫn chuẩn PHEME v5)")
    parser.add_argument("--v5_only_train", action="store_true", default=False,
                        help="Chỉ dùng PHEME v5 cho tập train (tắt include_extra_events)")
    parser.add_argument("--run_deep", action="store_true", default=False,
                        help="Chạy thêm mạng sâu UC-TTT + NLI Crowd-Debunking (khuyên bật khi có GPU)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    include_extra = (not args.v5_only_train) and args.include_extra_events

    out_dir = Path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 88)
    print(" STAGE-2 MISINFORMATION BENCHMARK (NLI CROWD-DEBUNKING + CREDIBILITY-WEIGHTED SNA)")
    print("=" * 88)

    with open(args.data_path, "rb") as f:
        all_threads = pickle.load(f)
    all_threads = [th for th in all_threads if len(th.get("reactions", [])) >= 1]
    v5_threads = [th for th in all_threads if th["event"] in PHEME_5_EVENTS]

    embeddings = None
    if os.path.exists(args.embeddings_path):
        embeddings = torch.load(args.embeddings_path, map_location="cpu", weights_only=False)
        print(f"[OK] Loaded BERT embeddings: {len(embeddings):,} tensors.")
    else:
        print(f"[WARN] Thiếu {args.embeddings_path} -> bỏ qua bert_lr & ucttt_nli.")

    nli_scores = None
    using_real_nli = False
    if os.path.exists(args.nli_path):
        nli_scores = load_nli_scores(args.nli_path)
        using_real_nli = True
        print(f"[OK] Loaded REAL NLI Crowd-Debunking scores: {len(nli_scores):,} pairs từ {args.nli_path}")
    else:
        print(f"[WARN] Chưa có {args.nli_path} -> tạm dùng fallback regex stance (chạy extract_nli_stance.py trên Kaggle để có NLI thật!).")

    base_models = ["tfidf_lr"]
    if embeddings is not None:
        base_models.append("bert_lr")
    base_models.extend(["sna_lgbm_no_nli", "sna_lgbm_nli", "sna_xgb_nli"])
    if args.run_deep and embeddings is not None:
        base_models.append("ucttt_nli")
    if embeddings is not None:
        base_models.append("hybrid_bert_sna_nli")

    # =========================================================================
    # TASK A: RESOLVED VERACITY — FALSE (MISINFORMATION) vs TRUE RUMOUR
    # =========================================================================
    resolved_threads = [th for th in all_threads if extract_veracity_label(th) in (0, 1)]
    y_resolved = np.array([1 if extract_veracity_label(th) == 0 else 0 for th in resolved_threads], dtype=np.int64)
    print(f"\n[Task A] Resolved Veracity (False vs True): {len(resolved_threads):,} threads (False={int(y_resolved.sum())}, True={int((y_resolved==0).sum())}) | Extra train events={include_extra}")
    cache_res = build_feature_cache(resolved_threads, embeddings, nli_scores)
    res_task_a = run_benchmark_task(
        task_name="resolved_false_vs_true",
        threads_all=resolved_threads,
        cache_all=cache_res,
        y_all=y_resolved,
        num_classes=2,
        target_names=("True Rumour", "False (Misinformation)"),
        model_keys=base_models,
        eval_events=PHEME_4_RESOLVED_EVENTS,
        include_extra_events=include_extra,
        seed=args.seed,
        run_deep=args.run_deep,
        embeddings=embeddings,
        nli_scores=nli_scores,
        device=device,
    )

    print("\n--- KẾT QUẢ TASK A: FALSE (MISINFORMATION) vs TRUE RUMOUR (4-Event LOEO + Stratified CV) ---")
    print(f"{'Model':<24} | {'LOEO Mean F1':>13} | {'LOEO Pool F1':>12} | {'False-F1':>8} | {'AUROC':>7} | {'AUPRC':>7} | {'CV5 F1':>7} | {'CV5 AUC':>7}")
    print("-" * 104)
    for mk, d in res_task_a["loeo"].items():
        pm = d["pooled"]
        ff1 = pm["class_metrics"]["False (Misinformation)"]["f1"] * 100
        cv_m = res_task_a["stratified_cv"].get(mk)
        cv_f1 = f"{cv_m['macro_f1']*100:6.2f}%" if cv_m else "    —  "
        cv_auc = f"{cv_m['auroc']:7.4f}" if (cv_m and cv_m.get("auroc")) else "    —  "
        print(
            f"{mk:<24} | {d['mean_macro_f1']*100:5.2f}±{d['std_macro_f1']*100:4.2f}% | "
            f"{pm['macro_f1']*100:11.2f}% | {ff1:7.2f}% | {pm['auroc']:7.4f} | {pm['auprc']:7.4f} | {cv_f1} | {cv_auc}"
        )

    # =========================================================================
    # TASK B: VERACITY 3-CLASS (FALSE / TRUE / UNVERIFIED trên 1,863 Rumours)
    # =========================================================================
    rumour_threads = [th for th in all_threads if extract_veracity_label(th) != IGNORE_VERACITY_INDEX]
    y_v3 = np.array([extract_veracity_label(th) for th in rumour_threads], dtype=np.int64)
    print(f"\n[Task B] Veracity 3-Class (False / True / Unverified): {len(rumour_threads):,} rumours")
    cache_v3 = build_feature_cache(rumour_threads, embeddings, nli_scores)
    res_task_b = run_benchmark_task(
        task_name="veracity_3class",
        threads_all=rumour_threads,
        cache_all=cache_v3,
        y_all=y_v3,
        num_classes=3,
        target_names=VERACITY_3CLASS_NAMES,
        model_keys=base_models,
        eval_events=PHEME_5_EVENTS,
        include_extra_events=include_extra,
        seed=args.seed,
        run_deep=args.run_deep,
        embeddings=embeddings,
        nli_scores=nli_scores,
        device=device,
    )

    print("\n--- KẾT QUẢ TASK B: VERACITY 3 LỚP (FALSE / TRUE / UNVERIFIED — 5-Event LOEO + CV5) ---")
    print(f"{'Model':<24} | {'LOEO Pool F1':>12} | {'4-Ev Mean F1':>12} | {'False-F1':>8} | {'True-F1':>8} | {'Unv-F1':>8} | {'CV5 F1':>7}")
    print("-" * 96)
    for mk, d in res_task_b["loeo"].items():
        pm = d["pooled"]
        m4 = float(np.mean([d["per_event"][ev]["macro_f1"] for ev in PHEME_4_RESOLVED_EVENTS])) * 100
        ff1 = pm["class_metrics"]["False (Misinformation)"]["f1"] * 100
        tf1 = pm["class_metrics"]["True"]["f1"] * 100
        uf1 = pm["class_metrics"]["Unverified"]["f1"] * 100
        cv_m = res_task_b["stratified_cv"].get(mk)
        cv_f1 = f"{cv_m['macro_f1']*100:6.2f}%" if cv_m else "    —  "
        print(f"{mk:<24} | {pm['macro_f1']*100:11.2f}% | {m4:11.2f}% | {ff1:7.2f}% | {tf1:7.2f}% | {uf1:7.2f}% | {cv_f1}")

    # =========================================================================
    # TASK C: END-TO-END 2 TẦNG KHÉP KÍN TRÊN TOÀN BỘ 5,447 LUỒNG PHEME v5
    #   Stage 1: UC-TTT Full (12-d) -> P(Rumour)
    #   Stage 2: Best Stage-2 Veracity Model (train trên 3 lớp Rumour, predict trên toàn bộ test event!)
    # =========================================================================
    stage1_oof = get_or_compute_stage1_ucttt_oof(
        v5_threads, embeddings, out_dir / "stage1_ucttt_oof.json", device=device
    )

    e2e_summary: Dict[str, Any] = {}
    demo_stage2_predictions: List[Dict[str, Any]] = []

    if stage1_oof:
        print("\n[Task C] Đang nối khép kín 2 Tầng (Stage-1 UC-TTT Full × Stage-2 Veracity) trên toàn bộ 5,447 luồng...")
        cache_all_5447 = build_feature_cache(all_threads, embeddings, nli_scores)
        v5_idx_in_all = np.where(np.array([th["event"] in PHEME_5_EVENTS for th in all_threads]))[0]
        is_rum_all = np.array([extract_veracity_label(th) != IGNORE_VERACITY_INDEX for th in all_threads], dtype=bool)
        y_v3_all = np.array([extract_veracity_label(th) for th in all_threads], dtype=np.int64)
        y_m_v5 = np.array([extract_misinformation_binary_label(all_threads[i]) for i in v5_idx_in_all], dtype=np.int64)
        p_r_v5 = np.array([stage1_oof.get(str(all_threads[i]["thread_id"]), 0.0) for i in v5_idx_in_all], dtype=np.float64)

        e2e_models = [mk for mk in ["tfidf_lr", "bert_lr", "sna_lgbm_no_nli", "sna_lgbm_nli", "sna_xgb_nli", "hybrid_bert_sna_nli"] if mk in base_models]
        e2e_cond_probs: Dict[str, np.ndarray] = {mk: np.zeros((len(all_threads), 3), dtype=np.float64) for mk in e2e_models}

        for ev in PHEME_5_EVENTS:
            te_mask = np.array([th["event"] == ev for th in all_threads], dtype=bool)
            if include_extra:
                tr_mask = is_rum_all & (~te_mask)
            else:
                tr_mask = is_rum_all & np.array([th["event"] in PHEME_5_EVENTS for th in all_threads]) & (~te_mask)
            tr_idx = np.where(tr_mask)[0]
            te_idx = np.where(te_mask)[0]

            for mk in e2e_models:
                if mk == "hybrid_bert_sna_nli":
                    continue
                probs, _ = fit_predict_tabular_model(mk, tr_idx, te_idx, y_v3_all, cache_all_5447, num_classes=3, seed=args.seed)
                e2e_cond_probs[mk][te_idx] = probs

        if "hybrid_bert_sna_nli" in e2e_cond_probs:
            e2e_cond_probs["hybrid_bert_sna_nli"] = 0.35 * e2e_cond_probs["bert_lr"] + 0.65 * e2e_cond_probs["sna_lgbm_nli"]

        print("\n--- KẾT QUẢ TASK C: HỆ THỐNG 2 TẦNG KHÉP KÍN (5,447 LUỒNG: P(R) × P(False|R)) ---")
        print(f"{'Stage-2 Model':<24} | {'AUROC':>7} | {'AUPRC':>7} | {'Rec@5%':>7} | {'Rec@10%':>7} | {'Lift@10%':>8} | {'BestF1':>7}")
        print("-" * 84)
        best_e2e_mk = None
        best_e2e_auprc = -1.0

        for mk in e2e_models:
            vp_v5 = e2e_cond_probs[mk][v5_idx_in_all]
            p_misinfo = p_r_v5 * vp_v5[:, 0]
            # Ngưỡng tối ưu tính ngoài-fold theo từng event để tránh leakage
            fold_preds = np.zeros(len(v5_idx_in_all), dtype=np.int64)
            fold_thresholds = {}
            for ev in PHEME_5_EVENTS:
                ev_m = np.array([all_threads[i]["event"] == ev for i in v5_idx_in_all])
                t_opt = find_best_f1_threshold(y_m_v5[~ev_m], p_misinfo[~ev_m])
                fold_thresholds[ev] = round(float(t_opt), 4)
                fold_preds[ev_m] = (p_misinfo[ev_m] >= t_opt).astype(np.int64)

            m_prob = compute_binary_prob_metrics(y_m_v5, p_misinfo, threshold=0.25, target_names=MISINFO_BINARY_NAMES)
            m_oof = compute_all_metrics(y_m_v5, fold_preds, target_names=MISINFO_BINARY_NAMES)
            m_oof["auroc"] = m_prob["auroc"]
            m_oof["auprc"] = m_prob["auprc"]
            ranking = compute_topk_ranking_metrics(y_m_v5, p_misinfo)

            e2e_summary[mk] = {
                "oof_calibrated_metrics": m_oof,
                "fold_thresholds": fold_thresholds,
                "ranking": ranking,
            }
            ff1 = m_oof["class_metrics"][MISINFO_BINARY_NAMES[1]]["f1"] * 100
            print(
                f"{mk:<24} | {m_prob['auroc']:7.4f} | {m_prob['auprc']:7.4f} | "
                f"{ranking['top_5pct']['recall']*100:6.1f}% | {ranking['top_10pct']['recall']*100:6.1f}% | "
                f"{ranking['top_10pct']['lift']:7.2f}x | {ff1:6.2f}%"
            )
            if m_prob["auprc"] > best_e2e_auprc:
                best_e2e_auprc = m_prob["auprc"]
                best_e2e_mk = mk

        # Xuất file predictions chuẩn Demo cho mô hình 2 tầng tốt nhất
        if best_e2e_mk is not None:
            vp_best = e2e_cond_probs[best_e2e_mk][v5_idx_in_all]
            p_m_best = p_r_v5 * vp_best[:, 0]
            ft = e2e_summary[best_e2e_mk]["fold_thresholds"]
            for loc_i, orig_i in enumerate(v5_idx_in_all):
                th = all_threads[orig_i]
                ev = th["event"]
                pr = float(p_r_v5[loc_i])
                pf, pt, pu = float(vp_best[loc_i, 0]), float(vp_best[loc_i, 1]), float(vp_best[loc_i, 2])
                four_p = [1.0 - pr, pr * pf, pr * pt, pr * pu]
                demo_stage2_predictions.append({
                    "thread_id": str(th["thread_id"]),
                    "event": ev,
                    "rumour_true": int(th["label"]),
                    "veracity_true": int(extract_veracity_label(th)),
                    "four_class_true": int(extract_four_class_label(th)),
                    "misinfo_true": int(y_m_v5[loc_i]),
                    "p_rumour": round(pr, 6),
                    "p_false_given_rumour": round(pf, 6),
                    "p_true_given_rumour": round(pt, 6),
                    "p_unverified_given_rumour": round(pu, 6),
                    "p_misinfo_joint": round(float(p_m_best[loc_i]), 6),
                    "four_class_pred": int(np.argmax(four_p)),
                    "misinfo_pred": int(p_m_best[loc_i] >= ft[ev]),
                    "model_name": f"2-Stage UC-TTT + {best_e2e_mk}",
                })

            pred_out = out_dir / "stage2_best_ucttt_nli_predictions.json"
            with open(pred_out, "w", encoding="utf-8") as f:
                json.dump(demo_stage2_predictions, f, indent=2, ensure_ascii=False)
            print(f"\n[OK] Đã lưu dự đoán 2 tầng tốt nhất ({best_e2e_mk}) cho Demo -> {pred_out}")

    # In Top-10 Feature Importances của SNA-LightGBM (+ NLI)
    top_fi = res_task_a["feature_importances"].get("sna_lgbm_nli", [])
    if top_fi:
        print("\n--- TOP 10 ĐẶC TRƯNG QUAN TRỌNG NHẤT PHÁT HIỆN MISINFORMATION (SNA-LightGBM + NLI) ---")
        for rank, item in enumerate(top_fi[:10], 1):
            print(f"  {rank:2d}. {item['feature']:<32s} (importance = {item['importance']:.1f})")

    full_report = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "using_real_nli": using_real_nli,
        "nli_path": args.nli_path if using_real_nli else None,
        "include_extra_events_in_train": include_extra,
        "task_a_resolved_false_vs_true": {k: v for k, v in res_task_a.items() if k != "oof_probs_loeo"},
        "task_b_veracity_3class": {k: v for k, v in res_task_b.items() if k != "oof_probs_loeo"},
        "task_c_end_to_end_2stage": e2e_summary,
        "best_e2e_model": best_e2e_mk if stage1_oof else None,
    }
    res_file = out_dir / "stage2_benchmark_results.json"
    with open(res_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Đã lưu toàn bộ kết quả Benchmark Tầng 2 -> {res_file}")


if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    main()
