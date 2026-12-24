"""SHAP Explainability (Exact TreeSHAP) cho Tầng 2 — Phát hiện Thông tin Sai lệch (48-d SNA + DeBERTa-NLI).

Lấy cảm hứng từ hướng Explainable Misinformation Detection (Patel et al., arXiv:2510.18918, 2025),
script sử dụng thuật toán Exact TreeSHAP (Lundberg et al., Nature Machine Intelligence 2020)
tích hợp gốc trong LightGBM (`pred_contrib=True`) — hoàn toàn tương đương toán học với
`shap.TreeExplainer`, không phát sinh xung đột thư viện Python 3.13 / NumPy 2.x trên Kaggle.

Phân tích hoàn toàn Out-of-Fold (OOF) — KHÔNG rò rỉ dữ liệu train — trên 3 góc nhìn:
  1. Resolved Veracity (5-Fold Stratified CV, 1,323 luồng: 360 False vs 963 True):
     Giải thích tín hiệu nào phân tách Tin sai lệch (False) khỏi Tin đồn đúng (True).
  2. Resolved Veracity (4-Event LOEO Cross-Event, 1,323 luồng):
     Kiểm chứng độ bền vững của tầm quan trọng đặc trưng khi sang sự kiện mới hoàn toàn (Spearman rho).
  3. End-to-End Misinformation (5-Fold Stratified CV, toàn bộ 5,447 luồng PHEME v5: 360 False vs 5,087 Rest):
     Giải thích tín hiệu nhận diện Tin sai lệch trên dòng tin thực tế mất cân bằng (6.61%).

Xuất ra:
  - shap_stage2_summary.json           : Toàn bộ bảng xếp hạng Top-48 Mean |SHAP|, tỷ trọng 4 nhóm SNA+NLI,
                                         Spearman rho CV5 vs LOEO, OOF AUROC/F1, và giải thích cục bộ 3 case thật.
  - shap_global_resolved_vs_true.png   : Hình 2 khung — (A) Beeswarm Top-15 + (B) Tỷ trọng 4 nhóm SNA+NLI (CV5 vs LOEO).
  - shap_global_e2e_misinfo.png        : Hình 2 khung — (A) Beeswarm Top-15 E2E (5,447 luồng) + (B) Top-12 Mean |SHAP|.
  - shap_local_cases_stage2.png        : Giải thích cục bộ (Local Waterfall) cho 3 case Misinformation tiêu biểu thật.
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_stage2_misinfo import (
    PHEME_4_RESOLVED_EVENTS,
    PHEME_5_EVENTS,
    compute_sample_weights,
    make_gbm_classifier,
    set_seed,
)
from src.data.misinfo_features import (
    NLI_CRED_TEMPORAL_NAMES,
    NLI_CROWD_NAMES,
    SNA_WITH_NLI_NAMES,
    TOPOLOGY_NAMES,
    USER_CRED_NAMES,
    extract_misinfo_thread_features,
    load_nli_scores,
)
from src.data.veracity_labels import (
    extract_misinformation_binary_label,
    extract_veracity_label,
)

# 3 case Misinformation thật tiêu biểu trong Báo cáo Final & Demo
SIGNATURE_CASES: Tuple[Dict[str, str], ...] = (
    {
        "thread_id": "544277852968210432",
        "short_label": "@newscomauHQ (Sydney Siege)",
        "claim_vi": "Tin giả: 'Đóng cửa không phận Sydney'",
    },
    {
        "thread_id": "552978476605923328",
        "short_label": "@Renzo_Soprano (Charlie Hebdo)",
        "claim_vi": "Tin giả: 'Gán nhầm tranh cho Banksy'",
    },
    {
        "thread_id": "581300992194572288",
        "short_label": "@slone (Germanwings Crash)",
        "claim_vi": "Tin giả: 'Phi công cải đạo Hồi giáo'",
    },
)

# Ánh xạ 4 nhóm đặc trưng SNA + NLI
GROUP_DEFS: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("group_a_user_cred", "Nhóm A: User Credibility (16-d)", "#2563EB", USER_CRED_NAMES),
    ("group_b_topology", "Nhóm B: Cascade Topology & Virality (12-d)", "#059669", TOPOLOGY_NAMES),
    ("group_c_nli_crowd", "Nhóm C: NLI Crowd-Debunking (10-d)", "#D97706", NLI_CROWD_NAMES),
    ("group_d_nli_cred_temp", "Nhóm D: Cred-Weighted NLI & Temporal (10-d)", "#DC2626", NLI_CRED_TEMPORAL_NAMES),
)

FEATURE_TO_GROUP: Dict[str, str] = {}
GROUP_COLOR_MAP: Dict[str, str] = {}
GROUP_LABEL_MAP: Dict[str, str] = {}
for _gid, _glabel, _gcolor, _fnames in GROUP_DEFS:
    GROUP_COLOR_MAP[_gid] = _gcolor
    GROUP_LABEL_MAP[_gid] = _glabel
    for _fn in _fnames:
        FEATURE_TO_GROUP[_fn] = _gid

# Nhãn hiển thị gọn, dễ đọc cho toàn bộ 48 đặc trưng SNA + NLI
FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    # Group A — User Credibility (16)
    "src_verified": "Source Verified Badge [A]",
    "src_has_desc": "Source Has Bio [A]",
    "src_default_img": "Source Default Avatar [A]",
    "src_account_age_log": "Source Account Age (log) [A]",
    "src_log_followers": "Source Followers (log) [A]",
    "src_log_friends": "Source Following (log) [A]",
    "src_log_statuses": "Source Tweet Count (log) [A]",
    "src_log_favourites": "Source Favourites (log) [A]",
    "src_log_listed": "Source Listed Count (log) [A]",
    "src_reputation_ratio": "Source Reputation Ratio [A]",
    "src_activity_rate": "Source Activity Rate [A]",
    "src_engagement_ratio": "Source Engagement Ratio [A]",
    "crowd_verified_rate": "Crowd Verified Rate [A]",
    "crowd_mean_log_followers": "Crowd Mean Followers (log) [A]",
    "crowd_max_log_followers": "Crowd Max Followers (log) [A]",
    "src_minus_crowd_followers": "Source − Crowd Followers [A]",
    # Group B — Cascade Topology & Temporal (12)
    "log_num_reactions": "Reaction Count (log) [B]",
    "max_depth": "Cascade Max Depth [B]",
    "mean_depth": "Cascade Mean Depth [B]",
    "max_breadth": "Cascade Max Breadth (log) [B]",
    "direct_reply_ratio": "Direct-to-Root Reply Ratio [B]",
    "structural_virality": "Structural Virality (Wiener) [B]",
    "log_first_reply_min": "First Reply Latency (log) [B]",
    "log_median_reply_min": "Median Reply Latency (log) [B]",
    "log_duration_min": "Cascade Duration (log min) [B]",
    "reply_velocity_per_hr": "Reply Velocity / hr (log) [B]",
    "self_reply_rate": "Author Self-Reply Rate [B]",
    "unique_user_ratio": "Unique Responder Ratio [B]",
    # Group C — NLI Crowd-Debunking (10)
    "nli_mean_contradict": "NLI Mean Contradict [C]",
    "nli_max_contradict": "NLI Max Contradict [C]",
    "nli_p90_contradict": "NLI P90 Contradict [C]",
    "nli_frac_strong_contradict": "NLI Strong Contradict Frac [C]",
    "nli_mean_entail": "NLI Mean Entailment [C]",
    "nli_max_entail": "NLI Max Entailment [C]",
    "nli_frac_strong_entail": "NLI Strong Entail Frac [C]",
    "nli_mean_neutral": "NLI Mean Neutral [C]",
    "nli_contradict_to_entail_ratio": "NLI Contradict/Entail Ratio [C]",
    "nli_net_debunk_score": "NLI Net Debunk Score [C]",
    # Group D — Credibility-Weighted Debunking & Temporal (10)
    "cred_weighted_contradict": "Cred-Weighted Contradict [D]",
    "cred_weighted_entail": "Cred-Weighted Entailment [D]",
    "cred_weighted_net_debunk": "Cred-Weighted Net Debunk [D]",
    "verified_contradict_mean": "Verified Users Contradict [D]",
    "verified_contradict_log_count": "Verified Debunkers (log) [D]",
    "debunker_vs_source_cred_diff": "Debunker − Source Cred [D]",
    "early_half_contradict": "Early-Half Contradict [D]",
    "late_half_contradict": "Late-Half Contradict [D]",
    "debunk_escalation": "Debunk Escalation (Late−Early) [D]",
    "log_first_debunk_min": "Time to 1st Debunk (log) [D]",
}


def display_name(feature: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(feature, feature)


def compute_oof_treeshap(
    X: np.ndarray,
    y: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
    sample_weight_mode: str = "sqrt",
) -> Dict[str, Any]:
    """Tính Exact Out-of-Fold TreeSHAP (log-odds space) cho LightGBM binary classifier.

    Sử dụng `clf.booster_.predict(X_te, pred_contrib=True)`:
      - Cột `[:, :-1]` là giá trị TreeSHAP chính xác cho từng đặc trưng (đơn vị: log-odds).
      - Cột `[:, -1]` là giá trị kỳ vọng cơ sở (expected base margin).
      - Tính chất cộng tính chính xác: `base_value + sum(shap_values) == raw_margin`
        và `sigmoid(raw_margin) == P(y=1 | x)`.
    """
    n, d = X.shape
    shap_oof = np.zeros((n, d), dtype=np.float64)
    base_oof = np.zeros(n, dtype=np.float64)
    prob_oof = np.zeros(n, dtype=np.float64)
    raw_oof = np.zeros(n, dtype=np.float64)
    covered = np.zeros(n, dtype=bool)

    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        y_tr = y[tr_idx]
        sw_tr = compute_sample_weights(y_tr, mode=sample_weight_mode)
        clf = make_gbm_classifier("lgbm", num_classes=2, seed=seed + fold_idx)
        clf.fit(X[tr_idx], y_tr, sample_weight=sw_tr)

        contrib = np.asarray(clf.booster_.predict(X[te_idx], pred_contrib=True), dtype=np.float64)
        probs = clf.predict_proba(X[te_idx])[:, 1]
        raw_margin = np.asarray(clf.booster_.predict(X[te_idx], raw_score=True), dtype=np.float64)

        shap_oof[te_idx] = contrib[:, :d]
        base_oof[te_idx] = contrib[:, d]
        prob_oof[te_idx] = probs
        raw_oof[te_idx] = raw_margin
        covered[te_idx] = True

    idx = np.where(covered)[0]
    additivity_err = float(np.max(np.abs((base_oof[idx] + shap_oof[idx].sum(axis=1)) - raw_oof[idx])))
    prob_err = float(np.max(np.abs(expit(raw_oof[idx]) - prob_oof[idx])))

    y_cov = y[idx]
    p_cov = prob_oof[idx]
    auroc = float(roc_auc_score(y_cov, p_cov)) if len(np.unique(y_cov)) > 1 else None
    auprc = float(average_precision_score(y_cov, p_cov)) if len(np.unique(y_cov)) > 1 else None
    f1_05 = float(f1_score(y_cov, (p_cov >= 0.5).astype(int), zero_division=0))

    # Best F1 across threshold grid (chỉ để tham khảo, AUROC/AUPRC là chỉ số chính không phụ thuộc ngưỡng)
    best_f1, best_th = f1_05, 0.5
    for th in np.linspace(0.10, 0.85, 76):
        f1_t = float(f1_score(y_cov, (p_cov >= th).astype(int), zero_division=0))
        if f1_t > best_f1:
            best_f1, best_th = f1_t, float(th)

    return {
        "shap_values": shap_oof,
        "base_values": base_oof,
        "probs": prob_oof,
        "raw_margins": raw_oof,
        "covered_mask": covered,
        "metrics": {
            "n_samples": int(len(idx)),
            "n_positive": int(y_cov.sum()),
            "auroc": round(auroc, 4) if auroc is not None else None,
            "auprc": round(auprc, 4) if auprc is not None else None,
            "f1_at_05": round(f1_05, 4),
            "best_f1_oof": round(best_f1, 4),
            "best_threshold": round(best_th, 3),
            "max_additivity_error": additivity_err,
            "max_prob_reconstruction_error": prob_err,
        },
    }


def summarize_shap_results(
    X: np.ndarray,
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    covered_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Tổng hợp Mean |SHAP|, hướng tương quan (Spearman r giữa giá trị đặc trưng và SHAP) và tỷ trọng 4 nhóm."""
    if covered_mask is not None:
        X_use = X[covered_mask]
        S_use = shap_values[covered_mask]
    else:
        X_use = X
        S_use = shap_values

    mean_abs = np.mean(np.abs(S_use), axis=0)
    total_abs = float(np.sum(mean_abs)) + 1e-12

    ranking: List[Dict[str, Any]] = []
    for j, fname in enumerate(feature_names):
        col_x = X_use[:, j]
        col_s = S_use[:, j]
        if np.std(col_x) > 1e-10 and np.std(col_s) > 1e-10:
            corr = float(spearmanr(col_x, col_s).statistic)
            if math.isnan(corr):
                corr = 0.0
        else:
            corr = 0.0

        direction = (
            "higher_pushes_misinfo" if corr > 0.08
            else ("higher_pushes_true_or_nonmisinfo" if corr < -0.08 else "mixed_or_nonlinear")
        )
        ranking.append({
            "feature": fname,
            "display_name": display_name(fname),
            "group": FEATURE_TO_GROUP.get(fname, "other"),
            "mean_abs_shap": round(float(mean_abs[j]), 5),
            "share_pct": round(float(100.0 * mean_abs[j] / total_abs), 2),
            "spearman_val_vs_shap": round(corr, 4),
            "direction": direction,
        })

    ranking.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    for rank_i, item in enumerate(ranking, start=1):
        item["rank"] = rank_i

    # Tỷ trọng đóng góp theo 4 nhóm SNA + NLI (tổng chính xác = 100%)
    group_shares: Dict[str, Dict[str, Any]] = {}
    for gid, glabel, gcolor, fnames in GROUP_DEFS:
        idxs = [i for i, fn in enumerate(feature_names) if fn in fnames]
        g_sum = float(np.sum(mean_abs[idxs])) if idxs else 0.0
        group_shares[gid] = {
            "label": glabel,
            "color": gcolor,
            "n_features": len(idxs),
            "sum_mean_abs_shap": round(g_sum, 5),
            "share_pct": round(float(100.0 * g_sum / total_abs), 2),
        }

    return {
        "total_mean_abs_shap": round(total_abs, 5),
        "feature_ranking": ranking,
        "group_shares": group_shares,
    }


def extract_local_case_explanation(
    thread_idx: int,
    thread: Dict[str, Any],
    X: np.ndarray,
    oof_result: Dict[str, Any],
    feature_names: Sequence[str],
    top_k: int = 8,
) -> Dict[str, Any]:
    """Trích xuất giải thích cục bộ Top-K đặc trưng đẩy tăng/giảm log-odds cho 1 luồng cụ thể."""
    sv = oof_result["shap_values"][thread_idx]
    bv = float(oof_result["base_values"][thread_idx])
    prob = float(oof_result["probs"][thread_idx])
    raw_m = float(oof_result["raw_margins"][thread_idx])
    vals = X[thread_idx]

    order = np.argsort(-np.abs(sv))[:top_k]
    top_factors = []
    for j in order:
        fn = feature_names[int(j)]
        top_factors.append({
            "feature": fn,
            "display_name": display_name(fn),
            "group": FEATURE_TO_GROUP.get(fn, "other"),
            "feature_value": round(float(vals[int(j)]), 4),
            "shap_value": round(float(sv[int(j)]), 5),
        })

    src = thread["source_tweet"]
    u = src.get("raw_user") or src.get("user") or {}
    return {
        "thread_id": str(thread["thread_id"]),
        "event": str(thread.get("event", "")),
        "screen_name": str(u.get("screen_name", "unknown")),
        "source_text": str(src.get("text", "")),
        "num_reactions": len(thread.get("reactions", [])),
        "true_veracity": extract_veracity_label(thread),
        "base_log_odds": round(bv, 4),
        "base_prob": round(float(expit(bv)), 4),
        "final_log_odds": round(raw_m, 4),
        "oof_prob": round(prob, 4),
        "top_factors": top_factors,
    }


def _plot_beeswarm_panel(
    ax: plt.Axes,
    X: np.ndarray,
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    top_k: int = 15,
    title: str = "",
    neg_label: str = "True Rumour",
    pos_label: str = "False (Misinfo)",
    seed: int = 42,
):
    """Vẽ biểu đồ SHAP Beeswarm sạch sẽ bằng thuần Matplotlib (x = TreeSHAP log-odds, màu = giá trị đặc trưng)."""
    rng = np.random.default_rng(seed)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_idx = np.argsort(-mean_abs)[:top_k][::-1]  # dưới lên trên (top-1 ở trên cùng)

    # Giữ tối đa 1,500 điểm khi vẽ để không nặng file PNG mà vẫn giữ nguyên phân phối
    n = X.shape[0]
    if n > 1500:
        sample_rows = rng.choice(n, size=1500, replace=False)
    else:
        sample_rows = np.arange(n)

    cmap = plt.get_cmap("coolwarm")
    ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)

    for y_pos, feat_j in enumerate(top_idx):
        s_vals = shap_values[sample_rows, feat_j]
        x_vals = X[sample_rows, feat_j]

        # Chuẩn hóa màu theo phân vị [5%, 95%] để tránh outlier bóp nghẹt thang màu
        lo, hi = np.percentile(x_vals, 5), np.percentile(x_vals, 95)
        if hi - lo > 1e-9:
            c_norm = np.clip((x_vals - lo) / (hi - lo), 0.0, 1.0)
        else:
            c_norm = np.full_like(x_vals, 0.5, dtype=np.float64)

        # Jitter thông minh tỷ lệ mật độ quanh 0 để tạo hiệu ứng beeswarm mịn
        jitter = rng.normal(loc=0.0, scale=0.14, size=len(s_vals))
        jitter = np.clip(jitter, -0.34, 0.34)
        ax.scatter(
            s_vals,
            y_pos + jitter,
            c=c_norm,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=11,
            alpha=0.72,
            edgecolors="none",
            zorder=3,
            rasterized=True,
        )

    labels = [display_name(feature_names[j]) for j in top_idx]
    ax.set_yticks(np.arange(top_k))
    ax.set_yticklabels(labels, fontsize=8.8)

    # Tô nhẹ nhãn trục Y theo màu nhóm SNA để người đọc nhận ra nhóm A/B/C/D ngay lập tức
    for tick_lbl, feat_j in zip(ax.get_yticklabels(), top_idx):
        gid = FEATURE_TO_GROUP.get(feature_names[feat_j], "")
        if gid in GROUP_COLOR_MAP:
            tick_lbl.set_color("#1E293B")

    ax.set_xlabel(f"TreeSHAP Impact (log-odds)   [← {neg_label}  |  {pos_label} →]", fontsize=9.2, fontweight="bold")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Colorbar nhỏ gọn ở góc phải dưới của panel
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.032, pad=0.02, aspect=26)
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low", "Mid", "High"])
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Feature Value", fontsize=8.5)


def plot_global_resolved_vs_true(
    X_res: np.ndarray,
    oof_cv5: Dict[str, Any],
    summary_cv5: Dict[str, Any],
    summary_loeo: Dict[str, Any],
    spearman_cv5_loeo: float,
    feature_names: Sequence[str],
    out_path: Path,
):
    """Hình 1: Global SHAP Beeswarm (Top 15) + Đối chiếu tỷ trọng 4 nhóm SNA+NLI giữa CV5 và LOEO."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 6.6), gridspec_kw={"width_ratios": [1.38, 1.0]}
    )

    m_cv = oof_cv5["metrics"]
    _plot_beeswarm_panel(
        ax1,
        X=X_res[oof_cv5["covered_mask"]],
        shap_values=oof_cv5["shap_values"][oof_cv5["covered_mask"]],
        feature_names=feature_names,
        top_k=15,
        title=f"(A) Top-15 TreeSHAP Drivers — False vs True (OOF CV5, AUROC={m_cv['auroc']:.3f})",
        neg_label="True Rumour",
        pos_label="False (Misinfo)",
    )

    # Panel B: So sánh % tỷ trọng 4 nhóm SNA + NLI giữa CV5 (In-Event) vs LOEO (Cross-Event)
    gids = [g[0] for g in GROUP_DEFS]
    short_labels = [
        "Nhóm A:\nUser Credibility\n(16 đặc trưng)",
        "Nhóm B:\nCascade Topology\n& Virality (12)",
        "Nhóm C:\nNLI Crowd-\nDebunking (10)",
        "Nhóm D:\nCred-Weighted\nNLI & Time (10)",
    ]
    cv_vals = [summary_cv5["group_shares"][g]["share_pct"] for g in gids]
    loeo_vals = [summary_loeo["group_shares"][g]["share_pct"] for g in gids]
    colors = [GROUP_COLOR_MAP[g] for g in gids]

    y = np.arange(len(gids))
    h = 0.35
    bars_cv = ax2.barh(y - h / 2, cv_vals, height=h, color=colors, alpha=0.92, edgecolor="#0F172A", linewidth=0.6, label="5-Fold Stratified CV")
    bars_loeo = ax2.barh(y + h / 2, loeo_vals, height=h, color=colors, alpha=0.42, edgecolor="#0F172A", linewidth=0.7, hatch="//", label="4-Event Cross-Event LOEO")

    for b in bars_cv:
        w = b.get_width()
        ax2.text(w + 0.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    for b in bars_loeo:
        w = b.get_width()
        ax2.text(w + 0.8, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, color="#334155")

    ax2.set_yticks(y)
    ax2.set_yticklabels(short_labels, fontsize=8.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(max(cv_vals), max(loeo_vals)) + 13.0)
    ax2.set_xlabel("Share of Total Mean |SHAP| (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(B) Attribution Share by SNA + NLI Group (CV5 vs LOEO)", fontsize=10.5, fontweight="bold", pad=28, color="#0F172A")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Legend gọn đặt ngay dưới tiêu đề Panel B (không bao giờ đè lên thanh bar!)
    leg_handles = [
        mpatches.Patch(facecolor="#475569", alpha=0.92, edgecolor="#0F172A", label="5-Fold Stratified CV (solid)"),
        mpatches.Patch(facecolor="#94A3B8", alpha=0.45, edgecolor="#0F172A", hatch="//", label="4-Event LOEO (hatched)"),
    ]
    ax2.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        fontsize=8.3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    # Tóm tắt tỷ trọng tổng NLI (C+D) vs SNA thuần (A+B) + Spearman stability đặt ở chân hình (không bao giờ đè bar!)
    nli_cv = summary_cv5["group_shares"]["group_c_nli_crowd"]["share_pct"] + summary_cv5["group_shares"]["group_d_nli_cred_temp"]["share_pct"]
    nli_loeo = summary_loeo["group_shares"]["group_c_nli_crowd"]["share_pct"] + summary_loeo["group_shares"]["group_d_nli_cred_temp"]["share_pct"]
    sna_cv = 100.0 - nli_cv
    sna_loeo = 100.0 - nli_loeo
    footer_note = (
        f"Tổng hợp 4 nhóm:  NLI + Cred-Weighted (C+D) = {nli_cv:.1f}% (CV5) / {nli_loeo:.1f}% (LOEO)   |   "
        f"SNA User + Topology (A+B) = {sna_cv:.1f}% (CV5) / {sna_loeo:.1f}% (LOEO)   |   "
        f"Độ ổn định thứ hạng 48 đặc trưng: Spearman ρ = {spearman_cv5_loeo:.3f}"
    )
    fig.text(
        0.5, 0.015, footer_note,
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9),
    )

    fig.suptitle(
        f"Stage-2 Misinformation Explainability (Exact OOF TreeSHAP — PHEME v5 Resolved Veracity, N={m_cv['n_samples']:,})",
        fontsize=12.0, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.945])
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_global_e2e_misinfo(
    X_all: np.ndarray,
    oof_e2e: Dict[str, Any],
    summary_e2e: Dict[str, Any],
    feature_names: Sequence[str],
    out_path: Path,
):
    """Hình 2: Global SHAP Beeswarm + Top-12 Mean |SHAP| cho bài toán End-to-End 5,447 luồng PHEME v5."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 6.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    m = oof_e2e["metrics"]
    _plot_beeswarm_panel(
        ax1,
        X=X_all[oof_e2e["covered_mask"]],
        shap_values=oof_e2e["shap_values"][oof_e2e["covered_mask"]],
        feature_names=feature_names,
        top_k=15,
        title=f"(A) Top-15 TreeSHAP Drivers — E2E Misinformation (N={m['n_samples']:,}, AUROC={m['auroc']:.3f})",
        neg_label="Non-Misinfo",
        pos_label="False (Misinfo)",
    )

    top12 = summary_e2e["feature_ranking"][:12]
    y = np.arange(len(top12))
    vals = [r["mean_abs_shap"] for r in top12]
    bar_colors = [GROUP_COLOR_MAP.get(r["group"], "#64748B") for r in top12]
    labels = [r["display_name"] for r in top12]

    bars = ax2.barh(y, vals, color=bar_colors, alpha=0.9, edgecolor="#0F172A", linewidth=0.5)
    for b, r in zip(bars, top12):
        w = b.get_width()
        ax2.text(w + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{w:.3f} ({r['share_pct']:.1f}%)", va="center", fontsize=8.2, color="#0F172A")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(vals) * 1.32)
    ax2.set_xlabel("Mean |TreeSHAP| (log-odds)", fontsize=9.2, fontweight="bold")
    ax2.set_title("(B) Top-12 Feature Importance Colored by SNA + NLI Group", fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Legend theo 4 nhóm kèm % đóng góp đặt gọn ở chân hình (không bao giờ đè lên bar dù phân bố đều!)
    handles = []
    for gid, glabel, gcolor, _ in GROUP_DEFS:
        pct = summary_e2e["group_shares"][gid]["share_pct"]
        short_g = glabel.split("(")[0].strip()
        handles.append(mpatches.Patch(color=gcolor, label=f"{short_g}: {pct:.1f}%"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=8.4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.012),
    )

    fig.suptitle(
        "End-to-End Misinformation Stream Explainability (Exact OOF TreeSHAP — All 5,447 PHEME v5 Threads)",
        fontsize=12.0, fontweight="bold", y=0.985, color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.065, 1.0, 0.945])
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_local_cases(
    cases: List[Dict[str, Any]],
    out_path: Path,
):
    """Hình 3: Giải thích cục bộ (Local TreeSHAP Top-8 Factors) cho 3 case Misinformation thật tiêu biểu."""
    if not cases:
        return
    n_cases = len(cases)
    fig, axes = plt.subplots(1, n_cases, figsize=(5.4 * n_cases, 5.8), squeeze=False)
    axes_flat = axes[0]

    for ax, case in zip(axes_flat, cases):
        factors = case["top_factors"]
        y = np.arange(len(factors))
        shaps = [f["shap_value"] for f in factors]
        colors = ["#DC2626" if s >= 0 else "#2563EB" for s in shaps]
        labels = [f"{f['display_name']}\n(val={f['feature_value']:.2f})" for f in factors]

        ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.0, zorder=1)
        bars = ax.barh(y, shaps, color=colors, alpha=0.88, edgecolor="#0F172A", linewidth=0.5, zorder=2)

        lim = max(max(abs(s) for s in shaps), 0.1) * 1.38
        ax.set_xlim(-lim, lim)
        for b, s in zip(bars, shaps):
            offset = lim * 0.03
            if s >= 0:
                ax.text(s + offset, b.get_y() + b.get_height() / 2, f"+{s:.2f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#991B1B")
            else:
                ax.text(s - offset, b.get_y() + b.get_height() / 2, f"{s:.2f}", va="center", ha="right", fontsize=8.2, fontweight="bold", color="#1E40AF")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.0)
        ax.invert_yaxis()
        ax.set_xlabel("TreeSHAP (log-odds)", fontsize=8.8, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        meta_label = case.get("short_label", f"@{case['screen_name']} ({case['event']})")
        claim = case.get("claim_vi", "")
        subtitle = (
            f"{meta_label}\n"
            f"{claim}\n"
            f"Base={case['base_prob']*100:.1f}% → OOF P(False|R)={case['oof_prob']*100:.1f}%"
        )
        ax.set_title(subtitle, fontsize=9.0, fontweight="bold", pad=9, color="#0F172A")

    red_p = mpatches.Patch(color="#DC2626", label="Đẩy TĂNG xác suất Misinformation (False)")
    blue_p = mpatches.Patch(color="#2563EB", label="Đẩy GIẢM xác suất Misinformation (True)")
    fig.legend(handles=[red_p, blue_p], loc="lower center", ncol=2, fontsize=9.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Local TreeSHAP Explanations on 3 Real Misinformation Cases (Out-of-Fold Stage-2 SNA + NLI)",
        fontsize=11.8, fontweight="bold", y=0.99, color="#0F172A",
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.93])
    os.makedirs(out_path.parent, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Exact TreeSHAP Explainability for Stage-2 Misinformation (48-d SNA + NLI)")
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--nli_path", type=str, default=str(ROOT / "data/processed/nli_stance_scores.pt"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "results/shap_explainability"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    t0 = time.time()
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 88)
    print(" STAGE-2 MISINFORMATION EXPLAINABILITY — EXACT OOF TREESHAP (48-d SNA + DeBERTa-NLI)")
    print("=" * 88)

    with open(args.data_path, "rb") as f:
        all_threads = pickle.load(f)
    v5_threads = [
        th for th in all_threads
        if th.get("event") in PHEME_5_EVENTS and len(th.get("reactions", [])) >= 1
    ]
    print(f"[OK] Loaded PHEME v5 (min_reactions >= 1): {len(v5_threads):,} threads.")

    nli_scores = None
    using_real_nli = False
    if os.path.exists(args.nli_path):
        nli_scores = load_nli_scores(args.nli_path)
        using_real_nli = True
        print(f"[OK] Loaded REAL DeBERTa-NLI scores: {len(nli_scores):,} reply pairs.")
    else:
        print(f"[WARN] Không thấy {args.nli_path} -> fallback regex stance (khuyên chạy kèm nli_stance_scores.pt!).")

    # Rút trích ma trận 48 đặc trưng SNA + NLI cho toàn bộ 5,447 luồng
    X_all = np.stack([
        extract_misinfo_thread_features(th, nli_scores=nli_scores, include_nli=True)
        for th in v5_threads
    ], axis=0).astype(np.float64)
    y_e2e = np.array([extract_misinformation_binary_label(th) for th in v5_threads], dtype=np.int64)

    # Tập con Resolved Veracity (False=1 vs True=0, 1,323 luồng trên 4 sự kiện có đủ cả 2 lớp)
    res_mask = np.array([
        extract_veracity_label(th) in (0, 1) and th.get("event") in PHEME_4_RESOLVED_EVENTS
        for th in v5_threads
    ], dtype=bool)
    res_indices = np.where(res_mask)[0]
    res_threads = [v5_threads[i] for i in res_indices]
    X_res = X_all[res_indices]
    y_res = np.array([1 if extract_veracity_label(th) == 0 else 0 for th in res_threads], dtype=np.int64)
    print(
        f"[Split] Resolved False vs True: N={len(res_threads):,} "
        f"(False={int(y_res.sum())}, True={int((y_res == 0).sum())}) | "
        f"E2E Stream: N={len(v5_threads):,} (Misinfo={int(y_e2e.sum())}, {100.0*y_e2e.mean():.2f}%)"
    )

    # --- 1. Resolved Veracity — 5-Fold Stratified CV OOF TreeSHAP ---
    skf_res = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    splits_res_cv5 = list(skf_res.split(X_res, y_res))
    oof_res_cv5 = compute_oof_treeshap(X_res, y_res, splits_res_cv5, seed=args.seed)
    sum_res_cv5 = summarize_shap_results(X_res, oof_res_cv5["shap_values"], SNA_WITH_NLI_NAMES, oof_res_cv5["covered_mask"])

    # --- 2. Resolved Veracity — 4-Event LOEO OOF TreeSHAP ---
    splits_res_loeo = []
    for ev in PHEME_4_RESOLVED_EVENTS:
        te_idx = np.where(np.array([th["event"] == ev for th in res_threads]))[0]
        tr_idx = np.where(np.array([th["event"] != ev for th in res_threads]))[0]
        splits_res_loeo.append((tr_idx, te_idx))
    oof_res_loeo = compute_oof_treeshap(X_res, y_res, splits_res_loeo, seed=args.seed)
    sum_res_loeo = summarize_shap_results(X_res, oof_res_loeo["shap_values"], SNA_WITH_NLI_NAMES, oof_res_loeo["covered_mask"])

    # Spearman rank correlation giữa CV5 và LOEO trên cả 48 đặc trưng
    cv5_imp_map = {r["feature"]: r["mean_abs_shap"] for r in sum_res_cv5["feature_ranking"]}
    loeo_imp_map = {r["feature"]: r["mean_abs_shap"] for r in sum_res_loeo["feature_ranking"]}
    vec_cv5 = np.array([cv5_imp_map[fn] for fn in SNA_WITH_NLI_NAMES])
    vec_loeo = np.array([loeo_imp_map[fn] for fn in SNA_WITH_NLI_NAMES])
    sp_res = spearmanr(vec_cv5, vec_loeo)
    spearman_cv5_loeo = float(sp_res.statistic) if not math.isnan(float(sp_res.statistic)) else 0.0
    spearman_pval = float(sp_res.pvalue) if not math.isnan(float(sp_res.pvalue)) else 1.0

    # --- 3. End-to-End Misinformation (5,447 luồng) — 5-Fold Stratified CV OOF TreeSHAP ---
    skf_e2e = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    splits_e2e_cv5 = list(skf_e2e.split(X_all, y_e2e))
    oof_e2e_cv5 = compute_oof_treeshap(X_all, y_e2e, splits_e2e_cv5, seed=args.seed)
    sum_e2e_cv5 = summarize_shap_results(X_all, oof_e2e_cv5["shap_values"], SNA_WITH_NLI_NAMES, oof_e2e_cv5["covered_mask"])

    # --- 4. Local TreeSHAP cho 3 case Misinformation tiêu biểu ---
    res_tid_to_idx = {str(th["thread_id"]): idx for idx, th in enumerate(res_threads)}
    e2e_tid_to_idx = {str(th["thread_id"]): idx for idx, th in enumerate(v5_threads)}

    local_cases_resolved: List[Dict[str, Any]] = []
    local_cases_e2e: List[Dict[str, Any]] = []
    for meta in SIGNATURE_CASES:
        tid = meta["thread_id"]
        if tid in res_tid_to_idx:
            i_r = res_tid_to_idx[tid]
            exp_r = extract_local_case_explanation(i_r, res_threads[i_r], X_res, oof_res_cv5, SNA_WITH_NLI_NAMES, top_k=8)
            exp_r["short_label"] = meta["short_label"]
            exp_r["claim_vi"] = meta["claim_vi"]
            local_cases_resolved.append(exp_r)
        if tid in e2e_tid_to_idx:
            i_e = e2e_tid_to_idx[tid]
            exp_e = extract_local_case_explanation(i_e, v5_threads[i_e], X_all, oof_e2e_cv5, SNA_WITH_NLI_NAMES, top_k=8)
            exp_e["short_label"] = meta["short_label"]
            exp_e["claim_vi"] = meta["claim_vi"]
            local_cases_e2e.append(exp_e)

    # --- 5. Vẽ 3 biểu đồ chất lượng cao (300 DPI) ---
    fig1_path = out_dir / "shap_global_resolved_vs_true.png"
    fig2_path = out_dir / "shap_global_e2e_misinfo.png"
    fig3_path = out_dir / "shap_local_cases_stage2.png"

    plot_global_resolved_vs_true(
        X_res=X_res,
        oof_cv5=oof_res_cv5,
        summary_cv5=sum_res_cv5,
        summary_loeo=sum_res_loeo,
        spearman_cv5_loeo=spearman_cv5_loeo,
        feature_names=SNA_WITH_NLI_NAMES,
        out_path=fig1_path,
    )
    plot_global_e2e_misinfo(
        X_all=X_all,
        oof_e2e=oof_e2e_cv5,
        summary_e2e=sum_e2e_cv5,
        feature_names=SNA_WITH_NLI_NAMES,
        out_path=fig2_path,
    )
    plot_local_cases(local_cases_resolved, fig3_path)

    # --- 6. Lưu JSON kết quả đầy đủ ---
    payload = {
        "method": "Exact Out-of-Fold TreeSHAP (LightGBM pred_contrib=True, Lundberg et al. 2020)",
        "using_real_nli": using_real_nli,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 2),
        "resolved_false_vs_true_cv5": {
            "metrics": oof_res_cv5["metrics"],
            "summary": sum_res_cv5,
        },
        "resolved_false_vs_true_loeo": {
            "metrics": oof_res_loeo["metrics"],
            "summary": sum_res_loeo,
        },
        "cross_event_stability": {
            "spearman_rho_cv5_vs_loeo_48features": round(spearman_cv5_loeo, 4),
            "p_value": round(spearman_pval, 8),
        },
        "e2e_misinformation_cv5": {
            "metrics": oof_e2e_cv5["metrics"],
            "summary": sum_e2e_cv5,
        },
        "local_cases_resolved_cv5": local_cases_resolved,
        "local_cases_e2e_cv5": local_cases_e2e,
        "figures": {
            "global_resolved_vs_true": fig1_path.name,
            "global_e2e_misinfo": fig2_path.name,
            "local_cases_stage2": fig3_path.name,
        },
    }
    json_path = out_dir / "shap_stage2_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # --- 7. In báo cáo tóm tắt ra màn hình (để xem ngay trong log Kaggle!) ---
    print("\n" + "-" * 88)
    print(" [1] KIỂM CHỨNG HIỆU NĂNG OOF & TÍNH CỘNG TÍNH CHÍNH XÁC CỦA TREESHAP")
    print("-" * 88)
    for tag, res in [
        ("Resolved False vs True (CV5) ", oof_res_cv5["metrics"]),
        ("Resolved False vs True (LOEO)", oof_res_loeo["metrics"]),
        ("E2E Misinfo vs Rest (CV5)    ", oof_e2e_cv5["metrics"]),
    ]:
        print(
            f"  {tag} | N={res['n_samples']:4d} | AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} | "
            f"F1@0.5={res['f1_at_05']*100:5.2f}% | MaxAddErr={res['max_additivity_error']:.2e}"
        )

    print("\n" + "-" * 88)
    print(" [2] TỶ TRỌNG ĐÓNG GÓP 4 NHÓM SNA + NLI (% TỔNG MEAN |SHAP|)")
    print("-" * 88)
    print(f"  {'Nhóm đặc trưng':<44} | {'Res-CV5':>8} | {'Res-LOEO':>8} | {'E2E-CV5':>8}")
    print("  " + "-" * 78)
    for gid, glabel, _, _ in GROUP_DEFS:
        c1 = sum_res_cv5["group_shares"][gid]["share_pct"]
        c2 = sum_res_loeo["group_shares"][gid]["share_pct"]
        c3 = sum_e2e_cv5["group_shares"][gid]["share_pct"]
        print(f"  {glabel:<44} | {c1:7.2f}% | {c2:7.2f}% | {c3:7.2f}%")
    print(f"  -> Spearman rank correlation (48 features, CV5 vs LOEO): rho = {spearman_cv5_loeo:.4f} (p = {spearman_pval:.2e})")

    print("\n" + "-" * 88)
    print(" [3] TOP-15 ĐẶC TRƯNG QUAN TRỌNG NHẤT — RESOLVED FALSE vs TRUE (OOF CV5)")
    print("-" * 88)
    print(f"  {'#':>2} | {'Feature':<34} | {'Mean|SHAP|':>10} | {'Share':>7} | {'Spearman r':>10} | {'Hướng tác động'}")
    print("  " + "-" * 84)
    for item in sum_res_cv5["feature_ranking"][:15]:
        print(
            f"  {item['rank']:2d} | {item['display_name']:<34} | {item['mean_abs_shap']:10.4f} | "
            f"{item['share_pct']:6.2f}% | {item['spearman_val_vs_shap']:+10.3f} | {item['direction']}"
        )

    print("\n" + "-" * 88)
    print(" [4] GIẢI THÍCH CỤC BỘ 3 CASE MISINFORMATION THẬT (TOP-3 YẾU TỐ MỖI CASE)")
    print("-" * 88)
    for c in local_cases_resolved:
        print(f"  * {c['short_label']} [id={c['thread_id']}] -> Base={c['base_prob']*100:.1f}% -> OOF P(False|R)={c['oof_prob']*100:.1f}%")
        for tf in c["top_factors"][:3]:
            print(f"      - {tf['display_name']:<34} val={tf['feature_value']:7.3f}  |  SHAP={tf['shap_value']:+.3f}")

    print("\n" + "=" * 88)
    print(f" [DONE] Hoàn tất trong {time.time() - t0:.1f}s -> Lưu kết quả tại: {out_dir}")
    print(f"   - {json_path.name}")
    print(f"   - {fig1_path.name}")
    print(f"   - {fig2_path.name}")
    print(f"   - {fig3_path.name}")
    print("=" * 88)


if __name__ == "__main__":
    main()
