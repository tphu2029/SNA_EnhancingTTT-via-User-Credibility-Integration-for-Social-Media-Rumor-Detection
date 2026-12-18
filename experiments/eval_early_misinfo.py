"""Thực nghiệm Bước 4: Phát hiện sớm Misinformation theo thời gian thực (Early Detection) & Động lực Lan truyền (Spread Dynamics).

Đánh giá trên đúng chuẩn 4-Event LOEO (False vs True Rumour):
  1. Cắt cây phản hồi theo mốc thời gian: 15 phút, 30 phút, 60 phút, 120 phút, Toàn luồng (All)
  2. Cắt cây phản hồi theo số lượng phản hồi đầu tiên: 5, 10, 20, Toàn luồng (All)
  3. So sánh trực tiếp SNA-LightGBM (+ NLI Crowd-Debunking) vs SNA-LightGBM (w/o NLI) tại từng mốc
  4. Thống kê Structural Virality (chỉ số Wiener), First Debunk Time, và Credibility-Weighted Contradiction
     giữa 4 nhóm nhãn PHEME v5 (Non-rumour / False / True / Unverified)
  5. Tự động xuất JSON + biểu đồ chuẩn báo cáo results/figures/early_misinfo_detection.png.
"""
import argparse
import json
import os
import pickle
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_stage2_misinfo import (
    PHEME_4_RESOLVED_EVENTS,
    PHEME_5_EVENTS,
    compute_sample_weights,
    make_gbm_classifier,
)
from src.data.misinfo_features import (
    SNA_NO_NLI_NAMES,
    SNA_WITH_NLI_NAMES,
    extract_misinfo_thread_features,
    load_nli_scores,
)
from src.data.veracity_labels import (
    VERACITY_4CLASS_NAMES,
    extract_four_class_label,
    extract_veracity_label,
)
from src.utils.metrics import compute_binary_prob_metrics


def evaluate_horizon(
    threads_all: List[Dict[str, Any]],
    nli_scores: Optional[Dict[str, np.ndarray]],
    include_extra: bool,
    cutoff_minutes: Optional[float] = None,
    cutoff_reactions: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    y_all = np.array([1 if extract_veracity_label(th) == 0 else 0 for th in threads_all], dtype=np.int64)
    is_v5 = np.array([th["event"] in PHEME_5_EVENTS for th in threads_all], dtype=bool)
    is_eval = np.array([th["event"] in PHEME_4_RESOLVED_EVENTS for th in threads_all], dtype=bool)
    eval_idx = np.where(is_eval)[0]

    X_full = np.stack([
        extract_misinfo_thread_features(
            th, nli_scores=nli_scores, include_nli=True,
            cutoff_minutes=cutoff_minutes, cutoff_reactions=cutoff_reactions,
        )
        for th in threads_all
    ], axis=0)
    X_no_nli = X_full[:, : len(SNA_NO_NLI_NAMES)]

    out = {}
    for key, X in [("sna_lgbm_no_nli", X_no_nli), ("sna_lgbm_nli", X_full)]:
        oof_p = np.zeros(len(threads_all), dtype=np.float64)
        for ev in PHEME_4_RESOLVED_EVENTS:
            te_mask = np.array([th["event"] == ev for th in threads_all], dtype=bool)
            tr_mask = (~te_mask) if include_extra else (is_v5 & (~te_mask))
            tr_idx, te_idx = np.where(tr_mask)[0], np.where(te_mask)[0]
            clf = make_gbm_classifier("lgbm", num_classes=2, seed=seed)
            clf.fit(X[tr_idx], y_all[tr_idx], sample_weight=compute_sample_weights(y_all[tr_idx], mode="sqrt"))
            oof_p[te_idx] = clf.predict_proba(X[te_idx])[:, 1]

        m = compute_binary_prob_metrics(
            y_all[eval_idx], oof_p[eval_idx], threshold=0.5, target_names=("True Rumour", "False (Misinformation)")
        )
        out[key] = {
            "macro_f1": round(m["macro_f1"], 4),
            "false_f1": round(m["class_metrics"]["False (Misinformation)"]["f1"], 4),
            "auroc": round(m["auroc"], 4) if m["auroc"] is not None else None,
            "auprc": round(m["auprc"], 4) if m["auprc"] is not None else None,
            "accuracy": round(m["accuracy"], 4),
        }
    return out


def compute_spread_dynamics_4class(
    v5_threads: List[Dict[str, Any]],
    nli_scores: Optional[Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """Thống kê Structural Virality (Wiener), NLI Debunking & Credibility-Weighted Contradiction trên 5,447 luồng."""
    idx_vir = SNA_WITH_NLI_NAMES.index("structural_virality")
    idx_con = SNA_WITH_NLI_NAMES.index("nli_mean_contradict")
    idx_cwc = SNA_WITH_NLI_NAMES.index("cred_weighted_contradict")
    idx_esc = SNA_WITH_NLI_NAMES.index("debunk_escalation")
    idx_fdb = SNA_WITH_NLI_NAMES.index("log_first_debunk_min")
    idx_fsc = SNA_WITH_NLI_NAMES.index("nli_frac_strong_contradict")

    groups = defaultdict(list)
    for th in v5_threads:
        cls_name = VERACITY_4CLASS_NAMES[extract_four_class_label(th)]
        vec = extract_misinfo_thread_features(th, nli_scores=nli_scores, include_nli=True)
        groups[cls_name].append(vec)

    summary = {}
    for cls_name in VERACITY_4CLASS_NAMES:
        mat = np.stack(groups[cls_name], axis=0)
        first_debunk_mins = np.expm1(mat[:, idx_fdb])
        has_debunk = first_debunk_mins < 1439.0
        summary[cls_name] = {
            "count": int(len(mat)),
            "mean_structural_virality": round(float(np.mean(mat[:, idx_vir])), 3),
            "median_structural_virality": round(float(np.median(mat[:, idx_vir])), 3),
            "mean_nli_contradict": round(float(np.mean(mat[:, idx_con])), 4),
            "mean_cred_weighted_contradict": round(float(np.mean(mat[:, idx_cwc])), 4),
            "mean_frac_strong_contradict": round(float(np.mean(mat[:, idx_fsc])), 4),
            "mean_debunk_escalation": round(float(np.mean(mat[:, idx_esc])), 4),
            "pct_threads_with_strong_debunk": round(float(np.mean(has_debunk) * 100.0), 2),
            "median_first_debunk_min_when_present": round(float(np.median(first_debunk_mins[has_debunk])), 1) if np.any(has_debunk) else None,
        }
    return summary


def plot_early_misinfo_figure(time_results: Dict[str, Any], spread_stats: Dict[str, Any], out_fig: Path):
    labels = list(time_results.keys())
    x = np.arange(len(labels))
    auc_nli = [time_results[k]["sna_lgbm_nli"]["auroc"] for k in labels]
    auc_no = [time_results[k]["sna_lgbm_no_nli"]["auroc"] for k in labels]
    f1_nli = [time_results[k]["sna_lgbm_nli"]["macro_f1"] * 100 for k in labels]
    f1_no = [time_results[k]["sna_lgbm_no_nli"]["macro_f1"] * 100 for k in labels]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)

    # Panel A: Early Misinformation Detection AUROC across Time Horizons
    ax = axes[0]
    ax.plot(x, auc_nli, marker="o", lw=2.5, color="#2563eb", label="SNA-LightGBM (+ NLI Crowd-Debunking)")
    ax.plot(x, auc_no, marker="s", lw=2.0, ls="--", color="#64748b", label="SNA-LightGBM (User + Topology, w/o NLI)")
    for xi, yv in zip(x, auc_nli):
        ax.annotate(f"{yv:.3f}", (xi, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUROC (False vs True — 4-Event LOEO)")
    ax.set_xlabel("Ngưỡng thời gian quan sát sau bài đăng gốc")
    ax.set_title("A. Phát hiện sớm Misinformation theo thời gian thực")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_ylim(max(0.45, min(auc_no + auc_nli) - 0.05), min(0.95, max(auc_no + auc_nli) + 0.06))

    # Panel B: Credibility-Weighted Debunking & Structural Virality across 4 Veracity Classes
    ax2 = axes[1]
    cls_names = ["Non-rumour", "False (Misinformation)", "True", "Unverified"]
    short_lbls = ["Non-rumour", "False\n(Misinfo)", "True\nRumour", "Unverified"]
    cwc_vals = [spread_stats[c]["mean_cred_weighted_contradict"] * 100 for c in cls_names]
    vir_vals = [spread_stats[c]["mean_structural_virality"] for c in cls_names]
    colors = ["#10b981", "#ef4444", "#3b82f6", "#f59e0b"]

    bars = ax2.bar(np.arange(len(cls_names)), cwc_vals, color=colors, alpha=0.85, width=0.55)
    for b, val, vir in zip(bars, cwc_vals, vir_vals):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.4, f"{val:.1f}%\n(Vir={vir:.2f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(cls_names)))
    ax2.set_xticklabels(short_lbls)
    ax2.set_ylim(0, max(cwc_vals) * 1.22)
    ax2.set_ylabel("Credibility-Weighted Contradiction (%)")
    ax2.set_title("B. Tín hiệu Bác bỏ có Trọng số Uy tín & Structural Virality")
    ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    os.makedirs(out_fig.parent, exist_ok=True)
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Early Misinformation Detection & Spread Dynamics Evaluation")
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--nli_path", type=str, default=str(ROOT / "data/processed/nli_stance_scores.pt"))
    parser.add_argument("--output_dir", type=str, default=str(ROOT / "results/stage2_misinformation"))
    parser.add_argument("--figure_path", type=str, default=str(ROOT / "results/figures/early_misinfo_detection.png"))
    parser.add_argument("--v5_only_train", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(args.data_path, "rb") as f:
        all_threads = [th for th in pickle.load(f) if len(th.get("reactions", [])) >= 1]
    v5_threads = [th for th in all_threads if th["event"] in PHEME_5_EVENTS]
    resolved_threads = [th for th in all_threads if extract_veracity_label(th) in (0, 1)]

    nli_scores = load_nli_scores(args.nli_path) if os.path.exists(args.nli_path) else None
    using_real_nli = nli_scores is not None
    print(f"=== EARLY MISINFORMATION DETECTION & SPREAD DYNAMICS (Real NLI: {using_real_nli}) ===")

    time_horizons = [("15 phút", 15.0), ("30 phút", 30.0), ("60 phút", 60.0), ("120 phút", 120.0), ("Toàn luồng", None)]
    time_results = {}
    print("\n[1/3] Đánh giá theo mốc thời gian (False vs True — 4-Event LOEO):")
    for label, mins in time_horizons:
        r = evaluate_horizon(
            resolved_threads, nli_scores, include_extra=not args.v5_only_train,
            cutoff_minutes=mins, seed=args.seed,
        )
        time_results[label] = r
        print(
            f"  {label:<12s} | w/o NLI: F1={r['sna_lgbm_no_nli']['macro_f1']*100:5.2f}%, AUC={r['sna_lgbm_no_nli']['auroc']:.4f} "
            f"| + NLI: F1={r['sna_lgbm_nli']['macro_f1']*100:5.2f}%, AUC={r['sna_lgbm_nli']['auroc']:.4f}"
        )

    reac_horizons = [("5 phản hồi", 5), ("10 phản hồi", 10), ("20 phản hồi", 20), ("Toàn luồng", None)]
    reac_results = {}
    print("\n[2/3] Đánh giá theo số lượng phản hồi đầu tiên:")
    for label, k in reac_horizons:
        r = evaluate_horizon(
            resolved_threads, nli_scores, include_extra=not args.v5_only_train,
            cutoff_reactions=k, seed=args.seed,
        )
        reac_results[label] = r
        print(
            f"  {label:<12s} | w/o NLI: F1={r['sna_lgbm_no_nli']['macro_f1']*100:5.2f}%, AUC={r['sna_lgbm_no_nli']['auroc']:.4f} "
            f"| + NLI: F1={r['sna_lgbm_nli']['macro_f1']*100:5.2f}%, AUC={r['sna_lgbm_nli']['auroc']:.4f}"
        )

    print("\n[3/3] Phân tích Cấu trúc Lan truyền (Structural Virality & Debunking) trên 5,447 luồng PHEME v5:")
    spread_stats = compute_spread_dynamics_4class(v5_threads, nli_scores)
    for cls_name, st in spread_stats.items():
        print(
            f"  {cls_name:<24s} | N={st['count']:>4d} | Virality={st['mean_structural_virality']:.3f} | "
            f"CW-Contra={st['mean_cred_weighted_contradict']*100:5.2f}% | HasDebunk={st['pct_threads_with_strong_debunk']:5.1f}% | "
            f"Med1stDebunk={st['median_first_debunk_min_when_present']}m"
        )

    payload = {
        "using_real_nli": using_real_nli,
        "time_horizons": time_results,
        "reaction_horizons": reac_results,
        "spread_dynamics_4class": spread_stats,
    }
    out_json = out_dir / "early_misinfo_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    plot_early_misinfo_figure(time_results, spread_stats, Path(args.figure_path))
    print(f"\n[OK] Lưu JSON -> {out_json}")
    print(f"[OK] Lưu biểu đồ -> {args.figure_path}")


if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    main()
