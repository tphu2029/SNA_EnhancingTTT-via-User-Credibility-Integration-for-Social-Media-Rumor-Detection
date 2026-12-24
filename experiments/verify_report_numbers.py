"""
Tính lại các số phụ được nêu trong báo cáo từ kết quả đã lưu (không huấn luyện gì).

    python experiments/verify_report_numbers.py

Ghi ra results/claim_matching/report_checks.json.
"""

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.train_misinformation import build_folds
from src.data.veracity_labels import extract_veracity_label
from src.models.claim_matcher import EVENTS_5, FALSE, load_posts

LOEO_RUNS = {
    "cf_no_dear": "results/cf_evidence_outputs/cf_twroberta_sna_nli_loeo_e5_predictions.json",
    "dear_lam015": "results/dear_loeo_outputs/cf_twroberta_sna_nli_dear_loeo_e5_lam015_predictions.json",
    "dear_lam030": "results/dear_loeo_outputs/cf_twroberta_sna_nli_dear_loeo_e5_lam030_predictions.json",
}


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def cv5_story_overlap(threads):
    """Bao nhiêu luồng tin đồn ở tập test CV5 đã có cùng câu chuyện trong tập train."""
    story = lambda t: (t["event"], (t.get("annotation") or {}).get("category"))
    total = seen = 0
    truth, lookup = [], []
    for fold in build_folds(threads, protocol="stratified_cv", val_ratio=0.2, seed=42):
        memory = defaultdict(Counter)
        for t in fold["train_threads"]:
            label = extract_veracity_label(t)
            if label >= 0:
                memory[story(t)][label] += 1
        for t in fold["test_threads"]:
            label = extract_veracity_label(t)
            if label < 0:
                continue
            total += 1
            known = story(t) in memory
            seen += known
            if label in (0, 1):
                guess = memory[story(t)].most_common(1)[0][0] if known else 1
                truth.append(label)
                lookup.append(guess if guess in (0, 1) else 1)
    return {
        "rumour_test_threads": total,
        "story_already_in_train": seen,
        "share": seen / total,
        "false_vs_true_accuracy_story_lookup_only": float(np.mean(np.array(truth) == np.array(lookup))),
        "false_vs_true_macro_f1_story_lookup_only": float(f1_score(truth, lookup, average="macro")),
    }


def stage1_tests():
    """t-test cặp trên macro-F1 của 5 sự kiện: UC-TTT so với từng baseline Tầng 1."""

    def per_fold(result):
        out = {}
        for fold in result.get("folds") or result.get("per_fold") or result.get("fold_results"):
            name = fold.get("test_event") or fold.get("fold_name") or fold.get("event")
            value = fold.get("test_macro_f1", fold.get("macro_f1"))
            if value is None:
                value = (fold.get("test_metrics") or fold.get("metrics") or {}).get("macro_f1")
            out[name] = value
        return out

    ours = per_fold(load("results/ucttt_results.json"))
    baselines = load("results/baseline_results.json")
    others = {
        "ttt": load("results/ttt_baseline_results.json"),
        "tfidf_source": baselines["baseline1_source_lr"],
        "propagation_rf": baselines["baseline2_prop_rf"],
        "xgboost": baselines["baseline2b_tabular_xgboost_5events"],
    }
    out = {}
    for name, result in others.items():
        theirs = per_fold(result)
        a = [ours[e] for e in ours]
        b = [theirs[e] for e in ours]
        out[name] = {
            "mean_f1_difference": float(np.mean(a) - np.mean(b)),
            "events_won": int(sum(x > y for x, y in zip(a, b))),
            "p_value": float(ttest_rel(a, b).pvalue),
        }
    return out


def loeo_ranking():
    """Xếp hạng tin sai trên sự kiện mới: điểm đầy đủ so với chỉ dùng P(tin đồn)."""
    out = {}
    for run, path in LOEO_RUNS.items():
        rows = load(path)
        event = np.array([r["event"] for r in rows])
        y = np.array([int(r["misinfo_true"]) for r in rows])
        entry = {}
        for key in ("p_misinfo_joint", "p_rumour"):
            score = np.array([r[key] for r in rows])
            per_event = {e: float(roc_auc_score(y[event == e], score[event == e])) for e in EVENTS_5}
            top = np.argsort(-score, kind="stable")[: int(np.ceil(0.10 * len(y)))]
            entry[key] = {
                "auroc_pooled": float(roc_auc_score(y, score)),
                "auroc_per_event": per_event,
                "auroc_event_mean": float(np.mean(list(per_event.values()))),
                "recall_top10pct": float(y[top].sum() / y.sum()),
            }
        out[run] = entry
    return out


def cf_false_vs_true():
    """Mô hình CF trên đúng phép đo của Bảng Task A (False vs True, 4 sự kiện, LOEO)."""
    rows = [r for r in load(LOEO_RUNS["cf_no_dear"]) if r["veracity_true"] in (0, 1) and r["event"] != "ferguson"]
    y = np.array([int(r["veracity_true"] == 0) for r in rows])
    score = np.array([r["p_false_given_rumour"] / (r["p_false_given_rumour"] + r["p_true_given_rumour"] + 1e-12) for r in rows])
    pred = (score >= 0.5).astype(int)
    event = np.array([r["event"] for r in rows])
    return {
        "threads": len(rows),
        "auroc": float(roc_auc_score(y, score)),
        "macro_f1_pooled": float(f1_score(y, pred, average="macro")),
        "macro_f1_event_mean": float(np.mean([f1_score(y[event == e], pred[event == e], average="macro") for e in sorted(set(event))])),
    }


def stage1_link():
    """Tầng 1 giúp gì cho Tầng 2: chọn bài cho người kiểm chứng, và thử nhân vào điểm so khớp."""
    posts = load_posts(str(ROOT / "data/processed/pheme_processed.pkl"))
    p_rumour = load("results/stage2_misinformation/stage1_ucttt_oof.json")
    score = np.array([float(p_rumour[p.thread_id]) for p in posts])
    order = np.argsort(-score, kind="stable")
    stories = {p.story for p in posts if p.veracity == FALSE}
    triage = {}
    for share in (0.05, 0.10, 0.20):
        top = order[: int(len(posts) * share)]
        triage[f"top_{int(share * 100)}pct"] = {
            "posts_checked": len(top),
            "false_stories_reached": len({posts[i].story for i in top if posts[i].veracity == FALSE}),
            "false_stories_total": len(stories),
        }

    pred = pd.read_csv(ROOT / "results/claim_matching/predictions.csv", dtype={"thread_id": str, "claim_thread_id": str})
    scored = pred[~pred["is_claim"].astype(bool)]
    false_ids = {p.thread_id for p in posts if p.veracity == FALSE}
    y = scored["thread_id"].isin(false_ids).astype(int)
    match = scored["score_combined"].fillna(0).clip(lower=0)
    gate = scored["thread_id"].map(lambda t: float(p_rumour[t]))
    hits = scored[(scored["flagged"] == 1) & scored["thread_id"].isin(false_ids)]
    return {
        "triage_by_p_rumour": triage,
        # Bài gắn cờ đúng nhưng NLI cho là mâu thuẫn với tin gốc: trong đó có các bài đính chính.
        "flagged_false_story_posts": len(hits),
        "flagged_false_story_posts_contradicting_claim": int((hits["p_contradict"] > 0.5).sum()),
        "ap_matching_only": float(average_precision_score(y, match)),
        "ap_matching_times_p_rumour": float(average_precision_score(y, match * gate)),
    }


def main():
    with open(ROOT / "data/processed/pheme_processed.pkl", "rb") as f:
        threads = [t for t in pickle.load(f) if t["event"] in EVENTS_5 and len(t.get("reactions", [])) >= 1]
    false_count = sum(extract_veracity_label(t) == 0 for t in threads)
    checks = {
        "always_not_false_accuracy": 1 - false_count / len(threads),
        "cv5_story_overlap": cv5_story_overlap(threads),
        "stage1_paired_tests": stage1_tests(),
        "loeo_ranking": loeo_ranking(),
        "cf_false_vs_true_4events": cf_false_vs_true(),
        "stage1_link": stage1_link(),
    }
    out = ROOT / "results/claim_matching/report_checks.json"
    out.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
