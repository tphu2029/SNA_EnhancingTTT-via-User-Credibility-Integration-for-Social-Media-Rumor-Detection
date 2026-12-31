"""Dòng CF của Bảng 6: AUROC, AP, CI 95% và chênh lệch với TF-IDF (bootstrap theo câu chuyện).

Chạy từ thư mục gốc repo, sau experiments/signal_analysis.py:
    python experiments/signal_cf_ci.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from signal_analysis import EVENTS, cluster_bootstrap  # noqa: E402

OUT = ROOT / "results" / "signal_analysis"
CF = ROOT / "results" / "cf_evidence_outputs" / "cf_twroberta_sna_nli_loeo_e5_predictions.json"

pred = pd.read_csv(OUT / "predictions.csv", encoding="utf-8-sig", dtype={"thread_id": str})
cf = {str(r["thread_id"]): r["p_misinfo_joint"] for r in json.loads(CF.read_text(encoding="utf-8"))}
pred["CF"] = pred.thread_id.map(cf)
assert pred.CF.notna().all(), "thiếu dự đoán CF cho một số luồng"

y, event, story = pred.y.values, pred.event.values, pred.story.values
draws = cluster_bootstrap({"tfidf": pred["Chữ: TF-IDF"].values, "cf": pred.CF.values}, y, event, story, 1000)


def mean_event(metric):
    return float(np.mean([metric(y[event == e], pred.CF.values[event == e]) for e in EVENTS]))


result = {
    "auroc": mean_event(roc_auc_score),
    "ap": mean_event(average_precision_score),
    "auroc_ci95": np.percentile(draws["cf"], [2.5, 97.5]).tolist(),
    "diff_vs_tfidf_ci95": np.percentile(draws["cf"] - draws["tfidf"], [2.5, 97.5]).tolist(),
}
(OUT / "cf_ci.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
