"""
Trong các bài bị gắn cờ: bao nhiêu bài lan tin, bao nhiêu đính chính, và máy tách được đến đâu.

    python experiments/eval_stance.py

Nhãn đọc từ results/claim_matching/stance_labels.csv (do trợ lý AI gán, cần người kiểm mẫu).
Ghi ra results/claim_matching/stance_eval.json.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.claim_matcher import FALSE, NLIScorer, load_posts

RESULTS = ROOT / "results" / "claim_matching"

# Danh sách từ phủ định, chốt trước khi gán nhãn.
DENIAL = re.compile(
    r"\b(not true|false|hoax|fake|debunk\w*|wasn.t|isn.t|denies|denied|deny|no truth|rumou?r|myth|incorrect|correction)\b",
    re.IGNORECASE)


def detection(predicted: np.ndarray, truth: np.ndarray) -> dict:
    hit = int((predicted & truth).sum())
    precision = hit / max(int(predicted.sum()), 1)
    recall = hit / max(int(truth.sum()), 1)
    return {"predicted": int(predicted.sum()), "correct": hit, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9)}


def human_check(labels: pd.DataFrame, path: Path = RESULTS / "gan_nhan_424.xlsx") -> dict | None:
    """
    So nhãn người (cột "Nhãn của bạn" trong gan_nhan_424.xlsx) với nhãn AI trên cùng các bài.
    File được xáo ngẫu nhiên nên làm dở từ trên xuống vẫn là một mẫu ngẫu nhiên.
    """
    if not path.exists():
        return None
    sheet = pd.read_excel(path, sheet_name="Gán nhãn", dtype={"Mã bài": str}).dropna(subset=["Nhãn của bạn"])
    if sheet.empty:
        return None
    codes = {"Lan tin": "lan", "Đính chính": "dinh_chinh", "Khác": "khac"}
    human = sheet["Nhãn của bạn"].map(codes).to_numpy()
    ai = labels.set_index("thread_id").label.loc[sheet["Mã bài"]].to_numpy()
    agreement = float((human == ai).mean())
    chance = float(sum((human == name).mean() * (ai == name).mean() for name in codes.values()))
    return {"checked": int(len(sheet)), "agreement": agreement,
            "cohen_kappa": (agreement - chance) / (1 - chance) if chance < 1 else 1.0,
            "human_labels": {name: int((human == name).sum()) for name in codes.values()},
            "ai_labels_same_posts": {name: int((ai == name).sum()) for name in codes.values()}}


def main():
    labels = pd.read_csv(RESULTS / "stance_labels.csv", dtype={"thread_id": str, "claim_thread_id": str})
    posts = {p.thread_id: p for p in load_posts(ROOT / "data/processed/pheme_processed.pkl")}
    texts = [posts[t].clean for t in labels.thread_id]
    claims = [posts[t].clean for t in labels.claim_thread_id]

    nli = NLIScorer()
    claim_to_post = nli.score(claims, texts)[:, 1] > 0.5
    post_to_claim = nli.score(texts, claims)[:, 1] > 0.5
    keyword = np.array([bool(DENIAL.search(posts[t].text)) for t in labels.thread_id])
    methods = {
        "nli_claim_to_post": claim_to_post,
        "nli_post_to_claim": post_to_claim,
        "nli_both_directions": claim_to_post & post_to_claim,
        "keyword": keyword,
        "keyword_or_nli_both": keyword | (claim_to_post & post_to_claim),
    }

    label = labels.label.to_numpy()
    correction, spread = label == "dinh_chinh", label == "lan"
    false_story = np.array([posts[t].veracity == FALSE for t in labels.thread_id])

    def breakdown(mask):
        return {name: int((label[mask] == name).sum()) for name in ("lan", "dinh_chinh", "khac")}

    out = {
        "flagged": len(labels),
        "labels_all": breakdown(np.ones(len(labels), bool)),
        "labels_in_false_story": breakdown(false_story),
        "labels_outside_false_story": breakdown(~false_story),
        "detect_correction": {name: detection(pred, correction) for name, pred in methods.items()},
        "after_removing_predicted_corrections": {
            name: {"kept": int((~pred).sum()), "share_spreading": float(spread[~pred].mean()),
                   "spreading_posts_lost": float((spread & pred).sum() / spread.sum())}
            for name, pred in methods.items()
        },
    }
    preds = pd.read_csv(RESULTS / "predictions.csv", dtype={"thread_id": str})
    top = preds[~preds.is_claim].sort_values("score_combined", ascending=False, kind="stable").head(100)
    top_labels = top.thread_id.map(labels.set_index("thread_id").label)
    out["labels_top100"] = {name: int((top_labels == name).sum()) for name in ("lan", "dinh_chinh", "khac")}
    out["human_check"] = human_check(labels)
    (RESULTS / "stance_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
