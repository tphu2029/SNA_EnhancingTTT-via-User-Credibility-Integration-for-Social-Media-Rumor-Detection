"""
Trong các bài bị gắn cờ: bao nhiêu bài lan tin, bao nhiêu đính chính, và máy tách được đến đâu.

    python experiments/eval_stance.py

Ba bộ nhãn, theo cùng một hướng dẫn:
  stance_labels_group.csv  – năm thành viên nhóm, mỗi bài một người, đọc qua bản dịch máy (bộ chính trong báo cáo)
  stance_labels.csv        – Claude
  gan_nhan_424_done.xlsx   – Gemini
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
KINDS = ("lan", "dinh_chinh", "khac")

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


def read_sheet(path: Path) -> pd.Series:
    """Nhãn đã chọn trong một file gán nhãn: {mã bài: lan | dinh_chinh | khac}; bỏ các ô còn trống."""
    sheet = pd.read_excel(path, sheet_name="Gán nhãn", dtype={"Mã bài": str}).dropna(subset=["Nhãn của bạn"])
    return sheet.set_index("Mã bài")["Nhãn của bạn"].map({"Lan tin": "lan", "Đính chính": "dinh_chinh", "Khác": "khac"})


def agreement(first: np.ndarray, second: np.ndarray) -> dict:
    """Tỷ lệ khớp và Cohen's kappa giữa hai bộ nhãn trên cùng các bài, kèm số bài hai bên cùng chọn mỗi loại."""
    same = first == second
    observed = float(same.mean())
    chance = float(sum((first == name).mean() * (second == name).mean() for name in KINDS))
    return {"posts": len(first), "agreement": observed,
            "cohen_kappa": (observed - chance) / (1 - chance) if chance < 1 else 1.0,
            "both_chose": {name: int((same & (first == name)).sum()) for name in KINDS}}


# 15 bài đầu là phần làm quen: một thành viên đã được gợi ý đáp án ở đó, nên không tính vào mức khớp.
PRACTICE = 15


def group_labels(claude: pd.Series, gemini: pd.Series, false_story: np.ndarray, top: pd.Series, methods: dict) -> dict:
    """Nhãn của nhóm và mức khớp với hai AI. Mọi Series đều có chỉ số là mã bài, theo thứ tự của stance_labels.csv."""
    table = pd.read_csv(RESULTS / "stance_labels_group.csv", dtype={"thread_id": str}).set_index("thread_id").loc[claude.index]
    group, scored = table.label.to_numpy(), (table.n > PRACTICE).to_numpy()
    a, b = claude.to_numpy(), gemini.loc[claude.index].to_numpy()
    against = scored & (a == b) & (group != a)

    def count(values):
        return {name: int((values == name).sum()) for name in KINDS}

    return {
        "annotators": int(table.annotator.nunique()),
        "labels_all": count(group),
        "labels_in_false_story": count(group[false_story]),
        "labels_outside_false_story": count(group[~false_story]),
        "labels_top100": count(top.map(table.label).to_numpy()),
        "vs_claude": agreement(group[scored], a[scored]),
        "vs_gemini": agreement(group[scored], b[scored]),
        "by_annotator": {str(k): {"claude": agreement(group[m], a[m])["agreement"], "gemini": agreement(group[m], b[m])["agreement"]}
                         for k in sorted(table.annotator.unique()) for m in [scored & (table.annotator == k).to_numpy()]},
        "against_both_ai": {"posts": int(against.sum()), "group_lan_ai_khac": int((against & (group == "lan") & (a == "khac")).sum())},
        "detect_correction": {name: detection(pred, group == "dinh_chinh") for name, pred in methods.items()},
    }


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
        return {name: int((label[mask] == name).sum()) for name in KINDS}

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
    out["labels_top100"] = {name: int((top_labels == name).sum()) for name in KINDS}

    gemini = read_sheet(RESULTS / "gan_nhan_424_done.xlsx")
    other = gemini.loc[labels.thread_id].to_numpy()
    top_other = top.thread_id.map(gemini)
    out["second_ai"] = {
        "annotator": "Gemini",
        **agreement(label, other),
        "labels_all": {name: int((other == name).sum()) for name in KINDS},
        "labels_in_false_story": {name: int((other[false_story] == name).sum()) for name in KINDS},
        "labels_outside_false_story": {name: int((other[~false_story] == name).sum()) for name in KINDS},
        "labels_top100": {name: int((top_other == name).sum()) for name in KINDS},
        "detect_correction": {name: detection(pred, other == "dinh_chinh") for name, pred in methods.items()},
    }
    out["group"] = group_labels(labels.set_index("thread_id").label, gemini, false_story, top.thread_id, methods)
    (RESULTS / "stance_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
