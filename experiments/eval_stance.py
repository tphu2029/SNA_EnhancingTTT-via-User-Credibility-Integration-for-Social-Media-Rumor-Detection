"""
Trong các bài bị gắn cờ: bao nhiêu bài lan tin, bao nhiêu đính chính, và máy tách được đến đâu.

    python experiments/eval_stance.py

Hai bộ nhãn, đều do trợ lý AI gán, chưa có người kiểm:
  stance_labels.csv        – Claude (bộ chính, dùng để chấm quy tắc nhận ra bài đính chính)
  gan_nhan_424_done.xlsx   – Gemini, gán trên file gan_nhan_424.xlsx (không kèm nhãn của Claude)
Nếu có người gán nhãn, điền vào gan_nhan_424.xlsx rồi chạy lại, kết quả nằm ở mục human_check.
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


def human_check(labels: pd.DataFrame, path: Path = RESULTS / "gan_nhan_424.xlsx") -> dict | None:
    """
    So nhãn NGƯỜI (gan_nhan_424.xlsx) với nhãn của Claude; None khi chưa ai điền.
    File được xáo ngẫu nhiên nên làm dở từ trên xuống vẫn là một mẫu ngẫu nhiên.
    """
    sheet = read_sheet(path) if path.exists() else pd.Series(dtype=str)
    if sheet.empty:
        return None
    return agreement(sheet.to_numpy(), labels.set_index("thread_id").label.loc[sheet.index].to_numpy())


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
    out["human_check"] = human_check(labels)
    (RESULTS / "stance_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
