"""Từ nào đẩy mô hình TF-IDF (của signal_analysis.py) về phía "tin sai"?

Chạy từ thư mục gốc repo: python experiments/signal_words.py
Với mỗi sự kiện đem thử: học trên 4 sự kiện còn lại, rồi đo (a) các từ có trọng số dương lớn nhất,
(b) các từ đó có xuất hiện trong bài tin sai của sự kiện đem thử không.
"""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import sys
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.data.veracity_labels import extract_misinformation_binary_label  # noqa: E402

EVENTS = ["charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege"]
TOP = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/pheme_processed.pkl")
    ap.add_argument("--out", default="results/signal_analysis")
    args = ap.parse_args()
    with open(args.data, "rb") as f:
        threads = [t for t in pickle.load(f) if t["event"] in EVENTS and len(t.get("reactions", [])) >= 1]
    y = np.array([extract_misinformation_binary_label(t) for t in threads])
    event = np.array([t["event"] for t in threads])
    text = pd.Series([t["source_tweet"]["text"] for t in threads]).str.replace(r"https?://\S+|@\w+", " ", regex=True)
    assert (len(threads), int(y.sum())) == (5447, 360)

    rows = []
    for ev in EVENTS:
        te = event == ev
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(v.fit_transform(text[~te]), y[~te])
        words = v.get_feature_names_out()
        analyze = v.build_analyzer()
        false_te = [set(analyze(s)) for s in text[te & (y == 1)]]
        false_tr = [(set(analyze(s)), e) for s, e in zip(text[~te & (y == 1)], event[~te & (y == 1)])]
        for rank, i in enumerate(np.argsort(-model.coef_[0])[:TOP], 1):
            w = words[i]
            src = [e for s, e in false_tr if w in s]
            rows.append({"su_kien_thu": ev, "hang": rank, "tu": w, "trong_so": round(float(model.coef_[0][i]), 3),
                         "bai_sai_hoc": len(src),
                         "ty_le_tu_mot_su_kien": round(max(pd.Series(src).value_counts()) / len(src), 2) if src else 0,
                         "bai_sai_thu_co_tu": sum(w in s for s in false_te), "tong_bai_sai_thu": len(false_te)})
    r = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "top_words.csv", index=False, encoding="utf-8-sig")
    for ev in EVENTS:
        g = r[r.su_kien_thu == ev]
        print(f"\n== thử {ev}: " + ", ".join(g.tu))
    print(f"\nTrung vị tỷ lệ từ một sự kiện: {r.ty_le_tu_mot_su_kien.median():.2f}")
    print(f"Số từ gần như của riêng một sự kiện (>=0.9): {(r.ty_le_tu_mot_su_kien >= 0.9).sum()}/{len(r)}")
    print(f"Trung bình một từ xuất hiện ở {100 * (r.bai_sai_thu_co_tu / r.tong_bai_sai_thu).mean():.1f}% bài sai của sự kiện thử")


if __name__ == "__main__":
    main()
