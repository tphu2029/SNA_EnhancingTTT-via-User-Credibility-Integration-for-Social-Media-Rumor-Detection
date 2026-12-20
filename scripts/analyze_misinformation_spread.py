"""Phân tích định lượng cấu trúc lan truyền của Thông tin Sai lệch (Spread of Misinformation) trên PHEME v5.

So sánh trực tiếp 4 nhóm trên đúng 5,447 luồng chuẩn (min_reactions >= 1):
  - Non-rumour (3,584)
  - False / Misinformation (360)
  - True Rumour (963)
  - Unverified Rumour (540)
Theo 4 trục cốt lõi của môn Mạng Xã Hội (SNA):
  1. Quy mô & hình thái cây lan truyền (số phản hồi, độ sâu cực đại, hệ số phân nhánh)
  2. Tốc độ lan tỏa theo thời gian (thời gian phản hồi đầu tiên, trung vị Δt phút)
  3. Thái độ & cảm xúc cộng đồng (tỷ lệ phản biện Deny, chất vấn Query, ủng hộ Support, cảm xúc Emotion)
  4. Hồ sơ uy tín tác giả gốc & cộng đồng (tick xanh is_verified, trung vị followers, tỷ lệ tự phản hồi is_self_reply)
"""
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import _parse_time, build_tree
from src.data.interaction_features import _author_id
from src.data.stance_signals import stance_vector
from src.data.veracity_labels import (
    VERACITY_4CLASS_NAMES,
    extract_four_class_label,
    summarize_veracity_distribution,
)

PHEME_5_EVENTS = {"charliehebdo", "sydneysiege", "ferguson", "ottawashooting", "germanwings-crash"}


def main():
    data_path = ROOT / "data/processed/pheme_processed.pkl"
    out_path = ROOT / "results/misinformation_spread_analysis.json"
    os.makedirs(out_path.parent, exist_ok=True)

    with open(data_path, "rb") as f:
        threads = pickle.load(f)

    threads = [th for th in threads if th["event"] in PHEME_5_EVENTS and len(th.get("reactions", [])) >= 1]
    dist = summarize_veracity_distribution(threads)

    stats = defaultdict(lambda: defaultdict(list))

    for th in threads:
        cls_name = VERACITY_4CLASS_NAMES[extract_four_class_label(th)]
        src = th["source_tweet"]
        reacs = th["reactions"]
        nodes = [src] + list(reacs)

        _, depths, _ = build_tree(nodes, th["edges"])
        times = np.array([_parse_time(x.get("created_at")) for x in nodes], dtype=np.float64)
        root_t = times[0]
        dt_min = np.maximum((times[1:] - root_t) / 60.0, 0.0) if len(times) > 1 else np.array([0.0])

        src_feat = np.asarray(src["credibility_features"], dtype=np.float64)
        src_verified = float(src_feat[0] > 0.5)
        src_followers = float(np.expm1(src_feat[4]))

        src_uid = _author_id(src)
        self_replies = 0
        stance_counts = np.zeros(5, dtype=np.float64)
        for r in reacs:
            ruid = _author_id(r)
            if src_uid and ruid == src_uid:
                self_replies += 1
            stance_counts += stance_vector(r.get("text", ""), is_source=False)

        n_r = max(len(reacs), 1)
        g = stats[cls_name]
        g["num_reactions"].append(len(reacs))
        g["max_depth"].append(int(depths.max()))
        g["first_reply_min"].append(float(dt_min.min()))
        g["median_reply_min"].append(float(np.median(dt_min)))
        g["src_verified"].append(src_verified)
        g["src_followers"].append(src_followers)
        g["self_reply_rate"].append(self_replies / n_r)
        g["support_rate"].append(float(stance_counts[0] / n_r))
        g["deny_rate"].append(float(stance_counts[1] / n_r))
        g["query_rate"].append(float(stance_counts[2] / n_r))
        g["emotion_rate"].append(float(stance_counts[3] / n_r))

    summary = {"distribution": dist, "spread_metrics": {}}
    print("=" * 95)
    print(" PHÂN TÍCH CẤU TRÚC LAN TRUYỀN THÔNG TIN SAI LỆCH (SPREAD OF MISINFORMATION - PHEME v5)")
    print("=" * 95)
    header = f"{'Nhóm nhãn':<24} | {'N':>5} | {'MedReac':>7} | {'MaxDep':>6} | {'MedΔt(m)':>8} | {'Verif%':>6} | {'Deny%':>6} | {'Query%':>6} | {'Emot%':>6}"
    print(header)
    print("-" * 95)

    for cls_name in VERACITY_4CLASS_NAMES:
        g = stats[cls_name]
        m = {
            "count": len(g["num_reactions"]),
            "mean_reactions": round(float(np.mean(g["num_reactions"])), 2),
            "median_reactions": round(float(np.median(g["num_reactions"])), 2),
            "mean_max_depth": round(float(np.mean(g["max_depth"])), 2),
            "median_first_reply_min": round(float(np.median(g["first_reply_min"])), 2),
            "median_reply_min": round(float(np.median(g["median_reply_min"])), 2),
            "source_verified_pct": round(float(np.mean(g["src_verified"]) * 100), 2),
            "median_source_followers": round(float(np.median(g["src_followers"])), 1),
            "self_reply_pct": round(float(np.mean(g["self_reply_rate"]) * 100), 2),
            "reaction_support_pct": round(float(np.mean(g["support_rate"]) * 100), 2),
            "reaction_deny_pct": round(float(np.mean(g["deny_rate"]) * 100), 2),
            "reaction_query_pct": round(float(np.mean(g["query_rate"]) * 100), 2),
            "reaction_emotion_pct": round(float(np.mean(g["emotion_rate"]) * 100), 2),
        }
        summary["spread_metrics"][cls_name] = m
        print(
            f"{cls_name:<24} | {m['count']:>5} | {m['median_reactions']:>7.1f} | "
            f"{m['mean_max_depth']:>6.2f} | {m['median_reply_min']:>8.1f} | "
            f"{m['source_verified_pct']:>5.1f}% | {m['reaction_deny_pct']:>5.2f}% | "
            f"{m['reaction_query_pct']:>5.2f}% | {m['reaction_emotion_pct']:>5.2f}%"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Đã lưu kết quả phân tích lan truyền tại: {out_path}")


if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
