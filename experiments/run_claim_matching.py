"""Đánh giá Tầng 2 "kiểm chứng một lần, truy vết cả đợt lan truyền" trên PHEME 5 sự kiện.

Giao thức:
  - Kho đã kiểm chứng = bài đầu tiên của mỗi câu chuyện có kết luận False/True.
  - Kết luận chỉ dùng được sau `delay` giờ kể từ khi câu chuyện xuất hiện (0, 1, 6).
  - Một bài bị nghi ngờ khi tin giống nó nhất trong kho là tin False; điểm = độ giống.
  - Chấm trên mọi bài trừ chính các bài nằm trong kho. Dương tính = luồng thuộc tin False.
  - Ngưỡng gắn cờ và bộ ghép NLI được chọn/huấn luyện trên 4 sự kiện, chấm trên sự kiện còn lại.
  - Đối chứng: dự đoán LOEO đã lưu của CF-Twitter-RoBERTa (không được dùng kho kiểm chứng).

Đầu ra: results/claim_matching/{metrics.json, predictions.csv, error_analysis.xlsx}

Chạy: python experiments/run_claim_matching.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.claim_matcher import (  # noqa: E402
    EVENTS_5, FALSE, TRUE, ClaimSimilarity, MiniLMEncoder, NLIScorer,
    fact_checked_claims, load_posts, nearest_claim,
)

HOUR = 3600.0
TOP_K = (50, 100, 200, 400)
VERDICT_NAMES = {0: "Tin sai", 1: "Tin đúng", 2: "Chưa rõ", -100: "Không phải tin đồn"}


def precision_recall(flag: np.ndarray, y: np.ndarray) -> dict:
    tp = int((flag & y).sum())
    precision = tp / max(int(flag.sum()), 1)
    recall = tp / max(int(y.sum()), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"flagged": int(flag.sum()), "precision": precision, "recall": recall, "f1": f1}


def best_threshold(score: np.ndarray, y: np.ndarray) -> float:
    positive = score[score > 0]
    if positive.size == 0:
        return 1.0
    grid = np.unique(np.quantile(positive, np.linspace(0, 0.999, 300)))
    return float(max(grid, key=lambda t: precision_recall(score >= t, y)["f1"]))


def top_k_metrics(score: np.ndarray, y: np.ndarray) -> dict:
    order = np.argsort(-score, kind="stable")
    return {
        str(k): {"precision": float(y[order[:k]].mean()), "recall": float(y[order[:k]].sum() / y.sum())}
        for k in TOP_K
    }


def evaluate(score: np.ndarray, y: np.ndarray, events: np.ndarray) -> dict:
    flag = np.zeros(len(y), bool)
    per_event, thresholds = {}, {}
    for event in EVENTS_5:
        train, test = events != event, events == event
        thresholds[event] = best_threshold(score[train], y[train])
        flag[test] = (score[test] >= thresholds[event]) & (score[test] > 0)
        per_event[event] = precision_recall(flag[test], y[test])
        per_event[event]["false_posts"] = int(y[test].sum())
        per_event[event]["ap"] = float(average_precision_score(y[test], score[test])) if y[test].any() else None
    return {
        "ap": float(average_precision_score(y, score)),
        "top_k": top_k_metrics(score, y),
        "at_threshold": precision_recall(flag, y),
        "mean_threshold": float(np.mean(list(thresholds.values()))),
        "thresholds": thresholds,
        "per_event": per_event,
    }


def stacked_score(features: np.ndarray, candidates: np.ndarray, y: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Hồi quy logistic ghép các tín hiệu, huấn luyện leave-one-event-out trên các bài ứng viên."""
    score = np.zeros(len(y))
    for event in EVENTS_5:
        train = candidates[events[candidates] != event]
        test = candidates[events[candidates] == event]
        if len(test) == 0:
            continue
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=0.5, max_iter=4000).fit(scaler.transform(features[train]), y[train])
        score[test] = model.predict_proba(scaler.transform(features[test]))[:, 1]
    return score


def bootstrap(scores: dict, y: np.ndarray, clusters: np.ndarray, events: np.ndarray,
              n_boot: int, seed: int = 42) -> dict:
    """Khoảng tin cậy 95% của AP, lấy mẫu lại theo câu chuyện (bài không thuộc tin đồn tính riêng lẻ)."""
    rng = np.random.default_rng(seed)
    groups = {e: [] for e in EVENTS_5}
    for cluster, index in pd.Series(np.arange(len(y))).groupby(clusters, sort=True):
        groups[events[index.iloc[0]]].append(index.to_numpy())
    samples = {name: [] for name in scores}
    for _ in range(n_boot):
        index = np.concatenate([
            groups[e][j] for e in EVENTS_5 for j in rng.integers(0, len(groups[e]), len(groups[e]))
        ])
        for name, score in scores.items():
            samples[name].append(average_precision_score(y[index], score[index]))

    def interval(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    main, nli, cf = (np.array(samples[k]) for k in ("combined", "combined_nli", "cf_model"))
    return {
        "n_boot": n_boot,
        "ap_ci95": {name: interval(values) for name, values in samples.items()},
        "diff_combined_minus_cf_ci95": interval(main - cf),
        "diff_nli_minus_combined_ci95": interval(nli - main),
    }


def spread_analysis(posts, claim_ids) -> dict:
    """Tốc độ lan truyền theo câu chuyện và phần phản hồi còn cảnh báo kịp sau khi kiểm chứng."""
    story_start = {}
    for p in posts:
        if p.story is not None:
            story_start[p.story] = min(story_start.get(p.story, p.time), p.time)

    out = {"hours": [], "replies_posted_by_hour": {}, "still_to_come_after_check": {}}
    hours = [0, 0.25, 0.5, 1, 2, 3, 4, 6, 9, 12, 18, 24]
    out["hours"] = hours
    for name, verdict in (("False", FALSE), ("True", TRUE)):
        offsets = np.concatenate([
            (p.reply_times - story_start[p.story]) / HOUR for p in posts if p.veracity == verdict
        ])
        out["replies_posted_by_hour"][name] = [float(np.mean(offsets <= h)) for h in hours]
        if verdict == FALSE:
            out["false_replies_total"] = int(offsets.size)
            for h in (0.5, 1, 3, 6, 24):
                out["still_to_come_after_check"][str(h)] = float(np.mean(offsets > h))

    false_posts = [p for p in posts if p.veracity == FALSE]
    sizes = pd.Series([p.story for p in false_posts]).value_counts()
    accounts = pd.Series([p.screen_name for p in false_posts]).value_counts()
    out["false_posts"] = len(false_posts)
    out["false_stories"] = int(sizes.size)
    out["median_posts_per_false_story"] = float(sizes.median())
    out["max_posts_per_false_story"] = int(sizes.max())
    out["false_source_accounts"] = int(accounts.size)
    out["top10_accounts_share"] = float(accounts.head(10).sum() / len(false_posts))
    out["false_posts_from_verified_share"] = float(np.mean([p.verified for p in false_posts]))
    return out


def export_error_analysis(path: Path, posts, predictions: pd.DataFrame, n_top: int = 50, n_missed: int = 25):
    by_id = {p.thread_id: p for p in posts}

    def rows(frame):
        out = []
        for rank, r in enumerate(frame.itertuples(), start=1):
            claim = by_id.get(r.claim_thread_id)
            out.append({
                "STT": rank,
                "Sự kiện": r.event,
                "Tin đã kiểm chứng (False)": claim.text if claim else "",
                "Bài đăng được xét": by_id[r.thread_id].text,
                "Điểm giống": round(float(r.score_combined), 3),
                "NLI ủng hộ": None if pd.isna(r.p_entail) else round(float(r.p_entail), 2),
                "NLI mâu thuẫn": None if pd.isna(r.p_contradict) else round(float(r.p_contradict), 2),
                "Nhãn PHEME của bài": VERDICT_NAMES[r.veracity],
                "Cùng câu chuyện?": "Có" if r.same_story else "Không",
                "Vì sao đúng / nhầm (bạn điền)": "",
            })
        return pd.DataFrame(out)

    scored = predictions[~predictions.is_claim]
    top = scored.sort_values("score_combined", ascending=False, kind="stable").head(n_top)
    missed_pool = scored[(scored.veracity == FALSE) & (scored.flagged == 0)]
    missed = missed_pool.sample(min(n_missed, len(missed_pool)), random_state=42)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet, frame in ((f"Top {n_top} nghi ngờ", rows(top)), ("Tin sai bị bỏ sót", rows(missed))):
            frame.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            for column, width in zip("ABCDEFGHIJ", (5, 18, 55, 55, 10, 10, 13, 16, 14, 40)):
                ws.column_dimensions[column].width = width
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "A2"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data_path", default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--cf_predictions", default=str(
        ROOT / "results/cf_evidence_outputs/cf_twroberta_sna_nli_loeo_e5_predictions.json"))
    parser.add_argument("--output_dir", default=str(ROOT / "results/claim_matching"))
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    posts = load_posts(args.data_path)
    claim_ids = fact_checked_claims(posts)
    texts = [p.clean for p in posts]
    times = np.array([p.time for p in posts])
    events_all = np.array([p.event for p in posts])
    print(f"Bài đăng: {len(posts)} | kho đã kiểm chứng: {len(claim_ids)} tin "
          f"({sum(posts[i].veracity == FALSE for i in claim_ids)} False)")

    embeddings = MiniLMEncoder().encode(texts)
    similarity = ClaimSimilarity(texts, embeddings).against(
        [texts[i] for i in claim_ids], embeddings[claim_ids])
    claim_times = times[claim_ids]
    claim_false = np.array([posts[i].veracity == FALSE for i in claim_ids])

    scored = np.ones(len(posts), bool)
    scored[claim_ids] = False
    index = np.flatnonzero(scored)
    y_all = np.array([p.veracity == FALSE for p in posts])
    y, events = y_all[index], events_all[index]
    clusters = np.array([posts[i].story or f"zz|{posts[i].thread_id}" for i in index])

    with open(args.cf_predictions, encoding="utf-8") as f:
        cf = {r["thread_id"]: r["p_misinfo_joint"] for r in json.load(f)}
    cf_score = np.array([cf[p.thread_id] for p in posts])

    nli = NLIScorer()
    nli_cache: dict[tuple[int, int], np.ndarray] = {}

    def nli_features(post_idx, claim_idx):
        need = [(i, c) for i, c in zip(post_idx, claim_idx) if (i, c) not in nli_cache]
        if need:
            claims = [texts[c] for _, c in need]
            bodies = [texts[i] for i, _ in need]
            both = np.hstack([nli.score(claims, bodies), nli.score(bodies, claims)])
            nli_cache.update(zip(need, both))
        return np.array([nli_cache[(i, c)] for i, c in zip(post_idx, claim_idx)])

    results = {
        "protocol": {
            "posts": len(posts), "claims_in_database": len(claim_ids),
            "false_claims": int(claim_false.sum()), "scored_posts": int(scored.sum()),
            "false_posts_scored": int(y.sum()), "base_rate": float(y.mean()),
        },
        "delays": {},
    }
    predictions = None

    for delay_hours in (0, 1, 6):
        delay = delay_hours * HOUR
        best = nearest_claim(similarity["combined"], claim_times, claim_ids, times, delay)
        block, scores = {}, {}

        for name in ("tfidf", "minilm", "combined"):
            b = nearest_claim(similarity[name], claim_times, claim_ids, times, delay)
            value = np.where((b >= 0) & claim_false[b], similarity[name][np.arange(len(posts)), b], 0.0)
            scores[name] = value[index]

        # Ghép thêm NLI: chỉ chạy NLI trên các bài có tin giống nhất là tin False.
        candidates_all = np.flatnonzero(scored & (best >= 0) & claim_false[best])
        claim_of = np.array(claim_ids)[best[candidates_all]]
        features = np.zeros((len(posts), 6))
        features[candidates_all, 0] = similarity["minilm"][candidates_all, best[candidates_all]]
        features[candidates_all, 1] = similarity["tfidf"][candidates_all, best[candidates_all]]
        features[candidates_all, 2:] = nli_features(candidates_all.tolist(), claim_of.tolist())
        position = {p: k for k, p in enumerate(index)}
        candidates = np.array([position[i] for i in candidates_all])
        scores["combined_nli"] = stacked_score(features[index], candidates, y, events)
        scores["cf_model"] = cf_score[index]

        for name, score in scores.items():
            block[name] = evaluate(score, y, events)
        block["bootstrap"] = bootstrap(scores, y, clusters, events, args.n_boot)

        hits = np.argsort(-scores["combined"], kind="stable")[:100]
        hits = hits[y[hits]]
        rows = index[hits]
        block["top100_hits"] = {
            "count": int(hits.size),
            "distinct_stories": len({posts[i].story for i in rows}),
            "same_story_as_matched_claim": float(np.mean(
                [posts[i].story == posts[claim_ids[best[i]]].story for i in rows])),
            "near_copy_share": float(np.mean(similarity["tfidf"][rows, best[rows]] > 0.8)),
        }
        results["delays"][str(delay_hours)] = block

        print(f"\n=== Kết luận kiểm chứng có sau {delay_hours} giờ")
        for name in ("tfidf", "minilm", "combined", "combined_nli", "cf_model"):
            m = block[name]
            print(f"  {name:13s} AP={m['ap']:.3f} P@100={m['top_k']['100']['precision']*100:5.1f}% "
                  f"| ở ngưỡng: P={m['at_threshold']['precision']*100:.1f}% R={m['at_threshold']['recall']*100:.1f}% "
                  f"(cờ {m['at_threshold']['flagged']})")
        print(f"  CI95 chênh AP (combined - CF): {block['bootstrap']['diff_combined_minus_cf_ci95']}")

        if delay_hours == 0:
            thresholds = block["combined"]["thresholds"]
            every = {name: np.zeros(len(posts)) for name in ("combined_nli", "cf_model")}
            for name, values in every.items():
                values[index] = scores[name]
            claim_row = np.where(best >= 0, np.array(claim_ids)[best], -1)
            nli_now = np.full((len(posts), 2), np.nan)
            nli_now[candidates_all] = features[candidates_all, 2:4]
            frame = []
            for k, p in enumerate(posts):
                c = claim_row[k]
                is_false_match = bool(c >= 0 and posts[c].veracity == FALSE)
                value = float(similarity["combined"][k, best[k]]) if is_false_match else 0.0
                frame.append({
                    "thread_id": p.thread_id, "event": p.event, "veracity": p.veracity,
                    "is_claim": not scored[k],
                    "claim_thread_id": posts[c].thread_id if c >= 0 else "",
                    "score_combined": value, "p_entail": nli_now[k, 0], "p_contradict": nli_now[k, 1],
                    "score_combined_nli": float(every["combined_nli"][k]),
                    "score_cf_model": float(every["cf_model"][k]),
                    "flagged": int(scored[k] and value > 0 and value >= thresholds[p.event]),
                    "same_story": bool(c >= 0 and p.story is not None and p.story == posts[c].story),
                })
            predictions = pd.DataFrame(frame)

    results["spread"] = spread_analysis(posts, claim_ids)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    export_error_analysis(out_dir / "error_analysis.xlsx", posts, predictions)
    print(f"\nĐã lưu: {out_dir}")


if __name__ == "__main__":
    main()
