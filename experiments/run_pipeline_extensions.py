"""Các phép đo bổ sung cho Tầng 2: khớp đúng câu chuyện, cách so khớp khác, cảnh báo kịp, nối hai tầng.

Dùng lại đúng kho tin, cách chia và cách chọn ngưỡng của run_claim_matching.py; không huấn luyện gì.

  1. matching      : mỗi cách so khớp được chấm hai lần. "Bất kỳ" = bài bị gắn cờ thuộc một câu chuyện sai nào đó.
                     "Đúng câu chuyện" = thuộc chính câu chuyện của tin mà nó khớp (chặt hơn).
  2. warnable      : bao nhiêu phản hồi của tin sai chưa đăng khi có kết luận VÀ nằm dưới bài đã bị gắn cờ.
  3. two_stage     : người kiểm chứng chỉ xem x% số bài của mỗi sự kiện, phần còn lại do so khớp tìm.
                     Đây là phép đo một lần trên toàn bộ bài của sự kiện, không xét thứ tự thời gian.
  4. cf_seen_story : điểm "tin sai" của CF khi đã gặp và khi chưa gặp câu chuyện.

Đầu ra: results/claim_matching/extensions.json

Chạy: python experiments/run_pipeline_extensions.py      (khoảng 1 phút)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_claim_matching import HOUR, evaluate  # noqa: E402
from src.models.claim_matcher import (  # noqa: E402
    EVENTS_5, FALSE, ClaimSimilarity, MiniLMEncoder, clean_claim_text, fact_checked_claims,
    flag_from_checked, load_posts, nearest_claim, similarity_without_event_mean,
)

SHRINK = 20.0
CHECK_SHARES = (0.01, 0.02, 0.05, 0.10)
CHECK_DELAYS = (0, 0.5, 1, 3, 6, 24)
CF_FILES = {
    "seen_story": "results/cf_evidence_outputs/cf_twroberta_sna_nli_stratified_cv_e5_predictions.json",
    "new_event": "results/cf_evidence_outputs/cf_twroberta_sna_nli_loeo_e5_predictions.json",
}
EXAMPLE_THREAD = "544277852968210432"        # "...all airspace in the #Sydney city has been shut down", tin sai


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


class Setup:
    """Dữ liệu và các độ giống dùng chung cho mọi phép đo."""

    def __init__(self, data_path):
        self.posts = load_posts(data_path)
        self.claims = np.array(fact_checked_claims(self.posts))
        self.times = np.array([p.time for p in self.posts])
        self.events = np.array([p.event for p in self.posts])
        self.is_false = np.array([p.veracity == FALSE for p in self.posts])
        self.story = np.array([p.story or "" for p in self.posts])
        self.claim_false = self.is_false[self.claims]
        self.scored = np.ones(len(self.posts), bool)
        self.scored[self.claims] = False

        texts = [p.clean for p in self.posts]
        # Tên câu chuyện do người gán nhãn PHEME viết, đóng vai câu tóm tắt mà người kiểm chứng ghi kèm kết luận.
        summaries = [clean_claim_text(self.story[c].split("|", 1)[1]) for c in self.claims]
        encoder = MiniLMEncoder()
        emb = encoder.encode(texts)
        summary_emb = encoder.encode(summaries)
        matcher = ClaimSimilarity(texts, emb)
        first = matcher.against([texts[c] for c in self.claims], emb[self.claims])
        summary = matcher.against(summaries, summary_emb)
        self.emb, self.tfidf = emb, matcher.corpus_tfidf

        def centred(claim_emb, shrink=SHRINK):
            return similarity_without_event_mean(emb, claim_emb, self.events, self.times, shrink)

        tfidf_event = np.zeros_like(first["tfidf"])         # TF-IDF riêng từng sự kiện, tính trên cả sự kiện
        for event in EVENTS_5:
            rows = np.flatnonzero(self.events == event)
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            own = vectorizer.fit_transform([texts[i] for i in rows])
            tfidf_event[rows] = (own @ vectorizer.transform([texts[c] for c in self.claims]).T).toarray()

        first_c, summary_c = centred(emb[self.claims]), centred(summary_emb)
        self.variants = {
            "tfidf": first["tfidf"],
            "minilm": first["minilm"],
            "current": first["combined"],
            "event_mean_removed": (first["tfidf"] + first_c) / 2,
            "tfidf_per_event": (tfidf_event + first["minilm"]) / 2,
            "tfidf_per_event_and_mean_removed": (tfidf_event + first_c) / 2,
            "summary_only": summary["combined"],
            "with_summary": (first["combined"] + summary["combined"]) / 2,
            "improved": (first["tfidf"] + first_c + summary["tfidf"] + summary_c) / 4,
        }
        self.shrink_check = {
            str(k): (first["tfidf"] + centred(emb[self.claims], k) + summary["tfidf"] + centred(summary_emb, k)) / 4
            for k in (0, 5, 50, 200)
        }


def match(s: Setup, similarity, delay_hours=0.0, any_time=False):
    """Gắn cờ theo đúng giao thức RQ3. any_time=True: bài được so với cả tin có kết luận SAU khi nó đăng."""
    if any_time:
        masked = similarity.copy()
        masked[s.claims, np.arange(len(s.claims))] = -np.inf      # bài không tự khớp với chính nó
        best = masked.argmax(axis=1)
    else:
        best = nearest_claim(similarity, s.times[s.claims], s.claims, s.times, delay_hours * HOUR)
    usable = (best >= 0) & s.claim_false[best]
    score = np.where(usable, similarity[np.arange(len(best)), best], 0.0)
    result = evaluate(score[s.scored], s.is_false[s.scored], s.events[s.scored])
    threshold = np.array([result["thresholds"][e] for e in s.events])
    flag = s.scored & (score > 0) & (score >= threshold)
    right = s.is_false & usable & (s.story == s.story[s.claims[best]])
    return {"score": score, "flag": flag, "right": right, "best": best, "result": result}


def summarise(s: Setup, m):
    r, flag, right = m["result"], m["flag"], m["right"]
    order = np.flatnonzero(s.scored)[np.argsort(-m["score"][s.scored], kind="stable")[:100]]
    return {
        "ap": r["ap"], "p_at_50": r["top_k"]["50"]["precision"], "p_at_100": r["top_k"]["100"]["precision"],
        "flagged": int(flag.sum()),
        "any_story": {"precision": r["at_threshold"]["precision"], "recall": r["at_threshold"]["recall"]},
        "right_story": {
            "hits": int((flag & right).sum()),
            "precision": float((flag & right).sum() / max(flag.sum(), 1)),
            "recall": float((flag & right).sum() / (s.scored & s.is_false).sum()),
            "in_top_100": int(right[order].sum()),
        },
        "right_story_per_event": {
            e: {"precision": float((flag & right & (s.events == e)).sum() / max((flag & (s.events == e)).sum(), 1)),
                "recall": float((flag & right & (s.events == e)).sum() / max((s.scored & s.is_false & (s.events == e)).sum(), 1))}
            for e in EVENTS_5
        },
    }


def saved_nli_right_story(s: Setup, saved):
    """Bản thêm NLI: tính lại từ dự đoán đã lưu, không chạy lại NLI. Tin giống nhất của nó giống hệt bản đang dùng."""
    p = pd.read_csv(ROOT / "results/claim_matching/predictions.csv", dtype={"thread_id": str, "claim_thread_id": str})
    p = p[~p.is_claim.astype(bool)]
    flag = (p.score_combined_nli > 0) & (p.score_combined_nli >= p.event.map(saved["thresholds"]))
    right = flag & (p.veracity == FALSE) & p.same_story.astype(bool)
    assert int(flag.sum()) == saved["at_threshold"]["flagged"]
    return {"flagged": int(flag.sum()), "right_story": {
        "hits": int(right.sum()), "precision": float(right.sum() / flag.sum()), "recall": float(right.sum() / (p.veracity == FALSE).sum())}}


def bootstrap_against_current(s: Setup, current, others, n_boot, seed=42):
    """CI 95% của từng bản và của mức tăng so với bản đang dùng.

    Lấy mẫu lại theo câu chuyện trong từng sự kiện, cùng cách và cùng seed với run_claim_matching.py.
    """
    rng = np.random.default_rng(seed)
    index = np.flatnonzero(s.scored)
    clusters = np.array([s.story[i] or f"zz|{s.posts[i].thread_id}" for i in index])
    groups = {e: [] for e in EVENTS_5}
    for _, rows in pd.Series(index).groupby(clusters, sort=True):
        groups[s.events[rows.iloc[0]]].append(rows.to_numpy())

    def measure(m, rows):
        flag, right, y = m["flag"][rows], (m["flag"] & m["right"])[rows], s.is_false[rows]
        return np.array([average_precision_score(y, m["score"][rows]), right.sum() / max(flag.sum(), 1), right.sum() / y.sum()])

    base, samples = [], {name: [] for name in others}
    for _ in range(n_boot):
        rows = np.concatenate([groups[e][j] for e in EVENTS_5 for j in rng.integers(0, len(groups[e]), len(groups[e]))])
        base.append(measure(current, rows))
        for name, m in others.items():
            samples[name].append(measure(m, rows))
    base = np.array(base)

    def named(values):
        return {key: interval(values[:, k]) for k, key in enumerate(("ap", "right_story_precision", "right_story_recall"))}

    return {
        "current": {"value": named(base)},
        **{name: {"value": named(np.array(v)), "gain": named(np.array(v) - base)} for name, v in samples.items()},
    }


def warnable_replies(s: Setup, similarity):
    """Phần phản hồi của tin sai còn chưa đăng khi bài gốc bị gắn cờ.

    Khi có kết luận, hệ thống so lại cả những bài đã đăng trước đó (any_time=True).
    """
    m = match(s, similarity, any_time=True)
    false_posts = np.flatnonzero(s.is_false)
    total = sum(len(s.posts[i].reply_times) for i in false_posts)

    def share(flag_time):
        return float(sum((s.posts[i].reply_times > flag_time[i]).sum() for i in false_posts) / total)

    out = {"flagged": int(m["flag"].sum()), "false_replies": int(total), "by_delay_hours": {}}
    false_claims = s.claims[s.claim_false]
    for delay in CHECK_DELAYS:
        checked = np.full(len(s.posts), np.inf)
        checked[false_claims] = s.times[false_claims] + delay * HOUR
        system = checked.copy()
        f = m["flag"]
        system[f] = np.maximum(s.times[f], s.times[s.claims[m["best"][f]]] + delay * HOUR)
        verdict = {s.story[c]: s.times[c] + delay * HOUR for c in false_claims}
        ideal = np.full(len(s.posts), np.inf)
        for i in false_posts:
            ideal[i] = max(s.times[i], verdict[s.story[i]])
        out["by_delay_hours"][str(delay)] = {
            "checked_posts_only": share(checked), "system": share(system), "if_every_post_were_found": share(ideal)}
    return out


def two_stage(s: Setup, thresholds, n_random, n_boot, seed=42):
    """Chỉ kiểm chứng x% số bài mỗi sự kiện, chọn theo từng cách; Tầng 2 tìm nốt trong các bài còn lại."""
    rng = np.random.default_rng(seed)
    p_uc = load("results/stage2_misinformation/stage1_ucttt_oof.json")
    cf = {r["thread_id"]: r for r in load(CF_FILES["new_event"])}
    ids = [p.thread_id for p in s.posts]
    rankings = {
        "uc_ttt": np.array([float(p_uc[t]) for t in ids]),
        "cf_rumour": np.array([cf[t]["p_rumour"] for t in ids]),
        "cf_false": np.array([cf[t]["p_misinfo_joint"] for t in ids]),
    }
    blocks = {}
    for event in EVENTS_5:
        rows = np.flatnonzero(s.events == event)
        x, e = s.tfidf[rows], s.emb[rows]
        blocks[event] = (rows, (((x @ x.T).toarray() + np.clip(e @ e.T, 0, 1)) / 2).astype(np.float32))

    stories = sorted(set(s.story[s.is_false]))
    number = np.array([stories.index(t) if f else -1 for t, f in zip(s.story, s.is_false)])
    size = np.bincount(number[s.is_false], minlength=len(stories))
    total = int(size.sum())
    draws = [np.bincount(rng.integers(0, len(stories), len(stories)), minlength=len(stories)) for _ in range(n_boot)]

    def per_story(mask):
        return np.bincount(number[mask & s.is_false], minlength=len(stories))

    def ci(a, b):
        return interval([(w @ (a - b)) / (w @ size) for w in draws])

    def run(score, share, threshold):
        """Trả về mặt nạ: bài đã kiểm, bài bị gắn cờ, cờ khớp đúng câu chuyện."""
        checked, flagged, right = (np.zeros(len(s.posts), bool) for _ in range(3))
        for event, (rows, similarity) in blocks.items():
            count = max(1, round(share * len(rows)))
            top = np.argsort(-score[rows], kind="stable")[:count]
            flag, source = flag_from_checked(similarity, top, s.is_false[rows[top]], threshold[event])
            checked[rows[top]] = True
            flagged[rows[flag]] = True
            right[rows[flag]] = s.is_false[rows[flag]] & (s.story[rows[flag]] == s.story[rows[source[flag]]])
        return checked, flagged, right

    def describe(checked, flagged, right):
        return {
            "posts_checked": int(checked.sum()), "posts_flagged": int(flagged.sum()),
            "posts_to_read": int(checked.sum() + flagged.sum()),
            "found_by_checking_only": float((checked & s.is_false).sum() / total),
            "found_with_matching": float(((checked | flagged) & s.is_false).sum() / total),
            "found_with_matching_right_story": float(((checked & s.is_false) | right).sum() / total),
            "false_stories_checked": len(set(s.story[checked & s.is_false])),
            # Tổng số bài thuộc những câu chuyện sai đã chạm tới: mức nhiều nhất Tầng 2 có thể lần ra.
            "posts_in_those_stories": int(size[np.unique(number[checked & s.is_false])].sum()),
        }

    def compare(share, threshold, repeats, with_ci=True):
        random_runs = [run(rng.random(len(s.posts)), share, threshold) for _ in range(repeats)]
        rows = [describe(*r) for r in random_runs]
        out = {"random": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}}
        out["random"]["found_with_matching_sd"] = float(np.std([r["found_with_matching"] for r in rows]))
        base = np.mean([per_story(c | f) for c, f, _ in random_runs], axis=0)
        base_right = np.mean([per_story(c | r) for c, _, r in random_runs], axis=0)
        found = {}
        for name, score in rankings.items():
            c, f, r = run(score, share, threshold)
            out[name] = describe(c, f, r)
            # Cùng số bài phải đọc nhưng không có Tầng 2: chỉ xem từng bài theo thứ hạng.
            only, _, _ = run(score, out[name]["posts_to_read"] / len(s.posts), threshold)
            out[name]["found_same_effort_without_matching"] = float((only & s.is_false).sum() / total)
            found[name] = (per_story(c | f), per_story(c | r))
            if with_ci:
                out[name]["minus_random_ci95"] = ci(found[name][0], base)
                out[name]["minus_random_right_story_ci95"] = ci(found[name][1], base_right)
        if with_ci:
            out["cf_rumour_minus_uc_ttt"] = {
                "found": float((found["cf_rumour"][0] - found["uc_ttt"][0]).sum() / total),
                "ci95": ci(found["cf_rumour"][0], found["uc_ttt"][0]),
                "right_story_ci95": ci(found["cf_rumour"][1], found["uc_ttt"][1]),
            }
        return out

    fixed = lambda value: {e: value for e in EVENTS_5}
    return {
        "false_posts": total, "random_repeats": n_random,
        "by_share": {str(x): compare(x, thresholds, n_random) for x in CHECK_SHARES},
        "other_thresholds_5pct": {str(t): compare(0.05, fixed(t), 40, with_ci=False) for t in (0.33, 0.42)},
    }


def cf_seen_story(s: Setup):
    out = {"example_thread": EXAMPLE_THREAD}
    ids = np.array([p.thread_id for p in s.posts])
    for name, path in CF_FILES.items():
        p = {r["thread_id"]: r["p_misinfo_joint"] for r in load(path)}
        score = np.array([p[t] for t in ids])
        out[name] = {
            "example": float(p[EXAMPLE_THREAD]),
            "false_posts_scored_above_half": float((score[s.is_false] > 0.5).mean()),
            "median_score_of_false_posts": float(np.median(score[s.is_false])),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data_path", default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--output", default=str(ROOT / "results/claim_matching/extensions.json"))
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--n_random", type=int, default=200)
    args = parser.parse_args()

    s = Setup(args.data_path)
    saved = load("results/claim_matching/metrics.json")["delays"]
    runs = {d: {name: match(s, sim, d) for name, sim in s.variants.items()} for d in (0, 1)}
    for d in runs:      # bản đang dùng phải ra đúng kết quả chính đã lưu
        assert abs(runs[d]["current"]["result"]["ap"] - saved[str(d)]["combined"]["ap"]) < 1e-6
        assert int(runs[d]["current"]["flag"].sum()) == saved[str(d)]["combined"]["at_threshold"]["flagged"]

    out = {
        "matching": {
            str(d): {name: summarise(s, m) for name, m in block.items()} for d, block in runs.items()},
        "matching_nli_delay_0": saved_nli_right_story(s, saved["0"]["combined_nli"]),
        "ci95": bootstrap_against_current(
            s, runs[0]["current"], {k: runs[0][k] for k in ("event_mean_removed", "with_summary", "improved")}, args.n_boot),
        "shrink_check": {k: summarise(s, match(s, sim)) for k, sim in s.shrink_check.items()},
        "warnable": {name: warnable_replies(s, s.variants[name]) for name in ("current", "improved")},
        "two_stage": two_stage(s, saved["0"]["combined"]["thresholds"], args.n_random, 2 * args.n_boot),
        "cf_seen_story": cf_seen_story(s),
    }
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for d, block in out["matching"].items():
        print(f"\n=== So khớp, kết luận có sau {d} giờ (bất kỳ câu chuyện sai | đúng câu chuyện)")
        for name, m in block.items():
            a, r = m["any_story"], m["right_story"]
            print(f"  {name:34s} AP={m['ap']:.3f} P@100={m['p_at_100']:.0%} cờ {m['flagged']:4d} | P={a['precision']:.1%} R={a['recall']:.1%}"
                  f" | P={r['precision']:.1%} R={r['recall']:.1%} top100={r['in_top_100']}")
    print("\nCI 95%:", json.dumps(out["ci95"]))
    print("Bản thêm NLI:", out["matching_nli_delay_0"])
    gap = np.abs(np.array(out["ci95"]["current"]["value"]["ap"]) - saved["0"]["bootstrap"]["ap_ci95"]["combined"]).max()
    print(f"Lệch với CI đã lưu của kết quả chính: {gap:.6f}")
    print("Đổi shrink của bản cải tiến:", {k: (round(v["ap"], 3), round(v["right_story"]["precision"], 3)) for k, v in out["shrink_check"].items()})
    print("\n=== Phản hồi của tin sai còn cảnh báo kịp (chỉ bài đã kiểm | hệ thống | nếu tìm ra mọi bài)")
    for delay, w in out["warnable"]["current"]["by_delay_hours"].items():
        print(f"  sau {delay:>3} giờ: {w['checked_posts_only']:.1%} | {w['system']:.1%} | {w['if_every_post_were_found']:.1%}")
    print("\n=== Nối hai tầng: tỷ lệ bài thuộc tin sai tìm được (chỉ kiểm -> thêm so khớp, đúng câu chuyện), số bài phải đọc")
    for share, block in out["two_stage"]["by_share"].items():
        for name in ("random", "uc_ttt", "cf_rumour", "cf_false"):
            b = block[name]
            print(f"  {float(share):4.0%} {name:10s} {b['found_by_checking_only']:.1%} -> {b['found_with_matching']:.1%} "
                  f"({b['found_with_matching_right_story']:.1%}) | đọc {b['posts_to_read']:.0f}"
                  + (f" | hơn ngẫu nhiên CI {[round(v, 2) for v in b['minus_random_ci95']]}" if "minus_random_ci95" in b else ""))
    print("\nCF:", json.dumps(out["cf_seen_story"]))
    print(f"\nĐã lưu: {args.output}")


if __name__ == "__main__":
    main()
