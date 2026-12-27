import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.run_claim_matching import best_threshold, evaluate
from src.models.claim_matcher import (
    EVENTS_5,
    FALSE,
    TRUE,
    ClaimSimilarity,
    Post,
    clean_claim_text,
    fact_checked_claims,
    flag_from_checked,
    nearest_claim,
    similarity_without_event_mean,
)


def make_post(thread_id, time, veracity, story):
    return Post(thread_id=thread_id, event="ferguson", text="", clean="", time=time, veracity=veracity,
                story=story, screen_name="", verified=False, followers=0)


def test_clean_claim_text_drops_links_and_mentions():
    assert clean_claim_text("@abc  Plane  crashed http://t.co/x1") == "Plane crashed"


def test_claim_database_takes_earliest_post_of_resolved_stories():
    posts = [
        make_post("late", 20, FALSE, "e|a"),
        make_post("early", 10, FALSE, "e|a"),
        make_post("unverified", 5, 2, "e|b"),
        make_post("true", 7, TRUE, "e|c"),
        make_post("chatter", 1, -100, None),
    ]
    assert [posts[i].thread_id for i in fact_checked_claims(posts)] == ["early", "true"]


def test_nearest_claim_respects_time_delay_and_excludes_self():
    similarity = np.array([[1.0], [0.9], [0.8]])
    post_times = np.array([100.0, 50.0, 5000.0])
    claim_times, claim_ids = np.array([100.0]), [0]

    # bài 0 là chính tin đó, bài 1 đăng trước khi có tin, bài 2 đăng sau
    assert nearest_claim(similarity, claim_times, claim_ids, post_times).tolist() == [-1, -1, 0]
    assert nearest_claim(similarity, claim_times, claim_ids, post_times, delay=10000).tolist() == [-1, -1, -1]


def test_combined_similarity_is_the_mean_of_both_parts():
    corpus = ["plane crashed in the alps", "hostages inside the cafe"]
    embeddings = np.eye(2)
    out = ClaimSimilarity(corpus, embeddings).against(corpus[:1], embeddings[:1])
    np.testing.assert_allclose(out["combined"], (out["tfidf"] + out["minilm"]) / 2)
    assert out["combined"][0, 0] > out["combined"][1, 0]


def test_threshold_is_learned_from_other_events_only():
    events = np.repeat(np.array(EVENTS_5), 4)
    y = np.tile(np.array([True, True, False, False]), len(EVENTS_5))
    score = np.tile(np.array([0.9, 0.8, 0.2, 0.0]), len(EVENTS_5))

    assert 0.2 < best_threshold(score, y) <= 0.8
    result = evaluate(score, y, events)
    assert result["at_threshold"]["precision"] == 1.0
    assert result["at_threshold"]["recall"] == 1.0
    assert set(result["thresholds"]) == set(EVENTS_5)


def test_event_mean_uses_only_earlier_posts_of_the_same_event():
    rng = np.random.default_rng(0)
    posts, claims = rng.normal(size=(6, 8)), rng.normal(size=(2, 8))
    events = np.array(["a", "a", "a", "a", "b", "b"])
    times = np.array([30.0, 10.0, 40.0, 20.0, 5.0, 50.0])
    before = similarity_without_event_mean(posts, claims, events, times)

    changed = posts.copy()
    changed[2] += 5.0          # bài muộn nhất của sự kiện a
    changed[5] -= 5.0          # bài của sự kiện b
    after = similarity_without_event_mean(changed, claims, events, times)
    np.testing.assert_allclose(after[[0, 1, 3]], before[[0, 1, 3]])

    # tính tay cho bài thứ ba theo thời gian của sự kiện a (bài 0): trung bình của các bài 1, 3, 0 và shrink = 20
    mean = posts[[1, 3, 0]].sum(0) / (3 + 20)
    a, c = posts[0] - mean, claims[1] - mean
    expected = max(a @ c / np.linalg.norm(a) / np.linalg.norm(c), 0.0)
    np.testing.assert_allclose(before[0, 1], expected)


def test_only_unchecked_posts_nearest_to_a_checked_false_post_are_flagged():
    similarity = np.array([
        [0.0, 0.2, 0.9, 0.1, 0.3],
        [0.2, 0.0, 0.5, 0.8, 0.2],
        [0.9, 0.5, 0.0, 0.1, 0.1],
        [0.1, 0.8, 0.1, 0.0, 0.1],
        [0.3, 0.2, 0.1, 0.1, 0.0],
    ])
    checked = np.array([0, 1])                      # bài 0 là tin sai, bài 1 không
    flag, nearest = flag_from_checked(similarity, checked, np.array([True, False]), threshold=0.4)
    # bài 2 gần bài 0 nhất; bài 3 gần bài 1; bài 4 gần bài 0 nhưng dưới ngưỡng; bài đã xem không bị gắn cờ
    assert flag.tolist() == [False, False, True, False, False]
    assert nearest[2:].tolist() == [0, 1, 0]
