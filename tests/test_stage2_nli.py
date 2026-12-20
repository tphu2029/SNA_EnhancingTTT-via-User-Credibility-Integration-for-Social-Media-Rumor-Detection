"""Unit tests cho Pipeline Tầng 2 (NLI Crowd-Debunking, Structural Virality, SNA Features & Ranking)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from experiments.extract_nli_stance import (
    clean_tweet_for_nli,
    collect_reaction_pairs,
    resolve_nli_label_indices,
)
from experiments.train_stage2_misinfo import compute_topk_ranking_metrics
from src.data.dataset import PHEMETreeDataset, collate_tree_batch
from src.data.misinfo_features import (
    SNA_NO_NLI_NAMES,
    SNA_WITH_NLI_NAMES,
    build_node_nli_matrix,
    compute_structural_virality,
    extract_misinfo_thread_features,
    get_top_debunking_replies,
)


def _sample_thread():
    return {
        "thread_id": "t100",
        "event": "germanwings-crash",
        "label": 1,
        "annotation": {"is_rumour": "rumour", "misinformation": "1", "true": "0"},
        "source_tweet": {
            "id": "s0",
            "text": "Breaking: co-pilot converted to Islam http://t.co/xyz",
            "created_at": "Tue Mar 24 10:00:00 +0000 2015",
            "raw_user": {"id_str": "u0", "screen_name": "rumor_src", "verified": False, "followers_count": 200},
            "credibility_features": [0.0, 1.0, 0.0, 5.0, math.log1p(200), 4.0, 5.0, 3.0, 1.0, 0.5, 0.1, 0.1],
        },
        "reactions": [
            {
                "id": "r1",
                "text": "OMG is this true?",
                "created_at": "Tue Mar 24 10:05:00 +0000 2015",
                "raw_user": {"id_str": "u1", "screen_name": "anon_user", "verified": False, "followers_count": 50},
                "credibility_features": [0.0, 1.0, 0.0, 4.0, math.log1p(50), 3.0, 4.0, 2.0, 0.0, 0.2, 0.1, 0.1],
            },
            {
                "id": "r2",
                "text": "Completely false, prosecutor officially denied any religious link.",
                "created_at": "Tue Mar 24 10:25:00 +0000 2015",
                "raw_user": {"id_str": "u2", "screen_name": "verified_journo", "verified": True, "followers_count": 250000},
                "credibility_features": [1.0, 1.0, 0.0, 7.0, math.log1p(250000), 5.0, 8.0, 4.0, 6.0, 50.0, 1.0, 0.5],
            },
            {
                "id": "r3",
                "text": "Fake news debunked already!",
                "created_at": "Tue Mar 24 10:40:00 +0000 2015",
                "raw_user": {"id_str": "u3", "screen_name": "regular_guy", "verified": False, "followers_count": 500},
                "credibility_features": [0.0, 1.0, 0.0, 5.0, math.log1p(500), 4.0, 5.0, 3.0, 1.0, 1.0, 0.2, 0.1],
            },
        ],
        "edges": [("s0", "r1"), ("s0", "r2"), ("r2", "r3")],
    }


def test_nli_helpers_and_label_mapping():
    assert clean_tweet_for_nli("Hello   https://t.co/abc   world") == "Hello world"
    id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    assert resolve_nli_label_indices(id2label) == (0, 2, 1)
    pairs = collect_reaction_pairs([_sample_thread()], rumours_only=True)
    assert len(pairs) == 3
    assert pairs[0][0] == "r1"
    assert "http" not in pairs[0][2]


def test_structural_virality_exact_values():
    # Cây sao 5 nút (parent = [-1, 0, 0, 0, 0]): Wiener index = 2*(5-1)/5 = 1.6
    star = np.array([-1, 0, 0, 0, 0], dtype=np.int64)
    assert math.isclose(compute_structural_virality(star), 1.6, rel_tol=1e-6)

    # Cây đường thẳng 4 nút (0 -> 1 -> 2 -> 3): khoảng cách cặp trung bình = (1+2+3+1+2+1)*2 / 12 = 10/6
    path = np.array([-1, 0, 1, 2], dtype=np.int64)
    assert math.isclose(compute_structural_virality(path), 10.0 / 6.0, rel_tol=1e-6)


def test_misinfo_features_early_cutoffs_and_top_debunkers():
    th = _sample_thread()
    nli = {
        "r1": np.array([0.05, 0.15, 0.80], dtype=np.float32),
        "r2": np.array([0.02, 0.94, 0.04], dtype=np.float32),
        "r3": np.array([0.03, 0.88, 0.09], dtype=np.float32),
    }

    v_no = extract_misinfo_thread_features(th, nli_scores=nli, include_nli=False)
    v_full = extract_misinfo_thread_features(th, nli_scores=nli, include_nli=True)
    assert v_no.shape == (len(SNA_NO_NLI_NAMES),) == (28,)
    assert v_full.shape == (len(SNA_WITH_NLI_NAMES),) == (48,)
    assert np.allclose(v_full[:28], v_no)

    # Kiểm tra debunk_escalation dương (nửa đầu r1=0.15 < nửa sau r2,r3=0.91)
    idx_esc = SNA_WITH_NLI_NAMES.index("debunk_escalation")
    assert v_full[idx_esc] > 0.5

    # Cắt sớm ở 15 phút: chỉ còn r1 (5 phút), chưa có r2 (25 phút) & r3 (40 phút)
    v_15m = extract_misinfo_thread_features(th, nli_scores=nli, include_nli=True, cutoff_minutes=15.0)
    idx_nr = SNA_WITH_NLI_NAMES.index("log_num_reactions")
    assert math.isclose(v_15m[idx_nr], math.log1p(1), rel_tol=1e-5)

    # Top debunker phải là @verified_journo (r2: verified + 250k followers + 0.94 contradict)
    top3 = get_top_debunking_replies(th, nli_scores=nli, top_k=3)
    assert len(top3) == 3
    assert top3[0]["reply_id"] == "r2"
    assert top3[0]["verified"] is True
    assert top3[0]["using_real_nli"] is True


def test_dataset_with_nli_node_matrix_and_topk_ranking():
    th = _sample_thread()
    nli = {
        "r1": np.array([0.1, 0.2, 0.7], dtype=np.float32),
        "r2": np.array([0.05, 0.9, 0.05], dtype=np.float32),
        "r3": np.array([0.1, 0.8, 0.1], dtype=np.float32),
    }
    embs = {nid: torch.randn(16) for nid in ("s0", "r1", "r2", "r3")}
    ds = PHEMETreeDataset([th], embs, use_stance=True, nli_scores=nli)
    batch = collate_tree_batch([ds[0]])
    assert batch["stance_features"].shape == (1, 4, 5)
    assert math.isclose(float(batch["stance_features"][0, 0, 4]), 1.0, abs_tol=1e-6)  # is_source
    assert math.isclose(float(batch["stance_features"][0, 2, 1]), 0.9, abs_tol=1e-5)  # p_contradict of r2

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    rk = compute_topk_ranking_metrics(y, s)
    assert rk["top_20pct"]["recall"] == 1.0
    assert rk["top_20pct"]["lift"] == 5.0
