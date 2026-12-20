import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import PHEMETreeDataset, collate_tree_batch
from src.data.interaction_features import (
    INTERACTION_DIM,
    INTERACTION_FEATURE_NAMES,
    extract_interaction_features,
)
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer


def _make_sample_threads(dim=16):
    # Root đăng lúc 11:00:00, reply 1 sau 10 phút (chính tác giả gốc), reply 2 sau 60 phút (người khác)
    src = {
        "id": "s0",
        "text": "Breaking news update",
        "created_at": "Wed Jan 07 11:00:00 +0000 2015",
        "credibility_features": [0.2] * 12,
        "raw_user": {"id_str": "1001", "screen_name": "reporter_a"},
    }
    r1 = {
        "id": "r1",
        "text": "Correction to my previous tweet",
        "created_at": "Wed Jan 07 11:10:00 +0000 2015",
        "credibility_features": [0.2] * 12,
        "raw_user": {"id_str": "1001", "screen_name": "reporter_a"},
    }
    r2 = {
        "id": "r2",
        "text": "Is this confirmed?",
        "created_at": "Wed Jan 07 12:00:00 +0000 2015",
        "credibility_features": [0.1] * 12,
        "raw_user": {"id_str": "2002", "screen_name": "citizen_b"},
    }
    e0 = torch.zeros(dim)
    e0[0] = 1.0
    e1 = torch.zeros(dim)
    e1[0] = 1.0  # cos = 1.0
    e2 = torch.zeros(dim)
    e2[1] = 1.0  # cos = 0.0 (trực giao)

    emb = {"s0": e0, "r1": e1, "r2": e2}
    threads = [
        {
            "thread_id": "t0",
            "event": "charliehebdo",
            "label": 0,
            "source_tweet": src,
            "reactions": [r1, r2],
            "edges": [("s0", "r1"), ("s0", "r2")],
        }
    ]
    return threads, emb


def test_extract_interaction_features_exact_values():
    assert INTERACTION_DIM == 3
    assert INTERACTION_FEATURE_NAMES == ("log_delta_t_min", "cos_sim_to_root", "is_self_reply")
    threads, emb = _make_sample_threads(dim=8)
    th = threads[0]
    nodes = [th["source_tweet"]] + th["reactions"]
    times = np.array([1420628400.0, 1420629000.0, 1420632000.0])  # +0m, +10m, +60m
    t_emb = torch.stack([emb[n["id"]] for n in nodes])

    feats = extract_interaction_features(nodes, times, t_emb)
    assert feats.shape == (3, 3)

    # Node 0: root
    assert np.allclose(feats[0], [0.0, 1.0, 0.0], atol=1e-5)
    # Node 1: +10 phút, cos = 1.0, self-reply = 1.0
    assert np.isclose(feats[1, 0], math.log1p(10.0), atol=1e-5)
    assert np.isclose(feats[1, 1], 1.0, atol=1e-5)
    assert np.isclose(feats[1, 2], 1.0, atol=1e-5)
    # Node 2: +60 phút, cos = 0.0, self-reply = 0.0
    assert np.isclose(feats[2, 0], math.log1p(60.0), atol=1e-5)
    assert np.isclose(feats[2, 1], 0.0, atol=1e-5)
    assert np.isclose(feats[2, 2], 0.0, atol=1e-5)


def test_dataset_with_and_without_interaction_features():
    threads, emb = _make_sample_threads(dim=16)

    # Mặc định False -> giữ nguyên 12-d
    ds_default = PHEMETreeDataset(threads, emb)
    b_default = collate_tree_batch([ds_default[0]])
    assert b_default["user_features"].shape == (1, 3, 12)

    # Bật interaction -> 12 + 3 = 15-d
    ds_ctx = PHEMETreeDataset(threads, emb, use_interaction_features=True)
    b_ctx = collate_tree_batch([ds_ctx[0]])
    assert b_ctx["user_features"].shape == (1, 3, 15)
    # Kiểm tra giá trị is_self_reply ở cột cuối
    assert np.isclose(b_ctx["user_features"][0, 0, -1].item(), 0.0)
    assert np.isclose(b_ctx["user_features"][0, 1, -1].item(), 1.0)
    assert np.isclose(b_ctx["user_features"][0, 2, -1].item(), 0.0)

    # Kết hợp với ablation without_profile (8-d) -> 8 + 3 = 11-d
    ds_wop = PHEMETreeDataset(threads, emb, feature_group="without_profile", use_interaction_features=True)
    b_wop = collate_tree_batch([ds_wop[0]])
    assert b_wop["user_features"].shape == (1, 3, 11)


def test_model_forward_backward_context_and_combined_stance():
    torch.manual_seed(42)
    threads, emb = _make_sample_threads(dim=16)
    ds = PHEMETreeDataset(threads, emb, use_interaction_features=True, use_stance=True)
    b = collate_tree_batch([ds[0]])

    # 1. Chỉ Context3D (15-d User/Node Gate, không bật stance)
    m_ctx = UserCredibilityTemporalTreeTransformer(
        text_input_dim=16, user_input_dim=15, d_model=32, nhead=4,
        num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        use_user_credibility=True, fusion_type="gated", use_stance=False,
    )
    logits = m_ctx(
        text_features=b["text_features"], depths=b["depths"], user_features=b["user_features"],
        time_window_assignments=b["time_window_assignments"], adj_mask=b["adj_mask"],
        node_padding_mask=b["node_padding_mask"], num_windows=b["num_windows"],
    )
    assert logits.shape == (1, 2) and not torch.isnan(logits).any()
    nn.CrossEntropyLoss()(logits, b["labels"]).backward()
    assert m_ctx.user_encoder.mlp[1].weight.grad is not None
    assert m_ctx.user_encoder.mlp[1].weight.grad.abs().sum() > 0

    # 2. Kết hợp Context3D (15-d) + Gated Stance (5-d)
    m_both = UserCredibilityTemporalTreeTransformer(
        text_input_dim=16, user_input_dim=15, d_model=32, nhead=4,
        num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        use_user_credibility=True, fusion_type="gated", use_stance=True,
    )
    logits2 = m_both(
        text_features=b["text_features"], depths=b["depths"], user_features=b["user_features"],
        time_window_assignments=b["time_window_assignments"], adj_mask=b["adj_mask"],
        node_padding_mask=b["node_padding_mask"], num_windows=b["num_windows"],
        stance_features=b["stance_features"],
    )
    assert logits2.shape == (1, 2) and not torch.isnan(logits2).any()
    nn.CrossEntropyLoss()(logits2, b["labels"]).backward()
    assert m_both.stance_encoder.gate[0].weight.grad.abs().sum() > 0
