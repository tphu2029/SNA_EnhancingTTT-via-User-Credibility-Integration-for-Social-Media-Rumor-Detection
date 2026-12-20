"""Unit tests offline cho Credibility-Filtered Evidence Transformer (CF-Twitter-RoBERTa + SNA Gate)."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from experiments.train_cf_evidence import (
    CFEvidenceDataset,
    IGNORE_EVENT_INDEX,
    dann_grl_lambda,
    evaluate_cf,
    make_warmup_cosine_scheduler,
    train_one_epoch_cf,
)
from src.data.veracity_labels import IGNORE_VERACITY_INDEX
from src.models.cf_evidence_transformer import (
    CredibilityFilteredEvidenceNet,
    compute_disentanglement_ortho_loss,
    format_credibility_filtered_thread,
    grad_reverse,
)


class _TinyDummyEncoder(nn.Module):
    """Mock nhẹ giả lập HuggingFace AutoModel (chạy offline < 0.1s không cần tải weights)."""
    def __init__(self, vocab_size=64, hidden_size=32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids, attention_mask=None):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return type("Out", (), {"last_hidden_state": h})()


def _sample_thread():
    return {
        "thread_id": "t999",
        "event": "germanwings-crash",
        "label": 1,
        "annotation": {"is_rumour": "rumour", "misinformation": "1", "true": "0"},
        "source_tweet": {
            "id": "s0",
            "text": "Breaking: 142 people on board flight 4U9525 https://t.co/xyz",
            "created_at": "Tue Mar 24 10:00:00 +0000 2015",
            "raw_user": {"id_str": "u0", "screen_name": "news_src", "verified": False, "followers_count": 3200},
            "credibility_features": [0.0, 1.0, 0.0, 5.0, math.log1p(3200), 4.0, 5.0, 3.0, 1.0, 0.5, 0.1, 0.1],
        },
        "reactions": [
            {
                "id": "r1",
                "text": "So sad",
                "created_at": "Tue Mar 24 10:02:00 +0000 2015",
                "raw_user": {"id_str": "u1", "screen_name": "anon", "verified": False, "followers_count": 20},
                "credibility_features": [0.0, 0.0, 0.0, 3.0, math.log1p(20), 2.0, 3.0, 1.0, 0.0, 0.2, 0.1, 0.1],
            },
            {
                "id": "r2",
                "text": "False! Lufthansa CEO confirmed 150 people (144 passengers + 6 crew).",
                "created_at": "Tue Mar 24 10:15:00 +0000 2015",
                "raw_user": {"id_str": "u2", "screen_name": "reuters_rep", "verified": True, "followers_count": 400000},
                "credibility_features": [1.0, 1.0, 0.0, 7.0, math.log1p(400000), 5.0, 8.0, 4.0, 6.0, 50.0, 1.0, 0.5],
            },
        ],
        "edges": [("s0", "r1"), ("s0", "r2")],
    }


def test_format_credibility_filtered_thread_prioritizes_debunker():
    th = _sample_thread()
    nli = {
        "r1": np.array([0.05, 0.05, 0.90], dtype=np.float32),
        "r2": np.array([0.02, 0.95, 0.03], dtype=np.float32),
    }
    prompt = format_credibility_filtered_thread(th, nli_scores=nli, max_replies=1)
    assert "CLAIM (@news_src, Unverified, 3.2K fol)" in prompt
    assert "[DEBUNK|Ver|+15m]" in prompt
    assert "150 people" in prompt
    assert "So sad" not in prompt  # bị lọc bỏ khi max_replies=1


def test_cf_evidence_net_forward_backward_and_train_eval_smoke():
    torch.manual_seed(0)
    enc = {
        "input_ids": torch.randint(1, 60, (6, 16)),
        "attention_mask": torch.ones((6, 16), dtype=torch.long),
    }
    sna = np.random.randn(6, 48).astype(np.float32)
    r_y = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    v_y = np.array([IGNORE_VERACITY_INDEX, IGNORE_VERACITY_INDEX, 0, 0, 1, 2], dtype=np.int64)
    m_y = np.array([0, 0, 1, 1, 0, 0], dtype=np.int64)
    ds = CFEvidenceDataset(enc, sna, r_y, v_y, m_y, [f"t{i}" for i in range(6)], ["sydneysiege"] * 6)
    loader = DataLoader(ds, batch_size=3, shuffle=False)

    model = CredibilityFilteredEvidenceNet(
        encoder=_TinyDummyEncoder(vocab_size=64, hidden_size=32),
        hidden_size=32,
        sna_input_dim=48,
        use_sna_features=True,
    )
    groups = model.get_param_groups(lr_encoder=2e-5, lr_head=2e-4)
    assert len(groups) == 4 and groups[0]["lr"] == 2e-5 and groups[2]["lr"] == 2e-4

    opt = torch.optim.AdamW(groups)
    sched = make_warmup_cosine_scheduler(opt, 1, 4)
    r_crit = nn.CrossEntropyLoss()
    v_crit = nn.CrossEntropyLoss(ignore_index=IGNORE_VERACITY_INDEX)

    loss = train_one_epoch_cf(model, loader, opt, sched, None, r_crit, v_crit, 1.2, 1, torch.device("cpu"))
    assert np.isfinite(loss) and loss > 0

    ev = evaluate_cf(model, loader, r_crit, v_crit, 1.2, torch.device("cpu"))
    assert ev["rumour_metrics"]["accuracy"] >= 0.0
    assert ev["veracity_3class_metrics"]["macro_f1"] >= 0.0
    assert ev["resolved_veracity_metrics"]["auroc"] is not None
    assert ev["misinfo_e2e_metrics"]["auroc"] is not None


def test_grad_reverse_and_ortho_loss():
    x = torch.tensor([[1.0, 2.0, -3.0]], requires_grad=True)
    y = grad_reverse(x, lambd=0.25)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.25))

    a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b_orth = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert compute_disentanglement_ortho_loss(a, b_orth).item() < 1e-6
    assert abs(compute_disentanglement_ortho_loss(a, a).item() - 1.0) < 1e-5
    assert dann_grl_lambda(0.0, 0.2) == 0.0
    assert dann_grl_lambda(1.0, 0.2) > 0.19


def test_cf_evidence_net_dear_event_adversarial_train_eval_smoke():
    torch.manual_seed(7)
    enc = {
        "input_ids": torch.randint(1, 60, (8, 16)),
        "attention_mask": torch.ones((8, 16), dtype=torch.long),
    }
    sna = np.random.randn(8, 48).astype(np.float32)
    r_y = np.array([0, 0, 1, 1, 1, 1, 0, 1], dtype=np.int64)
    v_y = np.array([IGNORE_VERACITY_INDEX, IGNORE_VERACITY_INDEX, 0, 0, 1, 2, IGNORE_VERACITY_INDEX, 1], dtype=np.int64)
    m_y = np.array([0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    ev_ids = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    ds_tr = CFEvidenceDataset(enc, sna, r_y, v_y, m_y, [f"t{i}" for i in range(8)], ["e"] * 8, event_ids=ev_ids)
    # Test unseen event (IGNORE_EVENT_INDEX)
    ds_te = CFEvidenceDataset(
        enc, sna, r_y, v_y, m_y, [f"u{i}" for i in range(8)], ["unseen"] * 8,
        event_ids=np.full(8, IGNORE_EVENT_INDEX, dtype=np.int64),
    )
    tr_loader = DataLoader(ds_tr, batch_size=4, shuffle=False)
    te_loader = DataLoader(ds_te, batch_size=4, shuffle=False)

    model = CredibilityFilteredEvidenceNet(
        encoder=_TinyDummyEncoder(vocab_size=64, hidden_size=32),
        hidden_size=32,
        sna_input_dim=48,
        use_sna_features=True,
        use_event_adversarial=True,
        num_events=4,
    )
    opt = torch.optim.AdamW(model.get_param_groups(lr_encoder=2e-5, lr_head=2e-4))
    sched = make_warmup_cosine_scheduler(opt, 1, 4)
    r_crit = nn.CrossEntropyLoss()
    v_crit = nn.CrossEntropyLoss(ignore_index=IGNORE_VERACITY_INDEX)
    ev_crit = nn.CrossEntropyLoss(ignore_index=IGNORE_EVENT_INDEX)

    loss = train_one_epoch_cf(
        model, tr_loader, opt, sched, None, r_crit, v_crit, 1.2, 1, torch.device("cpu"),
        ev_crit=ev_crit, event_adv_lambda=0.2, event_loss_weight=0.2, event_ortho_weight=0.1,
        epoch_idx=1, total_epochs=4,
    )
    assert np.isfinite(loss) and loss > 0

    ev = evaluate_cf(model, te_loader, r_crit, v_crit, 1.2, torch.device("cpu"))
    assert ev["rumour_metrics"]["accuracy"] >= 0.0
    assert ev["misinfo_e2e_metrics"]["auroc"] is not None
    assert len(ev["predictions"]) == 8
