import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from src.data.stance_signals import stance_vector, STANCE_NAMES, STANCE_DIM
from src.data.dataset import PHEMETreeDataset, collate_tree_batch
from src.models.stance_encoder import StanceEncoder
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer


def _name(v):
    return STANCE_NAMES[int(np.argmax(v))]


def test_stance_rules():
    assert _name(stance_vector("@a This is fake, total hoax")) == "deny"
    assert _name(stance_vector("@a is this true?")) == "query"
    assert _name(stance_vector("@a confirmed by police")) == "support"
    assert _name(stance_vector("@a not true at all")) == "deny"
    assert _name(stance_vector("@a RIP to the victims")) == "comment"
    assert stance_vector("anything", is_source=True).tolist() == [1.0, 0.0, 0.0, 0.0]
    assert stance_vector("fake").shape == (STANCE_DIM,)


def _toy_threads(n_threads=3, n_reactions=4, dim=16):
    t = "Wed Jan 07 11:14:36 +0000 2015"
    emb, threads = {}, []
    for k in range(n_threads):
        src = {"id": f"s{k}", "text": "Breaking: something happened", "created_at": t,
               "credibility_features": [0.0] * 12}
        reacts = []
        texts = ["this is fake", "is this true?", "confirmed", "so sad"]
        for j in range(n_reactions):
            reacts.append({"id": f"r{k}_{j}", "text": texts[j % len(texts)], "created_at": t,
                           "credibility_features": [0.1] * 12})
        for x in [src] + reacts:
            emb[x["id"]] = torch.randn(dim)
        edges = [(src["id"], r["id"]) for r in reacts]
        threads.append({"thread_id": f"t{k}", "event": "e", "label": k % 2, "source_tweet": src,
                        "reactions": reacts, "edges": edges})
    return threads, emb


def test_dataset_and_collate_with_stance():
    threads, emb = _toy_threads()
    ds = PHEMETreeDataset(threads, emb, use_stance=True)
    batch = collate_tree_batch([ds[i] for i in range(len(ds))])
    st = batch["stance_features"]
    assert st.shape == (3, 5, STANCE_DIM)
    assert st[0, 0].tolist() == [1.0, 0.0, 0.0, 0.0]       # tweet goc = support
    assert _name(st[0, 1].numpy()) == "deny"                # "this is fake"
    assert _name(st[0, 2].numpy()) == "query"               # "is this true?"


def test_dataset_without_stance_unchanged():
    threads, emb = _toy_threads()
    ds = PHEMETreeDataset(threads, emb)                      # use_stance mac dinh = False
    batch = collate_tree_batch([ds[i] for i in range(len(ds))])
    assert "stance_features" not in batch


def test_stance_encoder_zero_init():
    enc = StanceEncoder(input_dim=4, hidden_dim=8, output_dim=16)
    out = enc(torch.randn(2, 5, 4))
    assert out.shape == (2, 5, 16)
    assert torch.allclose(out, torch.zeros_like(out))        # khoi tao 0 -> khong lam lech diem xuat phat


def test_model_with_stance_forward_backward():
    torch.manual_seed(0)
    threads, emb = _toy_threads(dim=16)
    ds = PHEMETreeDataset(threads, emb, use_stance=True)
    b = collate_tree_batch([ds[i] for i in range(len(ds))])
    model = UserCredibilityTemporalTreeTransformer(
        text_input_dim=16, d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16,
        fc_hidden_dim=32, use_user_credibility=True, fusion_type="additive",
        use_stance=True,
    )
    logits = model(
        text_features=b["text_features"], depths=b["depths"], user_features=b["user_features"],
        time_window_assignments=b["time_window_assignments"], adj_mask=b["adj_mask"],
        node_padding_mask=b["node_padding_mask"], num_windows=b["num_windows"],
        stance_features=b["stance_features"],
    )
    assert logits.shape == (3, 2) and not torch.isnan(logits).any()
    loss = nn.CrossEntropyLoss()(logits, b["labels"])
    loss.backward()
    assert model.stance_encoder.net[-1].weight.grad is not None
    assert model.stance_encoder.net[-1].weight.grad.abs().sum() > 0   # lop cuoi hoc duoc du khoi tao 0


def test_model_without_stance_ignores_input():
    torch.manual_seed(0)
    threads, emb = _toy_threads(dim=16)
    ds = PHEMETreeDataset(threads, emb, use_stance=True)
    b = collate_tree_batch([ds[i] for i in range(len(ds))])
    model = UserCredibilityTemporalTreeTransformer(
        text_input_dim=16, d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        use_user_credibility=True, fusion_type="additive", use_stance=False,
    ).eval()
    kw = dict(text_features=b["text_features"], depths=b["depths"], user_features=b["user_features"],
              time_window_assignments=b["time_window_assignments"], adj_mask=b["adj_mask"],
              node_padding_mask=b["node_padding_mask"], num_windows=b["num_windows"])
    with torch.no_grad():
        a = model(**kw)
        c = model(**kw, stance_features=b["stance_features"])
    assert torch.allclose(a, c)                              # use_stance=False -> bo qua stance_features
