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


def _active_labels(v):
    return {STANCE_NAMES[i] for i, val in enumerate(v) if val > 0.5}


def test_stance_rules_critical_and_emotion():
    assert STANCE_DIM == 5
    # 1. Phản bác / hoài nghi tính xác thực
    assert "deny" in _active_labels(stance_vector("@a This is fake, total hoax"))
    assert "deny" in _active_labels(stance_vector("@a not true at all"))
    assert "deny" in _active_labels(stance_vector("@a sounds suspicious, stop spreading rumors"))
    # Không được gán nhầm lên án đạo đức ("wrong") thành deny
    assert "deny" not in _active_labels(stance_vector("@a This terrorist attack is so wrong"))

    # 2. Chất vấn / hỏi xác minh nguồn tin (không bắt dấu '?' hỏi thăm thông thường)
    assert "query" in _active_labels(stance_vector("@a is this true?"))
    assert "query" in _active_labels(stance_vector("@BBCBreaking Are you sure they're hostages?"))
    assert "query" in _active_labels(stance_vector("@itvnews seriously? How was he locked out?"))
    assert "query" in _active_labels(stance_vector("@itvnews say what??"))
    assert "query" in _active_labels(stance_vector("@a source?"))
    assert "query" not in _active_labels(stance_vector("@a Are you safe? Hope everyone is ok"))

    # 3. Xác nhận / chứng thực cụ thể (không bắt 'yes' chung chung)
    assert "support" in _active_labels(stance_vector("@a confirmed by police"))
    assert "support" not in _active_labels(stance_vector("@a yes I agree"))

    # 4. Cảm xúc chia buồn / emoji được tách riêng khỏi comment
    assert "emotion" in _active_labels(stance_vector("@a RIP to the victims"))
    assert "emotion" in _active_labels(stance_vector("@501Awani OMFG 😩😭😭😭 so sad"))
    assert _active_labels(stance_vector("@a just saw the news")) == {"comment"}

    # 5. Đa nhãn: vừa chất vấn vừa cảm xúc
    both = _active_labels(stance_vector("@a seriously? This is so sad 😢"))
    assert "query" in both and "emotion" in both and "comment" not in both

    # 6. Tweet gốc mặc định support
    assert stance_vector("anything", is_source=True).tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert stance_vector("fake").shape == (STANCE_DIM,)


def _toy_threads(n_threads=3, n_reactions=4, dim=16):
    t = "Wed Jan 07 11:14:36 +0000 2015"
    emb, threads = {}, []
    for k in range(n_threads):
        src = {"id": f"s{k}", "text": "Breaking: something happened", "created_at": t,
               "credibility_features": [0.0] * 12}
        reacts = []
        texts = ["this is fake", "is this true?", "confirmed by police", "so sad 😢"]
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
    assert st[0, 0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]    # tweet gốc = support
    assert "deny" in _active_labels(st[0, 1].numpy())        # "this is fake"
    assert "query" in _active_labels(st[0, 2].numpy())       # "is this true?"
    assert "support" in _active_labels(st[0, 3].numpy())     # "confirmed by police"
    assert "emotion" in _active_labels(st[0, 4].numpy())     # "so sad 😢"


def test_dataset_without_stance_unchanged():
    threads, emb = _toy_threads()
    ds = PHEMETreeDataset(threads, emb)                      # use_stance mặc định = False
    batch = collate_tree_batch([ds[i] for i in range(len(ds))])
    assert "stance_features" not in batch


def test_stance_encoder_conservative_gated_init():
    torch.manual_seed(0)
    enc = StanceEncoder(input_dim=STANCE_DIM, hidden_dim=8, output_dim=16, fusion_type="gated").eval()
    node_repr = torch.randn(2, 5, 16)
    stance = torch.randn(2, 5, STANCE_DIM)
    out = enc(stance, node_repr=node_repr)
    assert out.shape == (2, 5, 16)
    assert enc.last_gate_mean is not None
    # Bias khởi tạo âm (-2.5) => beta ~ 0.076, bảo toàn phần lớn node_repr lúc khởi đầu
    assert 0.01 < enc.last_gate_mean < 0.15


def test_model_with_gated_stance_forward_backward():
    torch.manual_seed(0)
    threads, emb = _toy_threads(dim=16)
    ds = PHEMETreeDataset(threads, emb, use_stance=True)
    b = collate_tree_batch([ds[i] for i in range(len(ds))])
    model = UserCredibilityTemporalTreeTransformer(
        text_input_dim=16, d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16,
        fc_hidden_dim=32, use_user_credibility=True, fusion_type="gated",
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
    # Kiểm tra gradient chảy vào cả MLP và Gate của StanceEncoder
    assert model.stance_encoder.net[1].weight.grad is not None
    assert model.stance_encoder.net[1].weight.grad.abs().sum() > 0
    assert model.stance_encoder.gate[0].weight.grad is not None
    assert model.stance_encoder.gate[0].weight.grad.abs().sum() > 0


def test_model_without_stance_ignores_input():
    torch.manual_seed(0)
    threads, emb = _toy_threads(dim=16)
    ds = PHEMETreeDataset(threads, emb, use_stance=True)
    b = collate_tree_batch([ds[i] for i in range(len(ds))])
    model = UserCredibilityTemporalTreeTransformer(
        text_input_dim=16, d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        use_user_credibility=True, fusion_type="gated", use_stance=False,
    ).eval()
    kw = dict(text_features=b["text_features"], depths=b["depths"], user_features=b["user_features"],
              time_window_assignments=b["time_window_assignments"], adj_mask=b["adj_mask"],
              node_padding_mask=b["node_padding_mask"], num_windows=b["num_windows"])
    with torch.no_grad():
        a = model(**kw)
        c = model(**kw, stance_features=b["stance_features"])
    assert torch.allclose(a, c)                              # use_stance=False -> bỏ qua stance_features
