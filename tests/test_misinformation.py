"""Unit tests cho bài toán Phát hiện Thông tin Sai lệch (Misinformation / Veracity Detection)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from experiments.train_misinformation import (
    FocalLoss,
    compute_class_weights,
    evaluate_multitask,
    train_epoch_multitask,
)
from src.data.dataset import PHEMETreeDataset, collate_tree_batch
from src.data.interaction_features import INTERACTION_DIM
from src.data.veracity_labels import (
    IGNORE_VERACITY_INDEX,
    extract_four_class_label,
    extract_misinformation_binary_label,
    extract_veracity_label,
    summarize_veracity_distribution,
)
from src.models.multitask_ucttt import MultiTaskUCTTT
from src.models.ucttt_classifier import UserCredibilityTemporalTreeTransformer


def _make_thread(tid, label, ann, event="sydneysiege"):
    return {
        "thread_id": str(tid),
        "event": event,
        "label": label,
        "annotation": ann,
        "source_tweet": {
            "id": f"{tid}_0",
            "text": "Breaking: reports claim suspect escaped",
            "created_at": "Mon Dec 15 00:00:00 +0000 2014",
            "user": {"id_str": "u0"},
            "credibility_features": [1.0] * 12,
        },
        "reactions": [
            {
                "id": f"{tid}_1",
                "text": "This is fake news, police already denied it!",
                "created_at": "Mon Dec 15 00:05:00 +0000 2014",
                "user": {"id_str": "u1"},
                "credibility_features": [0.5] * 12,
            },
            {
                "id": f"{tid}_2",
                "text": "Is this confirmed? Any source?",
                "created_at": "Mon Dec 15 00:12:00 +0000 2014",
                "user": {"id_str": "u2"},
                "credibility_features": [0.2] * 12,
            },
        ],
        "edges": [(f"{tid}_0", f"{tid}_1"), (f"{tid}_0", f"{tid}_2")],
    }


def _make_embeddings(threads, dim=32):
    torch.manual_seed(0)
    embs = {}
    for th in threads:
        embs[str(th["source_tweet"]["id"])] = torch.randn(dim)
        for r in th["reactions"]:
            embs[str(r["id"])] = torch.randn(dim)
    return embs


def test_veracity_label_extraction():
    th_nr = _make_thread("1", 0, {"is_rumour": "nonrumour"})
    th_false = _make_thread("2", 1, {"is_rumour": "rumour", "misinformation": "1", "true": "0"})
    th_true = _make_thread("3", 1, {"is_rumour": "rumour", "misinformation": "0", "true": "1"})
    th_unv = _make_thread("4", 1, {"is_rumour": "rumour", "misinformation": "0", "true": "0"})

    assert extract_veracity_label(th_nr) == IGNORE_VERACITY_INDEX
    assert extract_veracity_label(th_false) == 0
    assert extract_veracity_label(th_true) == 1
    assert extract_veracity_label(th_unv) == 2

    assert extract_four_class_label(th_nr) == 0
    assert extract_four_class_label(th_false) == 1
    assert extract_four_class_label(th_true) == 2
    assert extract_four_class_label(th_unv) == 3

    assert extract_misinformation_binary_label(th_nr) == 0
    assert extract_misinformation_binary_label(th_false) == 1
    assert extract_misinformation_binary_label(th_true) == 0
    assert extract_misinformation_binary_label(th_unv) == 0

    dist = summarize_veracity_distribution([th_nr, th_false, th_true, th_unv])
    assert dist["total_threads"] == 4
    assert dist["total_rumours"] == 3
    assert dist["overall"]["False (Misinformation)"] == 1


def test_multitask_model_probabilities_and_pretrained_load(tmp_path):
    threads = [
        _make_thread("1", 0, {"is_rumour": "nonrumour"}),
        _make_thread("2", 1, {"is_rumour": "rumour", "misinformation": "1", "true": "0"}),
        _make_thread("3", 1, {"is_rumour": "rumour", "misinformation": "0", "true": "1"}),
        _make_thread("4", 1, {"is_rumour": "rumour", "misinformation": "0", "true": "0"}),
    ]
    embs = _make_embeddings(threads, dim=32)
    ds = PHEMETreeDataset(threads, embs, use_stance=True, use_interaction_features=True)
    batch = collate_tree_batch([ds[i] for i in range(len(ds))])

    assert batch["veracity_labels"].tolist() == [IGNORE_VERACITY_INDEX, 0, 1, 2]
    assert batch["misinfo_labels"].tolist() == [0, 1, 0, 0]
    assert batch["user_features"].shape[-1] == 12 + INTERACTION_DIM

    # Kiểm tra tương thích load checkpoint từ UserCredibilityTemporalTreeTransformer
    stage1 = UserCredibilityTemporalTreeTransformer(
        text_input_dim=32, user_input_dim=12 + INTERACTION_DIM,
        d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        use_user_credibility=True, use_stance=True,
    )
    ckpt = tmp_path / "stage1.pt"
    torch.save(stage1.state_dict(), ckpt)

    mt = MultiTaskUCTTT(
        text_input_dim=32, user_input_dim=12 + INTERACTION_DIM,
        d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        veracity_hidden_dim=24, use_user_credibility=True, use_stance=True,
    )
    info = mt.load_pretrained_rumour_backbone(str(ckpt), strict=True)
    assert info == {"missing": 0, "unexpected": 0}

    out = mt(
        text_features=batch["text_features"],
        depths=batch["depths"],
        user_features=batch["user_features"],
        time_window_assignments=batch["time_window_assignments"],
        adj_mask=batch["adj_mask"],
        node_padding_mask=batch["node_padding_mask"],
        num_windows=batch["num_windows"],
        stance_features=batch["stance_features"],
    )
    probs = MultiTaskUCTTT.compute_joint_probabilities(out["rumour_logits"], out["veracity_logits"])
    assert probs["four_class_probs"].shape == (4, 4)
    assert torch.allclose(probs["four_class_probs"].sum(dim=-1), torch.ones(4), atol=1e-5)
    expected_misinfo = probs["rumour_probs"][:, 1] * probs["veracity_cond_probs"][:, 0]
    assert torch.allclose(probs["misinfo_joint_prob"], expected_misinfo, atol=1e-6)


def test_multitask_train_and_eval_smoke():
    threads = [
        _make_thread("1", 0, {"is_rumour": "nonrumour"}),
        _make_thread("2", 0, {"is_rumour": "nonrumour"}),
        _make_thread("3", 1, {"is_rumour": "rumour", "misinformation": "1", "true": "0"}),
        _make_thread("4", 1, {"is_rumour": "rumour", "misinformation": "1", "true": "0"}),
        _make_thread("5", 1, {"is_rumour": "rumour", "misinformation": "0", "true": "1"}),
        _make_thread("6", 1, {"is_rumour": "rumour", "misinformation": "0", "true": "0"}),
    ]
    embs = _make_embeddings(threads, dim=32)
    ds = PHEMETreeDataset(threads, embs, use_stance=True, use_interaction_features=True)
    loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=collate_tree_batch)

    model = MultiTaskUCTTT(
        text_input_dim=32, user_input_dim=12 + INTERACTION_DIM,
        d_model=32, nhead=4, num_tree_layers=1, gru_hidden_dim=16, fc_hidden_dim=32,
        veracity_hidden_dim=24, use_user_credibility=True, use_stance=True,
    )
    r_crit = nn.CrossEntropyLoss()
    v_w = compute_class_weights([0, 0, 1, 2], num_classes=3, mode="sqrt")
    v_crit = FocalLoss(weight=v_w, gamma=2.0, ignore_index=IGNORE_VERACITY_INDEX)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    tr = train_epoch_multitask(model, loader, opt, r_crit, v_crit, 1.0, torch.device("cpu"))
    assert np.isfinite(tr["loss"]) and tr["loss"] > 0

    ev = evaluate_multitask(model, loader, r_crit, v_crit, 1.0, torch.device("cpu"))
    assert ev["rumour_metrics"]["accuracy"] >= 0.0
    assert ev["veracity_3class_metrics"]["macro_f1"] >= 0.0
    assert ev["resolved_veracity_metrics"]["auroc"] is not None
    assert ev["misinfo_e2e_metrics"]["auroc"] is not None
    assert len(ev["predictions"]) == len(threads)


def test_demo_stage2_auto_loads_kaggle_predictions(tmp_path):
    """Kiểm chứng Demo engine tự nạp file *_results.json + *_predictions.json từ Kaggle ngay khi giải nén."""
    import json
    from demo.inference_engine import RumorDetectionDemoEngine

    th = _make_thread("544380899639689216", 1, {"is_rumour": "rumour", "misinformation": "1", "true": "0"}, event="sydneysiege")
    mis_dir = tmp_path / "results" / "misinformation"
    mis_dir.mkdir(parents=True)

    run_tag = "multitask_ucttt_gated_ctx_stance_loeo_e5"
    (mis_dir / f"{run_tag}_results.json").write_text(
        json.dumps({
            "run_tag": run_tag,
            "hyperparameters": {"use_user_credibility": True, "use_interaction_features": True, "use_stance": True},
            "folds": [{"fold_name": "sydneysiege", "val_tuned_misinfo_threshold": 0.28}],
        }),
        encoding="utf-8",
    )
    (mis_dir / f"{run_tag}_predictions.json").write_text(
        json.dumps([{
            "thread_id": "544380899639689216",
            "event": "sydneysiege",
            "rumour_true": 1,
            "veracity_true": 0,
            "four_class_true": 1,
            "misinfo_true": 1,
            "p_rumour": 0.82,
            "p_false_given_rumour": 0.65,
            "p_true_given_rumour": 0.25,
            "p_unverified_given_rumour": 0.10,
            "p_misinfo_joint": 0.533,
            "four_class_pred": 1,
            "misinfo_pred": 1,
        }]),
        encoding="utf-8",
    )

    eng = RumorDetectionDemoEngine(device="cpu")
    eng.root_dir = tmp_path
    res = eng.predict_misinformation_stage2(th, fold_idx=4)

    assert res["available"] is True
    assert res["is_misinformation_gt"] is True
    assert res["ucttt"] is not None
    assert abs(res["ucttt"]["p_misinfo_joint"] - 0.533) < 1e-6
    assert res["ucttt"]["misinfo_pred"] == 1
    assert res["ucttt"]["threshold"] == 0.28
    assert res["spread_telemetry"]["deny_count"] == 1
    assert res["spread_telemetry"]["query_count"] == 1
