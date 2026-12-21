"""Unit tests cho pipeline giải thích Exact TreeSHAP Tầng 2 (experiments/explain_stage2_shap.py)."""
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.explain_stage2_shap import (
    FEATURE_DISPLAY_NAMES,
    GROUP_DEFS,
    compute_oof_treeshap,
    extract_local_case_explanation,
    plot_global_e2e_misinfo,
    plot_global_resolved_vs_true,
    plot_local_cases,
    summarize_shap_results,
)
from src.data.misinfo_features import SNA_WITH_NLI_NAMES


def _make_synthetic_dataset(n: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    d = len(SNA_WITH_NLI_NAMES)
    X = rng.normal(0.0, 1.0, size=(n, d))
    # Tạo tín hiệu rõ cho 2 đặc trưng NLI + 1 đặc trưng User Credibility
    idx_cw_con = SNA_WITH_NLI_NAMES.index("cred_weighted_contradict")
    idx_nli_con = SNA_WITH_NLI_NAMES.index("nli_mean_contradict")
    idx_src_fol = SNA_WITH_NLI_NAMES.index("src_log_followers")
    logits = 2.2 * X[:, idx_cw_con] + 1.5 * X[:, idx_nli_con] - 1.0 * X[:, idx_src_fol]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs > np.median(probs)).astype(np.int64)
    return X, y


def test_all_48_features_mapped_to_groups_and_labels():
    assert len(SNA_WITH_NLI_NAMES) == 48
    grouped = [fn for _, _, _, fnames in GROUP_DEFS for fn in fnames]
    assert len(grouped) == 48
    assert set(grouped) == set(SNA_WITH_NLI_NAMES)
    for fn in SNA_WITH_NLI_NAMES:
        assert fn in FEATURE_DISPLAY_NAMES


def test_oof_treeshap_additivity_and_ranking():
    X, y = _make_synthetic_dataset(n=120, seed=7)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)
    splits = list(skf.split(X, y))

    oof = compute_oof_treeshap(X, y, splits, seed=7)
    assert oof["shap_values"].shape == X.shape
    assert oof["covered_mask"].all()
    # Exact TreeSHAP additivity & sigmoid reconstruction
    assert oof["metrics"]["max_additivity_error"] < 1e-6
    assert oof["metrics"]["max_prob_reconstruction_error"] < 1e-6
    assert oof["metrics"]["auroc"] > 0.85

    summary = summarize_shap_results(X, oof["shap_values"], SNA_WITH_NLI_NAMES, oof["covered_mask"])
    assert len(summary["feature_ranking"]) == 48
    top3 = {item["feature"] for item in summary["feature_ranking"][:3]}
    assert "cred_weighted_contradict" in top3

    # Tỷ trọng 4 nhóm cộng lại xấp xỉ 100%
    share_sum = sum(v["share_pct"] for v in summary["group_shares"].values())
    assert abs(share_sum - 100.0) <= 0.15


def test_local_explanation_and_plots_created(tmp_path: Path):
    X, y = _make_synthetic_dataset(n=90, seed=11)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=11)
    splits = list(skf.split(X, y))

    oof = compute_oof_treeshap(X, y, splits, seed=11)
    summary = summarize_shap_results(X, oof["shap_values"], SNA_WITH_NLI_NAMES, oof["covered_mask"])

    dummy_thread = {
        "thread_id": "999001",
        "event": "sydneysiege",
        "source_tweet": {"text": "Test misinformation claim", "user": {"screen_name": "tester"}},
        "reactions": [{"id": "r1"}, {"id": "r2"}],
        "veracity": "false",
        "label": 1,
    }
    case = extract_local_case_explanation(0, dummy_thread, X, oof, SNA_WITH_NLI_NAMES, top_k=6)
    case["short_label"] = "@tester (Sydney Siege)"
    case["claim_vi"] = "Tin giả thử nghiệm"
    assert len(case["top_factors"]) == 6

    p1 = tmp_path / "global_res.png"
    p2 = tmp_path / "global_e2e.png"
    p3 = tmp_path / "local_cases.png"
    plot_global_resolved_vs_true(X, oof, summary, summary, 0.91, SNA_WITH_NLI_NAMES, p1)
    plot_global_e2e_misinfo(X, oof, summary, SNA_WITH_NLI_NAMES, p2)
    plot_local_cases([case], p3)

    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 10_000


def test_demo_engine_loads_shap_summary_and_signature_case():
    from demo.inference_engine import RumorDetectionDemoEngine

    engine = RumorDetectionDemoEngine(device="cpu")
    summary = engine.load_shap_summary(force_reload=True)
    if summary is None:
        return  # Bỏ qua nếu môi trường CI chưa chép results/shap_explainability_results/
    assert "resolved_false_vs_true_cv5" in summary
    dummy_sig = {"thread_id": "544277852968210432", "event": "sydneysiege"}
    exp = engine.explain_thread_local_shap(dummy_sig, top_k=8)
    assert exp is not None
    assert exp["source_type"] == "oof_kaggle_cv5"
    assert len(exp["top_factors"]) == 8
    assert exp["top_factors"][0]["feature"] == "nli_max_contradict"


def test_preset_cases_match_report_signature_ids():
    from demo.preset_cases import MISINFO_PRESET_CASES, STAGE1_PRESET_CASES

    assert len(MISINFO_PRESET_CASES) == 5
    assert len(STAGE1_PRESET_CASES) == 5
    m_ids = [c["thread_id"] for c in MISINFO_PRESET_CASES]
    # 3 ca tiêu biểu trong Bảng 6 & Hình 5 Báo cáo Final phải đứng đầu tiên
    assert m_ids[:3] == ["544277852968210432", "552978476605923328", "581300992194572288"]
    # Ca 4 (Ottawa LOEO DEAR-GRL) tự bật giao thức LOEO
    assert MISINFO_PRESET_CASES[3]["default_protocol"] == "loeo"


