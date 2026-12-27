"""Misinformation Spread Detector — Dashboard Phân tích & Đánh giá Mô hình (Nhóm 6 · PHEME v5)."""
import html
import json
import math
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.inference_engine import EVENT_FOLD_MAP, RumorDetectionDemoEngine
from demo.preset_cases import MISINFO_PRESET_CASES, STAGE1_PRESET_CASES
from demo.tracing_view import load_metrics, render_tracing_view
from demo.utils import parse_twitter_datetime
from src.data.veracity_labels import extract_four_class_label

# Hai trang của hướng cũ (mô hình tự phán đúng/sai) đã ẩn để dashboard tập trung vào truy vết. Đổi thành True để mở lại.
SHOW_OLD_PAGES = False
NEEDS_MODELS = ("Trang này cần vector BERT và trọng số mô hình đã huấn luyện, không có trên GitHub (xem README, mục 4). "
                "Trang \"Truy vết tin đã kiểm chứng\" không cần hai thứ đó.")

st.set_page_config(
    page_title="Misinformation Spread Detector · PHEME v5",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Thiết kế tối giản, sắc nét, tương thích cả Dark / Light Mode
st.markdown("""
<style>
    .block-container {
        padding-top: 4rem;
        padding-bottom: 2rem;
        max-width: 1320px;
    }
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 12px;
        padding-bottom: 14px;
        margin-bottom: 16px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    }
    .topbar-title {
        font-size: 24px;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: var(--text-color, #f8fafc);
        margin: 0;
        line-height: 1.2;
    }
    .topbar-sub {
        font-size: 13.5px;
        color: var(--text-color, #94a3b8);
        opacity: 0.72;
        margin-top: 4px;
    }
    .topbar-meta {
        display: flex;
        gap: 14px;
        font-size: 12.5px;
        color: var(--text-color, #94a3b8);
        opacity: 0.8;
    }
    .panel {
        background-color: var(--secondary-background-color, #1e293b);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 14px;
    }
    .panel-label {
        font-size: 11.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-color, #94a3b8);
        opacity: 0.65;
        margin-bottom: 8px;
    }
    .tweet-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 10px;
    }
    .tweet-author {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .avatar-dot {
        width: 38px;
        height: 38px;
        border-radius: 50%;
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(59, 130, 246, 0.35);
        color: #60a5fa;
        font-weight: 700;
        font-size: 15px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .tweet-body {
        font-size: 15.5px;
        line-height: 1.55;
        color: var(--text-color, #f8fafc);
        padding: 10px 0 12px 0;
    }
    .stat-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 18px;
        padding-top: 10px;
        border-top: 1px solid rgba(148, 163, 184, 0.16);
        font-size: 12.5px;
        color: var(--text-color, #cbd5e1);
        opacity: 0.85;
    }
    .pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        line-height: 1.4;
    }
    .model-score-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        margin: 10px 0 12px 0;
        padding: 10px 12px;
        border-radius: 8px;
        background: rgba(148, 163, 184, 0.08);
    }
    .score-big {
        font-size: 26px;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1;
    }
    .bar-row {
        margin: 7px 0;
        font-size: 12.8px;
    }
    .bar-top {
        display: flex;
        justify-content: space-between;
        margin-bottom: 3px;
    }
    .bar-track {
        background: rgba(148, 163, 184, 0.20);
        border-radius: 4px;
        height: 7px;
        overflow: hidden;
    }
    .reply-item {
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-left-width: 3px;
        border-radius: 7px;
        padding: 10px 12px;
        margin-bottom: 8px;
        font-size: 13px;
    }
    .reply-meta {
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 4px;
        font-size: 12.2px;
    }
    .muted {
        color: var(--text-color, #94a3b8);
        opacity: 0.72;
        font-size: 12.5px;
    }
    .section-title {
        font-size: 16.5px;
        font-weight: 700;
        color: var(--text-color, #f8fafc);
        margin: 14px 0 8px 0;
        letter-spacing: -0.01em;
    }
    .case-note {
        font-size: 13.5px;
        color: var(--text-color, #cbd5e1);
        opacity: 0.88;
        padding: 8px 12px;
        border-left: 3px solid #3b82f6;
        background: rgba(59, 130, 246, 0.07);
        border-radius: 0 6px 6px 0;
        margin: 8px 0 12px 0;
    }
</style>
""", unsafe_allow_html=True)

EVENT_DISPLAY = {
    "sydneysiege": "Sydney Siege",
    "charliehebdo": "Charlie Hebdo",
    "germanwings-crash": "Germanwings Crash",
    "ottawashooting": "Ottawa Shooting",
    "ferguson": "Ferguson",
}


@st.cache_resource
def get_engine():
    engine = RumorDetectionDemoEngine()
    engine.load_data()
    return engine


def load_warnable() -> dict:
    """Tỷ lệ phản hồi còn cảnh báo kịp theo số giờ kiểm chứng: hệ thống hiện tại và mức tối đa."""
    path = ROOT / "results/claim_matching/extensions.json"
    return json.loads(path.read_text(encoding="utf-8"))["warnable"]["current"]["by_delay_hours"]


def render_topbar():
    metrics = load_metrics()
    meta = "<span>Nhóm 6 (G06-B.1)</span>"
    if metrics:
        block = metrics["delays"]["0"]
        warnable = load_warnable()["1"]["system"]
        meta += (
            f"<span>·</span><span>So khớp AP <b>{block['combined']['ap']:.2f}</b></span>"
            f"<span>·</span><span>CF đối chứng AP <b>{block['cf_model']['ap']:.2f}</b></span>"
            f"<span>·</span><span>Cảnh báo kịp sau 1 giờ <b>{warnable * 100:.0f}%</b></span>"
        )
    st.markdown(f"""
    <div class="topbar">
        <div>
            <div class="topbar-title">Misinformation Spread Detector</div>
            <div class="topbar-sub">Social Network Analysis · PHEME v5 (5,447 threads) · UC-TTT &amp; truy vết tin đã kiểm chứng (TF-IDF + MiniLM + NLI)</div>
        </div>
        <div class="topbar-meta">{meta}</div>
    </div>
    """, unsafe_allow_html=True)


def _veracity_badge_style(four_cls: int):
    if four_cls == 1:
        return "False (Misinformation)", "#ef4444", "rgba(239,68,68,0.16)"
    if four_cls == 2:
        return "True Rumour", "#0ea5e9", "rgba(14,165,233,0.16)"
    if four_cls == 3:
        return "Unverified Rumour", "#f59e0b", "rgba(245,158,11,0.16)"
    return "Non-rumour", "#10b981", "rgba(16,185,129,0.16)"


def render_stage2_card(title: str, subtitle: str, pred_obj: dict, accent: str, gt_misinfo: bool, proto_label: str):
    p_r = pred_obj.get("p_rumour", 0.0) * 100.0
    p_f = pred_obj["p_false_given_rumour"] * 100.0
    p_t = pred_obj["p_true_given_rumour"] * 100.0
    p_u = pred_obj["p_unverified_given_rumour"] * 100.0
    p_m = pred_obj["p_misinfo_joint"] * 100.0
    is_alert = bool(pred_obj["misinfo_pred"] == 1)

    badge_col = "#ef4444" if is_alert else "#10b981"
    badge_bg = "rgba(239,68,68,0.16)" if is_alert else "rgba(16,185,129,0.16)"
    badge_txt = "Misinformation" if is_alert else "Non-misinfo"

    ok = (is_alert == gt_misinfo)
    match_html = '<span style="color:#10b981; font-weight:600;">Đúng nhãn</span>' if ok else '<span style="color:#ef4444; font-weight:600;">Sai nhãn</span>'

    st.markdown(f"""
    <div class="panel" style="border-top: 3px solid {accent};">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
            <div>
                <div style="font-weight:700; font-size:15px;">{title}</div>
                <div class="muted">{subtitle}</div>
            </div>
            <span class="pill" style="color:{badge_col}; background:{badge_bg};">{badge_txt}</span>
        </div>
        <div class="model-score-row">
            <div>
                <div style="font-size:12.5px; font-weight:600;">P(Misinformation)</div>
                <div class="muted">P(R) {p_r:.1f}% × P(False|R) {p_f:.1f}%</div>
            </div>
            <div class="score-big" style="color:{badge_col};">{p_m:.1f}%</div>
        </div>
        <div class="bar-row">
            <div class="bar-top"><span>Head 1 · P(Rumour)</span><b>{p_r:.1f}%</b></div>
            <div class="bar-track"><div style="background:#8b5cf6; width:{p_r}%; height:100%;"></div></div>
        </div>
        <div class="bar-row">
            <div class="bar-top"><span>Head 2 · False | Rumour</span><b style="color:#ef4444;">{p_f:.1f}%</b></div>
            <div class="bar-track"><div style="background:#ef4444; width:{p_f}%; height:100%;"></div></div>
        </div>
        <div class="bar-row">
            <div class="bar-top"><span>Head 2 · True | Rumour</span><b style="color:#0ea5e9;">{p_t:.1f}%</b></div>
            <div class="bar-track"><div style="background:#0ea5e9; width:{p_t}%; height:100%;"></div></div>
        </div>
        <div class="bar-row">
            <div class="bar-top"><span>Head 2 · Unverified | Rumour</span><b style="color:#f59e0b;">{p_u:.1f}%</b></div>
            <div class="bar-track"><div style="background:#f59e0b; width:{p_u}%; height:100%;"></div></div>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:11px; padding-top:8px; border-top:1px solid rgba(148,163,184,0.14); font-size:12.2px; flex-wrap:wrap; gap:6px;">
            <span>4 lớp: <b>{pred_obj['four_class_pred_name']}</b> · {match_html}</span>
            <span class="muted">Ngưỡng {pred_obj['threshold']*100:.1f}% · OOF {proto_label}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_benchmark_view(engine: RumorDetectionDemoEngine):
    metrics = load_metrics()
    fig_dir = ROOT / "results" / "figures"
    if metrics:
        block = metrics["delays"]["0"]
        warnable = load_warnable()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("So khớp · AP", f"{block['combined']['ap']:.2f}", f"CF đối chứng {block['cf_model']['ap']:.2f}", delta_color="off")
        k2.metric("100 bài nghi nhất · đúng", f"{block['combined']['top_k']['100']['precision'] * 100:.0f}%",
                  f"CF đối chứng {block['cf_model']['top_k']['100']['precision'] * 100:.0f}%", delta_color="off")
        for column, hours in ((k3, "1"), (k4, "6")):
            column.metric(f"Cảnh báo kịp sau {hours} giờ", f"{warnable[hours]['system'] * 100:.0f}% phản hồi",
                          f"tối đa {warnable[hours]['if_every_post_were_found'] * 100:.0f}% nếu tìm ra mọi bài", delta_color="off")

    t0, t1, t2, t3, t4 = st.tabs([
        "Truy vết tin đã kiểm chứng",
        "Đối chứng: CF (CV5 & LOEO)",
        "Baseline NLI & Lan truyền",
        "Phân tích TreeSHAP",
        "Dữ liệu, Tầng 1 & Chi phí",
    ])

    with t0:
        for name in ("claim_matching_ranking.png", "claim_spread_curve.png",
                     "claim_warnable_replies.png", "claim_story_timelines.png"):
            if (fig_dir / name).exists():
                st.image(str(fig_dir / name), width="stretch")

    with t1:
        st.markdown('<div class="section-title">Giám sát trong sự kiện (5-Fold Stratified CV · 5,447 luồng)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Mô hình": "MT-TTT Baseline (Frozen BERT)", "False vs True (Acc / F1)": "82.24% / 76.81%", "4-Class (Acc / F1)": "75.84% / 59.81%", "E2E (Acc / AUROC / Lift@5%)": "92.53% / 0.852 / 8.01×"},
            {"Mô hình": "MT-UC-TTT + NLI (Frozen BERT)", "False vs True (Acc / F1)": "81.86% / 76.69%", "4-Class (Acc / F1)": "76.26% / 60.82%", "E2E (Acc / AUROC / Lift@5%)": "93.46% / 0.857 / 8.18×"},
            {"Mô hình": "CF-Twitter-RoBERTa + SNA + NLI", "False vs True (Acc / F1)": "86.92% / 82.99%", "4-Class (Acc / F1)": "81.46% / 70.16%", "E2E (Acc / AUROC / Lift@5%)": "95.32% / 0.918 / 10.74×"},
        ]), width="stretch", hide_index=True)

        st.markdown('<div class="section-title">Sự kiện hoàn toàn mới (5-Fold LOEO · v1 → v4b DEAR-GRL)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Phiên bản": "v1 · MT-TTT (Frozen BERT)", "False vs True (4-Ev / Pool)": "50.27% / 52.00%", "E2E AUROC / F1": "0.5504 / 4.64%", "Lift@5% / Rec@10%": "1.67× / 15.3%"},
            {"Phiên bản": "v2a · UC-TTT × SNA-LGBM + NLI", "False vs True (4-Ev / Pool)": "52.83% / 52.44%", "E2E AUROC / F1": "0.6670 / 16.70%", "Lift@5% / Rec@10%": "2.00× / 18.6%"},
            {"Phiên bản": "v2b · UC-TTT × CF Head 2 (nối cứng)", "False vs True (4-Ev / Pool)": "49.73% / 50.80%", "E2E AUROC / F1": "0.6248 / —", "Lift@5% / Rec@10%": "1.89× / —"},
            {"Phiên bản": "v3 · CF-TwRoBERTa + SNA + NLI (E2E)", "False vs True (4-Ev / Pool)": "49.73% / 50.80%", "E2E AUROC / F1": "0.7306 / 8.88%", "Lift@5% / Rec@10%": "2.23× / 21.4%"},
            {"Phiên bản": "v4a · + DEAR-GRL (λ = 0.15)", "False vs True (4-Ev / Pool)": "50.20% / 52.02%", "E2E AUROC / F1": "0.7339 / 11.17%", "Lift@5% / Rec@10%": "2.73× / 27.5%"},
            {"Phiên bản": "v4b · + DEAR-GRL (λ = 0.30)", "False vs True (4-Ev / Pool)": "46.32% / 48.09%", "E2E AUROC / F1": "0.7240 / 8.40%", "Lift@5% / Rec@10%": "1.95× / 22.2%"},
        ]), width="stretch", hide_index=True)

        p_f2 = fig_dir / "misinformation_stage2_comparison.png"
        if p_f2.exists():
            st.image(str(p_f2), width="stretch")

    with t2:
        st.markdown('<div class="section-title">7 Baseline NLI & SNA trên LOEO</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Baseline": "TF-IDF + LR", "False vs True (4-Ev)": "47.12% (±3.06%)", "Pool F1": "48.61%", "AUROC": "0.4789", "3-Class F1 (False)": "32.20% (16.16%)"},
            {"Baseline": "Frozen BERT + LR", "False vs True (4-Ev)": "53.97% (±5.45%)", "Pool F1": "53.66%", "AUROC": "0.6036", "3-Class F1 (False)": "31.72% (23.10%)"},
            {"Baseline": "SNA-LightGBM (w/o NLI)", "False vs True (4-Ev)": "50.00% (±2.49%)", "Pool F1": "51.13%", "AUROC": "0.5113", "3-Class F1 (False)": "31.02% (19.71%)"},
            {"Baseline": "SNA-LightGBM (+ NLI)", "False vs True (4-Ev)": "50.97% (±3.39%)", "Pool F1": "52.17%", "AUROC": "0.5275", "3-Class F1 (False)": "30.06% (20.46%)"},
            {"Baseline": "SNA-XGBoost (+ NLI)", "False vs True (4-Ev)": "50.46% (±1.58%)", "Pool F1": "51.41%", "AUROC": "0.5304", "3-Class F1 (False)": "31.47% (22.45%)"},
            {"Baseline": "UC-TTT + DeBERTa-NLI", "False vs True (4-Ev)": "53.67% (±5.93%)", "Pool F1": "53.51%", "AUROC": "0.5535", "3-Class F1 (False)": "35.60% (26.30%)"},
            {"Baseline": "Hybrid (BERT + SNA-LGBM + NLI)", "False vs True (4-Ev)": "56.59% (±6.45%)", "Pool F1": "56.40%", "AUROC": "0.5899", "3-Class F1 (False)": "33.34% (22.42%)"},
        ]), width="stretch", hide_index=True)

        st.markdown('<div class="section-title">Động lực lan truyền theo 4 lớp PHEME v5</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Nhóm": "Non-rumour", "Luồng": 3584, "Med Δt (phút)": 29.3, "Wiener Virality": 2.82, "NLI Contradict / Bác bỏ mạnh trong 24 giờ đầu": "19.45% / 59.5%"},
            {"Nhóm": "False (Misinformation)", "Luồng": 360, "Med Δt (phút)": 15.5, "Wiener Virality": 2.47, "NLI Contradict / Bác bỏ mạnh trong 24 giờ đầu": "16.84% / 58.1%"},
            {"Nhóm": "True Rumour", "Luồng": 963, "Med Δt (phút)": 13.8, "Wiener Virality": 2.45, "NLI Contradict / Bác bỏ mạnh trong 24 giờ đầu": "14.63% / 52.5%"},
            {"Nhóm": "Unverified Rumour", "Luồng": 540, "Med Δt (phút)": 16.0, "Wiener Virality": 2.71, "NLI Contradict / Bác bỏ mạnh trong 24 giờ đầu": "18.07% / 58.9%"},
        ]), width="stretch", hide_index=True)

        p_f3 = fig_dir / "early_misinfo_detection.png"
        if p_f3.exists():
            st.image(str(p_f3), width="stretch")

    with t3:
        p_f4 = fig_dir / "shap_global_resolved_vs_true.png"
        p_f5 = fig_dir / "shap_local_cases_stage2.png"
        if p_f4.exists():
            st.image(str(p_f4), width="stretch")
        if p_f5.exists():
            st.image(str(p_f5), width="stretch")

    with t4:
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            st.markdown('<div class="section-title">Phân bố PHEME v5 (5,447 luồng)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([
                {"Sự kiện": "Charlie Hebdo", "Tổng": 2002, "Non-rumour": 1555, "True": 186, "Unverified": 147, "False": 114},
                {"Sự kiện": "Sydney Siege", "Tổng": 1173, "Non-rumour": 673, "True": 364, "Unverified": 52, "False": 84},
                {"Sự kiện": "Ferguson", "Tổng": 1010, "Non-rumour": 753, "True": 10, "Unverified": 241, "False": 6},
                {"Sự kiện": "Ottawa Shooting", "Tổng": 857, "Non-rumour": 400, "True": 318, "Unverified": 69, "False": 70},
                {"Sự kiện": "Germanwings", "Tổng": 405, "Non-rumour": 203, "True": 85, "Unverified": 31, "False": 86},
                {"Sự kiện": "Tổng", "Tổng": 5447, "Non-rumour": 3584, "True": 963, "Unverified": 540, "False": 360},
            ]), width="stretch", hide_index=True)
        with c_d2:
            st.markdown('<div class="section-title">Chi phí huấn luyện (1 × Tesla T4 15 GB)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([
                {"Mô hình": "UC-TTT Full (12-d)", "5 Folds": "38.2 phút", "VRAM": "~2.1 GB"},
                {"Mô hình": "DeBERTa-v3-NLI (98,929 cặp)", "5 Folds": "~6 phút (1 lần)", "VRAM": "~4.5 GB"},
                {"Mô hình": "CF-TwRoBERTa + SNA / DEAR-GRL", "5 Folds": "~33 phút (FP16)", "VRAM": "~5.8 GB"},
            ]), width="stretch", hide_index=True)

        st.markdown('<div class="section-title">Tầng 1 · Rumour Detection (5-Fold LOEO)</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([
            {"Mô hình": "Tabular XGBoost", "Đầu vào": "36 đặc trưng bảng", "Mean F1 (±std)": "50.74% (±5.10%)", "Pool Acc / F1": "62.11% / 53.89%"},
            {"Mô hình": "Propagation RF", "Đầu vào": "8 đặc trưng topo", "Mean F1 (±std)": "53.46% (±4.61%)", "Pool Acc / F1": "59.32% / 56.40%"},
            {"Mô hình": "TF-IDF + LR", "Đầu vào": "5,000 TF-IDF bài gốc", "Mean F1 (±std)": "67.60% (±5.55%)", "Pool Acc / F1": "75.53% / 70.87%"},
            {"Mô hình": "TTT Baseline (Wu 2025)", "Đầu vào": "BERT + Cây + Bi-GRU", "Mean F1 (±std)": "67.40% (±4.78%)", "Pool Acc / F1": "73.21% / 69.78%"},
            {"Mô hình": "UC-TTT Full (12-d)", "Đầu vào": "TTT + 12-d User Gated", "Mean F1 (±std)": "69.65% (±4.00%)", "Pool Acc / F1": "75.18% / 71.95%"},
        ]), width="stretch", hide_index=True)


def main():
    render_topbar()

    if not (ROOT / "data/processed/pheme_processed.pkl").exists():
        st.error("Chưa có dữ liệu. Tải PHEME rồi chạy `python experiments/preprocess_pheme.py` (xem README, mục 2).")
        return

    # Sidebar gọn, không chữ thừa
    with st.sidebar:
        st.markdown("#### Điều hướng")
        modes = ["Truy vết tin đã kiểm chứng", "Khám phá PHEME v5"]
        if SHOW_OLD_PAGES:
            modes += ["Phân tích luồng tin", "Kết quả thực nghiệm"]
        app_mode = st.radio("Chế độ", modes, label_visibility="collapsed")
        st.divider()
        st.markdown(
            "<div class='muted'>"
            "<b>Tập dữ liệu:</b> PHEME v5 (5,447 luồng)<br>"
            "<b>Misinformation:</b> 360 False (6.6%)<br>"
            "<b>Phản hồi:</b> 97,410"
            "</div>",
            unsafe_allow_html=True,
        )

    if app_mode == "Truy vết tin đã kiểm chứng":
        render_tracing_view()
        return

    with st.spinner("Đang tải dữ liệu và trọng số mô hình..."):
        try:
            engine = get_engine()
        except FileNotFoundError as e:
            st.error(f"{e}. {NEEDS_MODELS}")
            return

    if app_mode == "Kết quả thực nghiệm":
        render_benchmark_view(engine)
        return

    selected_thread = None
    active_fold = 4
    active_preset = None
    is_stage1_showcase = False

    # =========================================================================
    # CHẾ ĐỘ 1: PHÂN TÍCH LUỒNG TIN (5 CA TẦNG 2 + 5 CA TẦNG 1)
    # =========================================================================
    if app_mode == "Phân tích luồng tin":
        case_group = st.radio(
            "Nhóm ca kiểm chứng",
            ["Tầng 2 · Misinformation", "Tầng 1 · Rumour (UC-TTT)"],
            horizontal=True,
            key="case_group_radio",
            label_visibility="collapsed",
        )
        is_stage1_showcase = case_group.startswith("Tầng 1")
        active_cases = STAGE1_PRESET_CASES if is_stage1_showcase else MISINFO_PRESET_CASES
        state_key = "selected_s1_case_idx" if is_stage1_showcase else "selected_s2_case_idx"

        if state_key not in st.session_state:
            st.session_state[state_key] = 0

        def _on_case_click(sk: str, target_idx: int):
            st.session_state[sk] = target_idx
            chosen_p = active_cases[target_idx]
            st.session_state["stage2_proto_pref"] = "loeo" if chosen_p.get("default_protocol") == "loeo" else "cv5"
            st.session_state.pop("stage2_protocol_radio", None)

        cols = st.columns(len(active_cases))
        for idx, (col, p_item) in enumerate(zip(cols, active_cases)):
            with col:
                is_active = (st.session_state[state_key] == idx)
                st.button(
                    p_item["btn_label"],
                    key=f"{state_key}_btn_{idx}",
                    type="primary" if is_active else "secondary",
                    on_click=_on_case_click,
                    args=(state_key, idx),
                    width="stretch",
                )

        active_preset = active_cases[st.session_state[state_key]]
        selected_thread = engine.threads_by_id.get(active_preset["thread_id"])
        active_fold = active_preset["fold"]
        st.markdown(f"<div class='case-note'><b>{active_preset['title']}</b> — {active_preset['summary']}</div>", unsafe_allow_html=True)

    # =========================================================================
    # CHẾ ĐỘ 2: KHÁM PHÁ TOÀN BỘ 5,447 LUỒNG PHEME v5
    # =========================================================================
    else:
        with st.sidebar:
            st.divider()
            st.markdown("#### Bộ lọc luồng")
            events = engine.get_events()
            event_name = st.selectbox(
                "Sự kiện",
                events,
                index=4,
                format_func=lambda e: EVENT_DISPLAY.get(e, e),
            )
            active_fold = EVENT_FOLD_MAP[event_name]
            threads_in_event = engine.get_threads_for_event(event_name, min_replies=1)

            filter_label = st.selectbox(
                "Nhãn Veracity",
                ["False (Misinformation)", "Tất cả", "True Rumour", "Unverified", "Non-rumour"],
                index=0,
            )
            if filter_label == "False (Misinformation)":
                threads_in_event = [th for th in threads_in_event if extract_four_class_label(th) == 1]
            elif filter_label == "True Rumour":
                threads_in_event = [th for th in threads_in_event if extract_four_class_label(th) == 2]
            elif filter_label == "Unverified":
                threads_in_event = [th for th in threads_in_event if extract_four_class_label(th) == 3]
            elif filter_label == "Non-rumour":
                threads_in_event = [th for th in threads_in_event if th["label"] == 0]

            st.caption(f"{len(threads_in_event)} luồng phù hợp")
            thread_options = [
                f"@{(th['source_tweet'].get('raw_user') or th['source_tweet'].get('user') or {}).get('screen_name', 'user')} · {th['thread_id']} ({len(th['reactions'])} replies)"
                for th in threads_in_event
            ]
            if threads_in_event:
                th_idx = st.selectbox("Chọn luồng", range(len(threads_in_event)), format_func=lambda i: thread_options[i])
                selected_thread = threads_in_event[th_idx]

    if selected_thread is None:
        st.info("Không có luồng nào phù hợp với bộ lọc.")
        return

    with st.spinner("Đang phân tích luồng..."):
        try:
            results = engine.predict_thread(selected_thread, fold_idx=active_fold)
        except FileNotFoundError as e:
            st.error(f"{e}. {NEEDS_MODELS}")
            return

    ms2 = results.get("misinformation_stage2", {})
    gt_misinfo = ms2.get("is_misinformation_gt", False)
    telem = ms2.get("spread_telemetry", {})
    src = results["source_tweet"]

    # =========================================================================
    # THẺ LUỒNG NGUỒN (GỌN NHƯ GIAO DIỆN PHÂN TÍCH MẠNG XÃ HỘI THẬT)
    # =========================================================================
    gt_txt, gt_col, gt_bg = _veracity_badge_style(ms2.get("ground_truth_4class", 0))
    ev_name = EVENT_DISPLAY.get(results["event"], results["event"])
    initials = (src["screen_name"][:1] or "U").upper()
    ver_html = '<span class="pill" style="color:#38bdf8; background:rgba(56,189,248,0.14); margin-left:6px;">Verified</span>' if src["verified"] else ""
    safe_text = html.escape(src["text"])
    safe_name = html.escape(str(src["author_name"]))
    safe_handle = html.escape(str(src["screen_name"]))

    st.markdown(f"""
    <div class="panel">
        <div class="tweet-head">
            <div class="tweet-author">
                <div class="avatar-dot">{initials}</div>
                <div>
                    <div><b>{safe_name}</b> <span class="muted">@{safe_handle}</span>{ver_html}</div>
                    <div class="muted">{ev_name} · {src['created_at']} · ID {results['thread_id']}</div>
                </div>
            </div>
            <span class="pill" style="color:{gt_col}; background:{gt_bg}; border:1px solid {gt_col}44;">Nhãn thật: {gt_txt}</span>
        </div>
        <div class="tweet-body">“{safe_text}”</div>
        <div class="stat-strip">
            <span><b>Followers:</b> {src['followers_count']:,}</span>
            <span><b>Following:</b> {src['friends_count']:,}</span>
            <span><b>Phản hồi:</b> {results['num_reactions']}</span>
            <span><b>Độ sâu cây:</b> {telem.get('max_depth', 0)}</span>
            <span><b>Wiener Virality:</b> {telem.get('structural_virality', 0.0):.2f}</span>
            <span><b>Med Δt:</b> {telem.get('median_reply_min', 0.0):.1f} phút</span>
            <span><b>Deny:</b> {telem.get('deny_pct', 0.0):.1f}%</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =========================================================================
    # ĐÁNH GIÁ TẦNG 2 — MISINFORMATION DETECTION
    # =========================================================================
    head_l, head_r = st.columns([1.2, 1])
    with head_l:
        st.markdown('<div class="section-title">Phát hiện Thông tin Sai lệch (Tầng 2)</div>', unsafe_allow_html=True)
        st.caption("Mô hình đối chứng CF: điểm CV5 cao một phần vì gặp lại câu chuyện đã học.")
    with head_r:
        stage2_proto_options = []
        if ms2.get("cv5_available"):
            stage2_proto_options.append("5-Fold CV · Trong sự kiện")
        if ms2.get("loeo_available"):
            stage2_proto_options.append("5-Fold LOEO · Sự kiện mới (DEAR-GRL)")
        pref = st.session_state.get("stage2_proto_pref", "loeo")
        default_idx = 1 if (pref == "loeo" and len(stage2_proto_options) > 1) else 0
        selected_s2_proto = st.radio(
            "Giao thức",
            stage2_proto_options,
            index=default_idx,
            horizontal=True,
            key="stage2_protocol_radio",
            label_visibility="collapsed",
        )
    use_cv5_view = selected_s2_proto.startswith("5-Fold CV")

    base_p = ms2.get("cv5_ttt") if use_cv5_view else ms2.get("ttt")
    prop_p = ms2.get("cv5_ucttt") if use_cv5_view else ms2.get("ucttt")

    c_m1, c_m2 = st.columns(2)
    with c_m1:
        if base_p:
            render_stage2_card(
                "MT-TTT Baseline",
                "Frozen BERT · Không User Credibility · Không NLI",
                base_p, "#64748b", gt_misinfo, "CV5" if use_cv5_view else "LOEO",
            )
    with c_m2:
        if prop_p:
            prop_title = "CF-Twitter-RoBERTa + SNA + NLI" if use_cv5_view else "CF-Twitter-RoBERTa + SNA + NLI + DEAR-GRL"
            prop_sub = (
                "End-to-End · Top-5 Bằng chứng NLI · 48-d SNA"
                if use_cv5_view
                else "End-to-End · Top-5 NLI · 48-d SNA · GRL λ = 0.15"
            )
            render_stage2_card(
                prop_title, prop_sub, prop_p, "#2563eb", gt_misinfo, "CV5" if use_cv5_view else "LOEO",
            )

    # =========================================================================
    # BẰNG CHỨNG CỘNG ĐỒNG (NLI) & ĐÓNG GÓP ĐẶC TRƯNG (TREESHAP)
    # =========================================================================
    col_deb, col_shap = st.columns([1, 1.15])

    with col_deb:
        st.markdown('<div class="section-title">Bằng chứng bác bỏ hàng đầu (DeBERTa-NLI)</div>', unsafe_allow_html=True)
        top_debunks = ms2.get("top_debunking_replies", [])
        if top_debunks:
            for rank_i, rep in enumerate(top_debunks, 1):
                c_pct = rep["p_contradict"] * 100.0
                c_col = "#ef4444" if c_pct >= 60 else ("#f59e0b" if c_pct >= 35 else "#64748b")
                v_dot = ' · <span style="color:#38bdf8;">Verified</span>' if rep["verified"] else ""
                r_txt = html.escape(rep["text"])
                r_usr = html.escape(rep["screen_name"])
                st.markdown(f"""
                <div class="reply-item" style="border-left-color:{c_col};">
                    <div class="reply-meta">
                        <span><b>#{rank_i} @{r_usr}</b>{v_dot} <span class="muted">· {rep['followers_count']:,} fol · +{rep['delta_t_min']}p</span></span>
                        <span><b style="color:{c_col};">Contradict {c_pct:.1f}%</b> <span class="muted">· score {rep['debunk_score']:.1f}</span></span>
                    </div>
                    <div>{r_txt}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("Không có phản hồi để đối chiếu.")

    with col_shap:
        st.markdown('<div class="section-title">Phân tích đặc trưng (Exact TreeSHAP · 48-d SNA + NLI)</div>', unsafe_allow_html=True)
        local_shap = engine.explain_thread_local_shap(selected_thread, top_k=8)
        if local_shap and local_shap.get("top_factors"):
            df_shap = pd.DataFrame([
                {
                    "Đặc trưng": f"{f['display_name']} ({f['feature_value']:.2f})",
                    "SHAP": float(f["shap_value"]),
                    "Hướng": "+ False (Misinfo)" if f["shap_value"] >= 0 else "− True Rumour",
                    "Abs": abs(float(f["shap_value"])),
                }
                for f in local_shap["top_factors"]
            ])
            src_mode = "OOF CV5" if local_shap.get("source_type") == "oof_kaggle_cv5" else "Live LOEO"
            st.caption(
                f"Nhánh 48-d SNA + NLI ({src_mode}): Base {local_shap['base_prob']*100:.1f}% → P(False|R) {local_shap['oof_prob']*100:.1f}%"
            )
            shap_bars = (
                alt.Chart(df_shap)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("SHAP:Q", title="TreeSHAP (log-odds)"),
                    y=alt.Y(
                        "Đặc trưng:N",
                        sort=alt.EncodingSortField(field="Abs", order="descending"),
                        title=None,
                        axis=alt.Axis(labelLimit=260),
                    ),
                    color=alt.Color(
                        "Hướng:N",
                        scale=alt.Scale(
                            domain=["+ False (Misinfo)", "− True Rumour"],
                            range=["#ef4444", "#3b82f6"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Đặc trưng", alt.Tooltip("SHAP:Q", format="+.3f"), "Hướng"],
                )
                .properties(height=250)
            )
            zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="x:Q")
            st.altair_chart(shap_bars + zero_rule, width="stretch")

    # =========================================================================
    # CHI TIẾT BỔ SUNG (CÂY PHẢN HỒI & GIAI ĐOẠN 1 UC-TTT)
    # =========================================================================
    with st.expander("Cây phản hồi & Thống kê lan truyền PHEME v5"):
        t_rep, t_spr = st.tabs(["Danh sách phản hồi", "So sánh chuẩn lan truyền PHEME v5"])
        with t_rep:
            reactions = selected_thread.get("reactions", [])
            if reactions:
                st.dataframe(pd.DataFrame([
                    {
                        "Thời điểm": r.get("created_at", ""),
                        "Tài khoản": f"@{(r.get('raw_user') or r.get('user') or {}).get('screen_name', 'user')}",
                        "Verified": "✓" if (r.get("raw_user") or r.get("user") or {}).get("verified") else "",
                        "Followers": (r.get("raw_user") or r.get("user") or {}).get("followers_count", 0),
                        "Nội dung": r.get("text", ""),
                    }
                    for r in reactions[:20]
                ]), width="stretch", hide_index=True)
            else:
                st.caption("Không có phản hồi.")
        with t_spr:
            spread_bench = ms2.get("spread_benchmark")
            if spread_bench and "spread_metrics" in spread_bench:
                st.dataframe(pd.DataFrame([
                    {
                        "Nhóm": k_name,
                        "Luồng": m["count"],
                        "Med phản hồi": m["median_reactions"],
                        "Độ sâu TB": m["mean_max_depth"],
                        "Med Δt (phút)": m["median_reply_min"],
                        "Verified (%)": f"{m['source_verified_pct']:.1f}%",
                        "Deny (%)": f"{m['reaction_deny_pct']:.2f}%",
                        "Query (%)": f"{m['reaction_query_pct']:.2f}%",
                    }
                    for k_name, m in spread_bench["spread_metrics"].items()
                ]), width="stretch", hide_index=True)

    with st.expander("Giai đoạn 1 · Sàng lọc Tin đồn (UC-TTT 12-d vs TTT Baseline · 55 Checkpoints)", expanded=is_stage1_showcase):
        t_h2h, t_gate, t_tl, t_abl = st.tabs([
            "TTT vs UC-TTT",
            "Gated Attention & 12 User Features",
            "Diễn biến theo thời gian",
            "Ablation 11 cấu hình",
        ])

        with t_h2h:
            c_ttt, c_uc = st.columns(2)
            for col_w, hdr, sub, pred_d, border_c in [
                (c_ttt, "TTT Baseline (Wu et al. 2025)", "BERT 768-d · Cây lan truyền · Bi-GRU", results["ttt_prediction"], "#64748b"),
                (c_uc, "UC-TTT Full (Gated 12-d)", "TTT + 12 User Credibility · LOEO 75.18% Acc", results["ucttt_prediction"], "#2563eb"),
            ]:
                with col_w:
                    lbl_c = "#ef4444" if pred_d["label"] == 1 else "#10b981"
                    lbl_bg = "rgba(239,68,68,0.15)" if pred_d["label"] == 1 else "rgba(16,185,129,0.15)"
                    ok_s = '<span style="color:#10b981; font-weight:600;">Đúng nhãn</span>' if pred_d["is_correct"] else '<span style="color:#ef4444; font-weight:600;">Sai nhãn</span>'
                    st.markdown(f"""
                    <div class="panel" style="border-top: 3px solid {border_c};">
                        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                            <div>
                                <div style="font-weight:700; font-size:14.5px;">{hdr}</div>
                                <div class="muted">{sub}</div>
                            </div>
                            <span class="pill" style="color:{lbl_c}; background:{lbl_bg};">{'Rumour' if pred_d['label']==1 else 'Non-rumour'}</span>
                        </div>
                        <div class="bar-row" style="margin-top:12px;">
                            <div class="bar-top"><span>P(Rumour)</span><b>{pred_d['prob_rumour']*100:.1f}%</b></div>
                            <div class="bar-track"><div style="background:#ef4444; width:{pred_d['prob_rumour']*100}%; height:100%;"></div></div>
                        </div>
                        <div class="bar-row">
                            <div class="bar-top"><span>P(Non-rumour)</span><b>{pred_d['prob_non_rumour']*100:.1f}%</b></div>
                            <div class="bar-track"><div style="background:#10b981; width:{pred_d['prob_non_rumour']*100}%; height:100%;"></div></div>
                        </div>
                        <div style="margin-top:8px; font-size:12.2px;">{ok_s}</div>
                    </div>
                    """, unsafe_allow_html=True)

            if st.button("Chạy đối chiếu 11 checkpoint thật trên luồng này", key="btn_run_all_11"):
                with st.spinner("Đang suy luận 11 checkpoints..."):
                    all_11 = engine.predict_all_models_for_thread(selected_thread, fold_idx=active_fold)
                st.dataframe(pd.DataFrame([
                    {
                        "Cấu hình": item["display_name"],
                        "Dự đoán": "Rumour" if item["label"] == 1 else "Non-rumour",
                        "P(Rumour)": f"{item['prob_rumour']*100:.1f}%",
                        "Kết quả": "Đúng" if item["is_correct"] else ("Sai" if item["is_correct"] is False else "—"),
                        "Checkpoint": item["checkpoint_path"],
                    }
                    for item in all_11
                ]), width="stretch", hide_index=True)

        with t_gate:
            interp = results["interpretability"]
            g1, g2 = st.columns([1, 1.35])
            with g1:
                st.metric("Trọng số User (Tác giả gốc)", f"{interp['user_weight_pct']:.1f}%", f"Text {interp['text_weight_pct']:.1f}%")
                st.metric("Trung bình toàn cây", f"{interp.get('user_weight_tree_pct', interp['user_weight_pct']):.1f}% User", f"{interp.get('text_weight_tree_pct', interp['text_weight_pct']):.1f}% Text")
            with g2:
                src_raw_u = selected_thread.get("source_tweet", {}).get("raw_user", selected_thread.get("source_tweet", {}).get("user", {}))
                favs = src_raw_u.get("favourites_count", 0) or 0
                lists = src_raw_u.get("listed_count", 0) or 0
                is_def = src_raw_u.get("default_profile_image", False)
                t_dt = parse_twitter_datetime(selected_thread.get("source_tweet", {}).get("created_at", ""))
                u_dt = parse_twitter_datetime(src_raw_u.get("created_at", ""))
                if t_dt and u_dt:
                    if (t_dt.tzinfo is None) != (u_dt.tzinfo is None):
                        t_dt, u_dt = t_dt.replace(tzinfo=None), u_dt.replace(tzinfo=None)
                    age_days = max(0.0, (t_dt - u_dt).total_seconds() / 86400.0) if t_dt >= u_dt else 0.0
                else:
                    age_days = 0.0
                st_rate = src["statuses_count"] / (age_days + 1.0)
                fav_rate = favs / (src["statuses_count"] + 1.0)
                st.dataframe(pd.DataFrame([
                    {"Nhóm": "Profile", "Đặc trưng": "is_verified", "Giá trị": "1" if src["verified"] else "0"},
                    {"Nhóm": "Profile", "Đặc trưng": "default_avatar", "Giá trị": "1" if is_def else "0"},
                    {"Nhóm": "Profile", "Đặc trưng": "has_description", "Giá trị": "1" if src["description"] else "0"},
                    {"Nhóm": "Profile", "Đặc trưng": "account_age (log)", "Giá trị": f"{int(age_days):,}d ({math.log1p(age_days):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "followers (log)", "Giá trị": f"{src['followers_count']:,} ({math.log1p(src['followers_count']):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "friends (log)", "Giá trị": f"{src['friends_count']:,} ({math.log1p(src['friends_count']):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "statuses (log)", "Giá trị": f"{src['statuses_count']:,} ({math.log1p(src['statuses_count']):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "favourites (log)", "Giá trị": f"{favs:,} ({math.log1p(favs):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "listed (log)", "Giá trị": f"{lists:,} ({math.log1p(lists):.2f})"},
                    {"Nhóm": "Ratios", "Đặc trưng": "reputation_ratio", "Giá trị": f"{src['reputation_ratio']:.2f}"},
                    {"Nhóm": "Ratios", "Đặc trưng": "activity_rate", "Giá trị": f"{st_rate:.2f}/ngày"},
                    {"Nhóm": "Ratios", "Đặc trưng": "engagement_ratio", "Giá trị": f"{fav_rate:.2f}"},
                ]), width="stretch", hide_index=True)

        with t_tl:
            tl_ttt, tl_uc = results["timeline"]["ttt"], results["timeline"]["ucttt"]
            rows_tl = []
            for i in range(len(tl_uc)):
                lbl = tl_uc[i]["elapsed_label"]
                rows_tl.append({"Mốc": lbl, "Mô hình": "UC-TTT (12-d)", "P(Rumour) %": tl_uc[i]["prob_rumour"] * 100.0, "Bài": tl_uc[i]["cum_posts"]})
                rows_tl.append({"Mốc": lbl, "Mô hình": "TTT Baseline", "P(Rumour) %": tl_ttt[i]["prob_rumour"] * 100.0, "Bài": tl_uc[i]["cum_posts"]})
            line_c = alt.Chart(pd.DataFrame(rows_tl)).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X("Mốc:N", sort=None, title="Thời điểm tích lũy"),
                y=alt.Y("P(Rumour) %:Q", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Mô hình:N", scale=alt.Scale(domain=["UC-TTT (12-d)", "TTT Baseline"], range=["#2563eb", "#94a3b8"])),
                tooltip=["Mốc", "Mô hình", alt.Tooltip("P(Rumour) %:Q", format=".1f"), "Bài"],
            ).properties(height=250)
            rule_c = alt.Chart(pd.DataFrame([{"y": 50}])).mark_rule(color="#ef4444", strokeDash=[5, 4]).encode(y="y:Q")
            st.altair_chart(line_c + rule_c, width="stretch")

        with t_abl:
            abl_data = engine.get_ablation_benchmark_data()["models"]
            st.dataframe(pd.DataFrame([
                {
                    "Cấu hình": m["name"],
                    "Chiều": m["features_count"],
                    "Mean Acc": f"{m['accuracy']:.2f}%",
                    "Mean F1 (±std)": f"{m['mean_f1']:.2f}% ± {m['f1_std']:.2f}%",
                    "Δ F1": m["delta_f1"],
                    "Pool F1": f"{m['pooled_f1']:.2f}%",
                }
                for m in abl_data
            ]), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
