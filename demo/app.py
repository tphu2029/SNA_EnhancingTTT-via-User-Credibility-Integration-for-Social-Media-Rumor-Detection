"""Dashboard Tương tác Level 3 — Nhóm 6 (G06-B.1): Detecting the Spread of Misinformation in Social Networks.

Đồng bộ 100% cấu trúc, ca chứng thực và số liệu với Báo cáo Final (10 trang):
  - Trọng tâm Tầng 2 (Misinformation Detection): CF-Twitter-RoBERTa + 48-d SNA + DeBERTa-v3-NLI + DEAR-GRL (λ=0.15)
  - 5 Ca Chứng Thực Báo Cáo (Bảng 6, Hình 5, DEAR-GRL LOEO & Đối chứng True Rumour)
  - Giải thích Kép: Top-3 Bằng chứng Cộng đồng Bác bỏ (NLI × Uy tín) + Biểu đồ Local Exact TreeSHAP (48-d SNA + NLI)
  - Toàn bộ Bảng & Biểu đồ đối chuẩn trong Báo cáo Final (Bảng 2, 3, 4a, 4b, 4c, 5, 7, Hình 2–5)
  - Nền tảng Tầng 1: UC-TTT Full (12-d) vs TTT Baseline + 55 Checkpoints thật (9 biến thể Ablation LOEO)
"""
import math
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.inference_engine import EVENT_FOLD_MAP, RumorDetectionDemoEngine
from demo.preset_cases import MISINFO_PRESET_CASES, STAGE1_PRESET_CASES
from demo.utils import parse_twitter_datetime
from src.data.veracity_labels import extract_four_class_label

st.set_page_config(
    page_title="G06-B.1 — Phát Hiện Sự Lan Truyền Thông Tin Sai Lệch (Misinformation Detection)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS đồng bộ Dark Mode / Light Mode + bảng màu chuyên nghiệp khớp Báo cáo Final
st.markdown("""
<style>
    .main-header {
        background-color: var(--secondary-background-color, #1e293b);
        padding: 20px 24px;
        border-radius: 12px;
        color: var(--text-color, #f8fafc);
        margin-bottom: 18px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 5px solid #2563eb;
    }
    .main-header h1 {
        font-size: 23px;
        margin: 0;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--text-color, #f8fafc);
    }
    .main-header p {
        color: var(--text-color, #cbd5e1);
        opacity: 0.88;
        font-size: 13.8px;
        margin-top: 6px;
        margin-bottom: 0;
        max-width: 1020px;
        line-height: 1.5;
    }
    .badge-bar {
        display: flex;
        gap: 8px;
        margin-top: 12px;
        flex-wrap: wrap;
    }
    .badge-pill {
        background-color: rgba(148, 163, 184, 0.14);
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
        color: var(--text-color, #e2e8f0);
        border: 1px solid rgba(148, 163, 184, 0.30);
    }
    .ui-card {
        background-color: var(--secondary-background-color, #1e293b);
        color: var(--text-color, #f8fafc);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 15px 17px;
        margin-bottom: 14px;
    }
    .ui-card-title {
        margin: 0 0 9px 0;
        color: #60a5fa;
        font-size: 15px;
        font-weight: 700;
    }
    .ui-subbox {
        background-color: rgba(148, 163, 184, 0.10);
        color: var(--text-color, #f1f5f9);
        padding: 11px 14px;
        border-radius: 8px;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .ui-claim-quote {
        font-size: 15px;
        font-style: italic;
        color: var(--text-color, #f8fafc);
        background-color: rgba(59, 130, 246, 0.08);
        padding: 13px 14px;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
        margin: 8px 0 11px 0;
    }
    .metric-callout {
        background-color: rgba(59, 130, 246, 0.10);
        color: var(--text-color, #f1f5f9);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-left: 4px solid #3b82f6;
        padding: 11px 13px;
        border-radius: 6px;
        margin-top: 10px;
        font-size: 13.2px;
        line-height: 1.48;
    }
    .stage-card {
        background-color: var(--secondary-background-color, #1e293b);
        color: var(--text-color, #f1f5f9);
        padding: 9px 12px;
        margin-bottom: 8px;
        border-radius: 6px;
        font-size: 13px;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .progress-track {
        background-color: rgba(148, 163, 184, 0.25);
        border-radius: 6px;
        height: 11px;
        width: 100%;
        margin-top: 4px;
        overflow: hidden;
    }
    .muted-note {
        color: var(--text-color, #94a3b8);
        opacity: 0.78;
        font-size: 12.4px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_engine():
    engine = RumorDetectionDemoEngine()
    engine.load_data()
    return engine


def render_header():
    torch_ver = torch.__version__.split("+")[0]
    st.markdown(f"""
    <div class="main-header">
        <div style="display: flex; gap: 8px; margin-bottom: 8px; flex-wrap: wrap;">
            <span class="badge-pill" style="color: #60a5fa;">NHÓM 6 (G06-B.1) • FINAL DASHBOARD LEVEL 3</span>
            <span class="badge-pill" style="color: #34d399;">PHEME v5: 5,447 LUỒNG • 360 FALSE / 963 TRUE / 540 UNVERIFIED</span>
            <span class="badge-pill" style="color: #f472b6;">GIẢI THÍCH KÉP: TOP-3 NLI DEBUNKING + EXACT TREESHAP</span>
        </div>
        <h1>Detecting the Spread of Misinformation in Social Networks</h1>
        <p>Hệ thống 2 giai đoạn đồng bộ với <b>Báo cáo Final (10 trang)</b>: kế thừa nền tảng sàng lọc tin đồn liên sự kiện ổn định nhất <b>UC-TTT</b> (75.18% Acc, ±4.00% std) sang trọng tâm <b>Giai đoạn 2 — CF-Twitter-RoBERTa + 48-d SNA + DeBERTa-v3-NLI + DEAR-GRL (λ=0.15)</b> kèm giải thích <b>Exact OOF TreeSHAP</b> (ρ = 0.876 xuyên sự kiện).</p>
        <div class="badge-bar">
            <span class="badge-pill" style="border-color: rgba(52,211,153,0.45);">CV5: 95.32% E2E Acc • 86.92% False/True • Lift@5% 10.74×</span>
            <span class="badge-pill" style="border-color: rgba(96,165,250,0.45);">LOEO DEAR-GRL: 0.7339 AUROC • Lift@5% 2.73× • Top-10% Rec 27.5%</span>
            <span class="badge-pill" style="border-color: rgba(251,191,36,0.45);">TreeSHAP 48-d: 39.5% User Cred + 36.0% NLI Debunk</span>
            <span class="badge-pill">PyTorch {torch_ver} • 55 Checkpoints + OOF Kaggle</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_stage2_card(title: str, subtitle: str, pred_obj: dict, accent: str, gt_misinfo: bool, proto_label: str = "CV5"):
    p_r = pred_obj.get("p_rumour", 0.0) * 100.0
    p_f = pred_obj["p_false_given_rumour"] * 100.0
    p_t = pred_obj["p_true_given_rumour"] * 100.0
    p_u = pred_obj["p_unverified_given_rumour"] * 100.0
    p_m = pred_obj["p_misinfo_joint"] * 100.0
    is_alert = bool(pred_obj["misinfo_pred"] == 1)
    alert_color = "#ef4444" if is_alert else "#34d399"
    alert_text = "CẢNH BÁO MISINFORMATION (SAI LỆCH)" if is_alert else "Không phải tin sai lệch"
    ok_misinfo = (is_alert == gt_misinfo)
    ok_html = (
        '<span style="color:#34d399; font-weight:700;">Chính xác (Khớp nhãn Misinformation thật)</span>'
        if ok_misinfo
        else '<span style="color:#f87171; font-weight:700;">Chưa khớp nhãn Misinformation thật</span>'
    )
    src_label = (
        "Checkpoint sống (.pt)"
        if pred_obj["source_type"] == "live_checkpoint"
        else f"Out-of-Fold {proto_label} thật (Kaggle)"
    )
    st.markdown(f"""
    <div class="ui-card" style="border-top: 4px solid {accent};">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
            <div>
                <div style="font-weight:700; font-size:15px; color:{accent};">{title}</div>
                <div class="muted-note">{subtitle}</div>
            </div>
            <span style="background:{alert_color}26; color:{alert_color}; padding:4px 12px; border-radius:16px; font-weight:700; font-size:12.5px;">
                {alert_text}
            </span>
        </div>
        <div class="ui-subbox" style="margin:11px 0; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <span><b>Xác suất Tin sai lệch toàn cục</b> <code>P(R) × P(False|R) = {p_r:.1f}% × {p_f:.1f}%</code>:</span>
            <span style="font-size:19px; font-weight:800; color:{alert_color};">{p_m:.1f}%</span>
        </div>
        <div style="margin:7px 0 9px 0; padding-bottom:7px; border-bottom:1px dashed rgba(148,163,184,0.25); font-size:13px;">
            <div style="display:flex; justify-content:space-between;"><span><b>Head 1 — P(Rumour)</b> (đồng bộ End-to-End):</span><b style="color:#a78bfa;">{p_r:.2f}%</b></div>
            <div class="progress-track"><div style="background:#a78bfa; width:{p_r}%; height:100%;"></div></div>
        </div>
        <div style="margin:7px 0; font-size:13px;">
            <div style="display:flex; justify-content:space-between;"><span>Head 2 — P(False / Misinformation | Rumour):</span><b style="color:#ef4444;">{p_f:.2f}%</b></div>
            <div class="progress-track"><div style="background:#ef4444; width:{p_f}%; height:100%;"></div></div>
        </div>
        <div style="margin:7px 0; font-size:13px;">
            <div style="display:flex; justify-content:space-between;"><span>Head 2 — P(True Rumour | Rumour):</span><b style="color:#38bdf8;">{p_t:.2f}%</b></div>
            <div class="progress-track"><div style="background:#38bdf8; width:{p_t}%; height:100%;"></div></div>
        </div>
        <div style="margin:7px 0; font-size:13px;">
            <div style="display:flex; justify-content:space-between;"><span>Head 2 — P(Unverified | Rumour):</span><b style="color:#f59e0b;">{p_u:.2f}%</b></div>
            <div class="progress-track"><div style="background:#f59e0b; width:{p_u}%; height:100%;"></div></div>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:9px; font-size:12.4px; flex-wrap:wrap; gap:6px;">
            <span>Kết luận 4 lớp: <b>{pred_obj['four_class_pred_name']}</b> &nbsp;|&nbsp; {ok_html}</span>
            <span class="muted-note">Ngưỡng val: {pred_obj['threshold']*100:.1f}% • {src_label}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_report_benchmark_overview(engine: RumorDetectionDemoEngine):
    """Chế độ 3: Bảng tổng quan 100% số liệu & biểu đồ khớp Báo cáo Final (Bảng 2, 3, 4a, 4b, 4c, 5, 7 & Hình 2–5)."""
    st.markdown("### Tổng Quan Thực Nghiệm Khớp 100% Báo Cáo Final (5,447 Luồng PHEME v5)")
    st.caption("Toàn bộ bảng số liệu và biểu đồ dưới đây khớp chính xác với Báo cáo Final (SNA-Group06-B.1-MisinformationDetection-Final.docx).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CV5 E2E Accuracy", "95.32%", "Top-5% Lift 10.74× (Rec 53.6%)")
    c2.metric("CV5 False vs True", "86.92% Acc", "Macro-F1 82.99% • AUROC 0.913")
    c3.metric("LOEO DEAR-GRL (λ=0.15)", "0.7339 AUROC", "Lift@5% 2.73× • Top-10% Rec 27.5%")
    c4.metric("TreeSHAP Stability", "ρ = 0.876", "39.5% Cred + 36.0% NLI (CV5↔LOEO)")

    t_s2, t_nli, t_shap, t_s1 = st.tabs([
        "Bảng 4a & 4b: CV5 & Tiến hóa LOEO DEAR-GRL",
        "Bảng 4c & 5: 7 Baseline NLI/SNA & Phát hiện sớm",
        "Hình 4 & 5: Exact OOF TreeSHAP (Global & Local)",
        "Bảng 2, 3 & 7: Dữ liệu PHEME, GĐ1 UC-TTT & Chi phí GPU",
    ])

    fig_dir = ROOT / "results" / "figures"

    with t_s2:
        st.markdown("#### Bảng 4a: Bài toán chính Misinformation Detection — Giám sát trong sự kiện (5-Fold Stratified CV)")
        st.dataframe(pd.DataFrame([
            {"Mô hình (5-Fold CV)": "MT-TTT Baseline (Frozen BERT)", "False vs True (Acc / F1)": "82.24% / 76.81%", "Unified 4-Lớp (Acc / F1)": "75.84% / 59.81%", "E2E Misinfo (Acc / AUROC / Lift@5%)": "92.53% / 0.852 / 8.01×"},
            {"Mô hình (5-Fold CV)": "MT-UC-TTT + NLI (Frozen BERT)", "False vs True (Acc / F1)": "81.86% / 76.69%", "Unified 4-Lớp (Acc / F1)": "76.26% / 60.82%", "E2E Misinfo (Acc / AUROC / Lift@5%)": "93.46% / 0.857 / 8.18×"},
            {"Mô hình (5-Fold CV)": "TF-IDF + LR (Lexical Thread)", "False vs True (Acc / F1)": "86.17% / 82.04%", "Unified 4-Lớp (Acc / F1)": "79.05% / 65.36%", "E2E Misinfo (Acc / AUROC / Lift@5%)": "94.69% / 0.941 / 10.18×"},
            {"Mô hình (5-Fold CV)": "CF-Twitter-RoBERTa + SNA + NLI (Đề xuất)", "False vs True (Acc / F1)": "86.92% / 82.99%", "Unified 4-Lớp (Acc / F1)": "81.46% / 70.16%", "E2E Misinfo (Acc / AUROC / Lift@5%)": "95.32% / 0.918 / 10.74× (Rec 53.6%)"},
        ]), width="stretch", hide_index=True)

        st.markdown("#### Bảng 4b: Tiến hóa Misinformation trên Sự kiện Hoàn toàn Mới (5-Fold LOEO: Nối cứng vs E2E vs DEAR-GRL)")
        st.dataframe(pd.DataFrame([
            {"Đời mô hình (5-Fold LOEO)": "v1: MT-TTT (Frozen BERT + Regex)", "False vs True (4-Ev / Pool)": "50.27% / 52.00%", "E2E AUROC / False-F1": "0.5504 / 8.30%", "Top-5% Lift / Top-10% Rec": "1.67× / 15.3%"},
            {"Đời mô hình (5-Fold LOEO)": "v2a: Nối cứng P(R) UC-TTT × SNA-LGBM+NLI", "False vs True (4-Ev / Pool)": "56.59% / 56.40%", "E2E AUROC / False-F1": "0.6670 / 16.70%", "Top-5% Lift / Top-10% Rec": "2.00× / 18.6%"},
            {"Đời mô hình (5-Fold LOEO)": "v2b: Nối cứng P(R) UC-TTT × CF Head 2", "False vs True (4-Ev / Pool)": "49.73% / 50.80%", "E2E AUROC / False-F1": "0.6248 / —", "Top-5% Lift / Top-10% Rec": "1.89× / —"},
            {"Đời mô hình (5-Fold LOEO)": "v3: CF-TwRoBERTa + SNA + NLI (E2E, λ=0)", "False vs True (4-Ev / Pool)": "49.73% / 50.80%", "E2E AUROC / False-F1": "0.7306 / 8.88%", "Top-5% Lift / Top-10% Rec": "2.23× / 21.4%"},
            {"Đời mô hình (5-Fold LOEO)": "v4a: + DEAR-GRL (λ=0.15 — Đỉnh LOEO)", "False vs True (4-Ev / Pool)": "50.20% / 52.02%", "E2E AUROC / False-F1": "0.7339 / 11.17%", "Top-5% Lift / Top-10% Rec": "2.73× / 27.5%"},
            {"Đời mô hình (5-Fold LOEO)": "v4b: + DEAR-GRL (λ=0.30 — Ép quá mạnh)", "False vs True (4-Ev / Pool)": "46.32% / 48.09%", "E2E AUROC / False-F1": "0.7240 / 8.40%", "Top-5% Lift / Top-10% Rec": "1.95× / 22.2%"},
        ]), width="stretch", hide_index=True)

        p_f2 = fig_dir / "misinformation_stage2_comparison.png"
        if p_f2.exists():
            st.image(str(p_f2), caption="Hình 2 (Báo cáo Final): (A) 4 mô hình Tầng 2 trên 5-Fold CV; (B) Tiến hóa liên sự kiện LOEO v1 → v2a → v3 → v4a DEAR-GRL.", width="stretch")

    with t_nli:
        st.markdown("#### Bảng 4c: Đối chuẩn 7 Baseline NLI & SNA trên PHEME v5 LOEO")
        st.dataframe(pd.DataFrame([
            {"Baseline Tầng 2 (5-Fold LOEO)": "Content-Only: TF-IDF + LR", "Task A 4-Ev F1": "47.12% (±3.06%)", "Task A Pool F1": "48.61%", "Task A AUROC": "0.4789", "Task B 3-Cl F1 (False-F1)": "32.20% (16.16%)"},
            {"Baseline Tầng 2 (5-Fold LOEO)": "Content-Only: Frozen BERT + LR", "Task A 4-Ev F1": "53.97% (±5.45%)", "Task A Pool F1": "53.66%", "Task A AUROC": "0.6036", "Task B 3-Cl F1 (False-F1)": "31.72% (23.10%)"},
            {"Baseline Tầng 2 (5-Fold LOEO)": "SNA-LightGBM (User + Topo, w/o NLI)", "Task A 4-Ev F1": "50.00% (±2.49%)", "Task A Pool F1": "51.13%", "Task A AUROC": "0.5113", "Task B 3-Cl F1 (False-F1)": "31.02% (19.71%)"},
            {"Baseline Tầng 2 (5-Fold LOEO)": "SNA-LightGBM (+ NLI + Cred-Weighted)", "Task A 4-Ev F1": "50.97% (±3.39%)", "Task A Pool F1": "52.17%", "Task A AUROC": "0.5275", "Task B 3-Cl F1 (False-F1)": "30.06% (20.46%)"},
            {"Baseline Tầng 2 (5-Fold LOEO)": "SNA-XGBoost (+ NLI + Cred-Weighted)", "Task A 4-Ev F1": "50.46% (±1.58%)", "Task A Pool F1": "51.41%", "Task A AUROC": "0.5304", "Task B 3-Cl F1 (False-F1)": "31.47% (22.45%)"},
            {"Baseline Tầng 2 (5-Fold LOEO)": "UC-TTT + DeBERTa-NLI (Deep Tree)", "Task A 4-Ev F1": "53.67% (±5.93%)", "Task A Pool F1": "53.51%", "Task A AUROC": "0.5535", "Task B 3-Cl F1 (False-F1)": "35.60% (26.30%)"},
            {"Baseline Tầng 2 (5-Fold LOEO)": "Hybrid (BERT + SNA-LGBM + NLI)", "Task A 4-Ev F1": "56.59% (±6.45%)", "Task A Pool F1": "56.40%", "Task A AUROC": "0.5899", "Task B 3-Cl F1 (False-F1)": "33.34% (22.42%)"},
        ]), width="stretch", hide_index=True)

        st.markdown("#### Bảng 5: Động lực Lan truyền (SNA) & Tín hiệu Bác bỏ trên 4 nhóm Veracity (5,447 luồng)")
        st.dataframe(pd.DataFrame([
            {"Nhóm nhãn PHEME v5": "Non-rumour", "Số luồng": 3584, "Med Δt (phút)": 29.3, "Structural Virality": 2.82, "NLI Contradict / Luồng bác bỏ mạnh": "19.45% / 59.5%"},
            {"Nhóm nhãn PHEME v5": "False (Misinformation)", "Số luồng": 360, "Med Δt (phút)": 15.5, "Structural Virality": 2.47, "NLI Contradict / Luồng bác bỏ mạnh": "16.84% / 58.1%"},
            {"Nhóm nhãn PHEME v5": "True Rumour", "Số luồng": 963, "Med Δt (phút)": 13.8, "Structural Virality": 2.45, "NLI Contradict / Luồng bác bỏ mạnh": "14.63% / 52.5%"},
            {"Nhóm nhãn PHEME v5": "Unverified Rumour", "Số luồng": 540, "Med Δt (phút)": 16.0, "Structural Virality": 2.71, "NLI Contradict / Luồng bác bỏ mạnh": "18.07% / 58.9%"},
        ]), width="stretch", hide_index=True)

        p_f3 = fig_dir / "early_misinfo_detection.png"
        if p_f3.exists():
            st.image(str(p_f3), caption="Hình 3 (Báo cáo Final): Phát hiện sớm Misinformation (15–120 phút) & Structural Virality.", width="stretch")

    with t_shap:
        p_f4 = fig_dir / "shap_global_resolved_vs_true.png"
        p_f5 = fig_dir / "shap_local_cases_stage2.png"
        if p_f4.exists():
            st.image(str(p_f4), caption="Hình 4 (Báo cáo Final): Exact OOF TreeSHAP toàn cục (N=1,307) — 4 nhóm SNA+NLI & độ ổn định Spearman ρ = 0.876 giữa CV5 và LOEO.", width="stretch")
        if p_f5.exists():
            st.image(str(p_f5), caption="Hình 5 (Báo cáo Final): Giải thích cục bộ Exact OOF TreeSHAP trên 3 ca Misinformation thật (@newscomauHQ, @Renzo_Soprano, @slone).", width="stretch")

    with t_s1:
        st.markdown("#### Bảng 2: Phân bố 5,447 luồng PHEME v5 theo 4 lớp Veracity (`min_reactions ≥ 1`)")
        st.dataframe(pd.DataFrame([
            {"Sự kiện": "Charlie Hebdo", "Tổng": 2002, "Non-rumour": 1555, "True": 186, "Unverified": 147, "False (Misinfo)": "114 (25.5% R)"},
            {"Sự kiện": "Sydney Siege", "Tổng": 1173, "Non-rumour": 673, "True": 364, "Unverified": 52, "False (Misinfo)": "84 (16.8% R)"},
            {"Sự kiện": "Ferguson*", "Tổng": 1010, "Non-rumour": 753, "True": 10, "Unverified": 241, "False (Misinfo)": "6 (2.3% R)*"},
            {"Sự kiện": "Ottawa Shooting", "Tổng": 857, "Non-rumour": 400, "True": 318, "Unverified": 69, "False (Misinfo)": "70 (15.3% R)"},
            {"Sự kiện": "Germanwings Crash", "Tổng": 405, "Non-rumour": 203, "True": 85, "Unverified": 31, "False (Misinfo)": "86 (42.6% R)"},
            {"Sự kiện": "Tổng PHEME v5", "Tổng": 5447, "Non-rumour": 3584, "True": 963, "Unverified": 540, "False (Misinfo)": "360 (6.6% tổng / 19.3% R)"},
        ]), width="stretch", hide_index=True)

        st.markdown("#### Bảng 3: Đối chuẩn Nền tảng Tầng 1 — Rumour Detection (5-Fold LOEO, 5,447 luồng)")
        st.dataframe(pd.DataFrame([
            {"Mô hình Tầng 1": "Tabular XGBoost", "Đầu vào chính": "36 đặc trưng bảng", "Mean LOEO F1 (±std)": "50.74% (± 5.10%)", "Pooled Acc / F1": "62.11% / 53.89%"},
            {"Mô hình Tầng 1": "Propagation RF", "Đầu vào chính": "8 đặc trưng topo & thời gian", "Mean LOEO F1 (±std)": "53.46% (± 4.61%)", "Pooled Acc / F1": "59.32% / 56.40%"},
            {"Mô hình Tầng 1": "TF-IDF + LR (Source-only)", "Đầu vào chính": "5,000 TF-IDF bài gốc", "Mean LOEO F1 (±std)": "67.60% (± 5.55%)", "Pooled Acc / F1": "75.53% / 70.87%"},
            {"Mô hình Tầng 1": "TTT Baseline Tái hiện [1]", "Đầu vào chính": "Frozen BERT + Cây + Bi-GRU", "Mean LOEO F1 (±std)": "67.40% (± 4.78%)", "Pooled Acc / F1": "73.21% / 69.78%"},
            {"Mô hình Tầng 1": "UC-TTT Full 12-d (Đề xuất GĐ1)", "Đầu vào chính": "TTT + 12-d User (Gated)", "Mean LOEO F1 (±std)": "69.65% (± 4.00%) [+2.25%]", "Pooled Acc / F1": "75.18% / 71.95%"},
        ]), width="stretch", hide_index=True)

        st.markdown("#### Bảng 7: Chi phí tài nguyên huấn luyện 5 folds trên 1 GPU Tesla T4 (15 GB VRAM)")
        st.dataframe(pd.DataFrame([
            {"Giai đoạn": "UC-TTT Full 12-d (GĐ1)", "Thời gian (5 folds)": "38.2 phút", "Peak VRAM": "~2.1 GB", "Vai trò": "Sàng lọc tin đồn LOEO ổn định nhất (75.18% Acc, ±4.00%)"},
            {"Giai đoạn": "DeBERTa-v3-NLI (98,929 cặp)", "Thời gian (5 folds)": "~6 phút (chạy 1 lần)", "Peak VRAM": "~4.5 GB", "Vai trò": "Sinh file cache ~9.9 MB tái sử dụng toàn bộ Tầng 2"},
            {"Giai đoạn": "CF-Twitter-RoBERTa + SNA / DEAR-GRL", "Thời gian (5 folds)": "~33 phút (FP16)", "Peak VRAM": "~5.8 GB", "Vai trò": "95.32% E2E Acc CV5 • 0.7339 AUROC & Lift 2.73× LOEO"},
        ]), width="stretch", hide_index=True)


def main():
    render_header()

    with st.spinner("Đang khởi tạo Inference Engine (55 Checkpoints UC-TTT + OOF Stage-2 + TreeSHAP)..."):
        try:
            engine = get_engine()
        except Exception as e:
            st.error(f"Lỗi khởi tạo hệ thống: {e}")
            return

    # =========================================================================
    # SIDEBAR ĐIỀU KHIỂN
    # =========================================================================
    st.sidebar.title("Bảng Điều Khiển")
    app_mode = st.sidebar.radio(
        "Chế độ hoạt động:",
        [
            "Ca chứng thực theo Báo cáo Final (Case Studies)",
            "Khám phá toàn bộ dữ liệu PHEME (5,447 luồng)",
            "Tổng quan Thực nghiệm Báo cáo Final (Bảng & Hình)",
        ],
    )
    st.sidebar.caption("Đồng bộ 100% Báo cáo Final: PHEME v5 (5,447 luồng, min_reactions ≥ 1, 360 Misinformation / 963 True / 540 Unverified / 3,584 Non-rumour).")
    if st.sidebar.button("Quét lại kết quả Tầng 2 & TreeSHAP", width="stretch"):
        engine.load_misinformation_artifacts(force_reload=True)
        st.rerun()

    if app_mode == "Tổng quan Thực nghiệm Báo cáo Final (Bảng & Hình)":
        render_report_benchmark_overview(engine)
        return

    selected_thread = None
    active_fold = 4
    active_preset = None
    is_stage1_showcase = False

    # =========================================================================
    # CHẾ ĐỘ 1: CA CHỨNG THỰC THEO BÁO CÁO FINAL (TẦNG 2 MẶC ĐỊNH + TẦNG 1 PHỤ)
    # =========================================================================
    if app_mode == "Ca chứng thực theo Báo cáo Final (Case Studies)":
        case_group = st.radio(
            "Bộ ca chứng thực:",
            [
                "Trọng tâm Báo cáo — Tầng 2: 5 Ca Misinformation & Đối chứng (Bảng 6, Hình 5 & LOEO DEAR-GRL)",
                "Nền tảng Giai đoạn 1 — 5 Ca Sàng lọc Tin đồn UC-TTT vs TTT Baseline (5 Sự kiện LOEO)",
            ],
            horizontal=True,
            key="case_group_radio",
        )
        is_stage1_showcase = case_group.startswith("Nền tảng Giai đoạn 1")
        active_cases = STAGE1_PRESET_CASES if is_stage1_showcase else MISINFO_PRESET_CASES
        state_key = "selected_s1_case_idx" if is_stage1_showcase else "selected_s2_case_idx"

        if state_key not in st.session_state:
            st.session_state[state_key] = 0

        def _on_case_click(sk: str, target_idx: int):
            st.session_state[sk] = target_idx
            chosen_p = active_cases[target_idx]
            # Tự động chuyển giao thức CV5/LOEO khớp với từng ca chứng thực trong báo cáo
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
        st.info(f"**{active_preset['title']}**\n\n**Kết quả đối chiếu:** {active_preset['category']}\n\n{active_preset['summary']}")

    # =========================================================================
    # CHẾ ĐỘ 2: KHÁM PHÁ TOÀN BỘ 5,447 LUỒNG PHEME v5
    # =========================================================================
    else:
        st.sidebar.subheader("Bộ lọc dữ liệu PHEME v5:")
        events = engine.get_events()
        event_name = st.sidebar.selectbox("Sự kiện (Event):", events, index=4)
        active_fold = EVENT_FOLD_MAP[event_name]

        threads_in_event = engine.get_threads_for_event(event_name, min_replies=1)
        st.sidebar.write(f"Tổng số luồng chuẩn (≥1 phản hồi): **{len(threads_in_event)}**")

        filter_label = st.sidebar.selectbox(
            "Lọc theo nhãn thực tế (PHEME 4-Class Veracity):",
            [
                "Chỉ Tin sai lệch — Misinformation (False)",
                "Tất cả",
                "Chỉ Tin đồn đúng sự thật (True Rumour)",
                "Chỉ Tin đồn chưa kiểm chứng (Unverified)",
                "Chỉ Tin đồn (Tất cả Rumour)",
                "Chỉ Tin xác thực (Non-rumour)",
            ],
            index=0,
        )
        if filter_label == "Chỉ Tin sai lệch — Misinformation (False)":
            threads_in_event = [th for th in threads_in_event if extract_four_class_label(th) == 1]
        elif filter_label == "Chỉ Tin đồn đúng sự thật (True Rumour)":
            threads_in_event = [th for th in threads_in_event if extract_four_class_label(th) == 2]
        elif filter_label == "Chỉ Tin đồn chưa kiểm chứng (Unverified)":
            threads_in_event = [th for th in threads_in_event if extract_four_class_label(th) == 3]
        elif filter_label == "Chỉ Tin đồn (Tất cả Rumour)":
            threads_in_event = [th for th in threads_in_event if th["label"] == 1]
        elif filter_label == "Chỉ Tin xác thực (Non-rumour)":
            threads_in_event = [th for th in threads_in_event if th["label"] == 0]
        st.sidebar.caption(f"Khớp bộ lọc hiện tại: **{len(threads_in_event)}** luồng")

        thread_options = [
            f"ID: {th['thread_id']} | @{(th['source_tweet'].get('raw_user') or th['source_tweet'].get('user') or {}).get('screen_name', 'user')} ({len(th['reactions'])} phản hồi)"
            for th in threads_in_event
        ]
        if threads_in_event:
            th_idx = st.sidebar.selectbox("Chọn bài đăng nguồn:", range(len(threads_in_event)), format_func=lambda i: thread_options[i])
            selected_thread = threads_in_event[th_idx]
        else:
            st.warning("Không có bài đăng nào thỏa mãn bộ lọc.")

    if selected_thread is None:
        st.info("Vui lòng chọn một luồng hội thoại PHEME để thực hiện suy luận.")
        return

    with st.spinner("Đang chạy suy luận Tầng 2 (Misinformation + NLI + TreeSHAP) & Tầng 1 (UC-TTT vs TTT)..."):
        results = engine.predict_thread(selected_thread, fold_idx=active_fold)

    ms2 = results.get("misinformation_stage2", {})
    gt_misinfo = ms2.get("is_misinformation_gt", False)
    gt_4name = ms2.get("ground_truth_4class_name", "Non-rumour")
    telem = ms2.get("spread_telemetry", {})

    st.markdown("---")

    # =========================================================================
    # MỤC 1: DỮ LIỆU ĐẦU VÀO (SOURCE CLAIM & CASCADE)
    # =========================================================================
    st.subheader("1. Dữ liệu đầu vào (Source Claim, Hồ sơ Tác giả & Cây Lan truyền PHEME v5)")
    src = results["source_tweet"]
    col_auth, col_claim = st.columns([1, 2])

    with col_auth:
        cred_color = "#10b981" if src["credibility_score"] > 65 else ("#f59e0b" if src["credibility_score"] > 40 else "#ef4444")
        ver_badge = '<span style="color:#60a5fa; font-weight:600;">(Verified)</span>' if src["verified"] else ""
        ver_status = '<span style="color:#34d399; font-weight:700;">Đã xác minh (Tick xanh)</span>' if src["verified"] else '<span class="muted-note">Chưa xác minh</span>'
        st.markdown(f"""
        <div class="ui-card">
            <div class="ui-card-title">Hồ sơ tác giả nguồn (Author Profile)</div>
            <p style="margin: 3px 0;"><b>Tên hiển thị:</b> {src['author_name']} {ver_badge}</p>
            <p style="margin: 3px 0;"><b>Handle:</b> @{src['screen_name']}</p>
            <p style="margin: 3px 0;"><b>Trạng thái:</b> {ver_status}</p>
            <p style="margin: 3px 0;"><b>Followers:</b> {src['followers_count']:,} &nbsp;|&nbsp; <b>Following:</b> {src['friends_count']:,}</p>
            <p style="margin: 3px 0;"><b>Tỷ số Followers/Following:</b> {src['reputation_ratio']:.2f} &nbsp;|&nbsp; <b>Tweets:</b> {src['statuses_count']:,}</p>
            <div style="margin-top: 9px;">
                <span style="font-size: 12.8px; font-weight: 600;">Điểm uy tín tham chiếu (UI Score): {src['credibility_score']}/100</span>
                <div class="progress-track">
                    <div style="background-color: {cred_color}; width: {src['credibility_score']}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_claim:
        gt_col = "#f87171" if results["ground_truth"] == 1 else "#34d399"
        ver_gt_col = (
            "#ef4444" if ms2.get("ground_truth_4class") == 1
            else ("#38bdf8" if ms2.get("ground_truth_4class") == 2
                  else ("#f59e0b" if ms2.get("ground_truth_4class") == 3 else "#34d399"))
        )
        ver_pill_bg = f"{ver_gt_col}24"
        st.markdown(f"""
        <div class="ui-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div class="ui-card-title" style="margin:0;">Nội dung bài đăng gốc (Source Claim • ID: {results['thread_id']})</div>
                <span style="background:{ver_pill_bg}; color:{ver_gt_col}; border:1px solid {ver_gt_col}66; padding:3px 11px; border-radius:14px; font-weight:700; font-size:12.5px;">
                    Nhãn Veracity thật: {gt_4name}
                </span>
            </div>
            <div class="ui-claim-quote">"{src['text']}"</div>
            <div style="display: flex; gap: 18px; font-size: 13px; flex-wrap: wrap; margin-bottom: 9px;">
                <span><b>Sự kiện:</b> {results['event']}</span>
                <span><b>Thời điểm:</b> {src['created_at']}</span>
                <span><b>Tầng 1 (Rumour):</b> <b style="color: {gt_col};">{results['ground_truth_name']}</b></span>
            </div>
            <div class="ui-subbox" style="display: flex; gap: 20px; font-size: 12.8px; flex-wrap: wrap;">
                <span><b>Tổng nút:</b> {results['num_nodes']}</span>
                <span><b>Phản hồi:</b> {results['num_reactions']}</span>
                <span><b>Structural Virality (Wiener):</b> {telem.get('structural_virality', 0.0):.2f}</span>
                <span><b>Med Δt phản hồi:</b> {telem.get('median_reply_min', 0.0):.1f} phút</span>
                <span><b>Deny%:</b> {telem.get('deny_pct', 0.0):.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("Xem chi tiết Cây phản hồi lan truyền (Propagation Cascade Details)"):
        reactions = selected_thread.get("reactions", [])
        if reactions:
            reax_data = []
            for r in reactions[:15]:
                u = r.get("raw_user", r.get("user", {}))
                reax_data.append({
                    "Thời điểm": r.get("created_at", "N/A"),
                    "Tác giả": f"@{u.get('screen_name', 'anon')}",
                    "Xác minh": "Có" if u.get("verified") else "Không",
                    "Followers": f"{u.get('followers_count', 0):,}",
                    "Nội dung phản hồi": r.get("text", ""),
                })
            st.dataframe(pd.DataFrame(reax_data), width="stretch", hide_index=True)
            if len(reactions) > 15:
                st.caption(f"Đang hiển thị 15/{len(reactions)} phản hồi tiêu biểu.")
        else:
            st.info("Luồng hội thoại này không có phản hồi kèm theo.")

    # =========================================================================
    # MỤC 2 (TRỌNG TÂM BÁO CÁO): TẦNG 2 — PHÁT HIỆN THÔNG TIN SAI LỆCH + GIẢI THÍCH KÉP
    # =========================================================================
    st.subheader("2. Bài toán chính (Tầng 2) — Phát hiện Thông tin Sai lệch & Giải thích Kép (Mục 4.2 & 4.4 Báo cáo)")

    if ms2.get("available"):
        stage2_proto_options = []
        if ms2.get("cv5_available"):
            stage2_proto_options.append("Giám sát trong sự kiện (5-Fold CV — 95.32% E2E Acc, AUROC 0.918, Lift@5% 10.74×)")
        if ms2.get("loeo_available"):
            stage2_proto_options.append("Sự kiện mới hoàn toàn (5-Fold LOEO DEAR-GRL λ=0.15 — AUROC 0.734, Lift@5% 2.73×, Top-10% Rec 27.5%)")

        pref = st.session_state.get("stage2_proto_pref", "cv5")
        default_idx = 1 if (pref == "loeo" and len(stage2_proto_options) > 1) else 0
        selected_s2_proto = st.radio(
            "Kịch bản đánh giá Tầng 2 (Khớp Bảng 4a & 4b Báo cáo Final):",
            stage2_proto_options,
            index=default_idx,
            horizontal=True,
            key="stage2_protocol_radio",
        )
        use_cv5_view = selected_s2_proto.startswith("Giám sát trong sự kiện")

        # Banner kết luận đối đầu Tầng 2 (MT-TTT Baseline vs Đề xuất)
        base_p = ms2.get("cv5_ttt") if use_cv5_view else ms2.get("ttt")
        prop_p = ms2.get("cv5_ucttt") if use_cv5_view else ms2.get("ucttt")
        if base_p and prop_p:
            ok_b = (bool(base_p["misinfo_pred"] == 1) == gt_misinfo)
            ok_p = (bool(prop_p["misinfo_pred"] == 1) == gt_misinfo)
            proto_tag = "5-Fold CV" if use_cv5_view else "5-Fold LOEO (DEAR-GRL λ=0.15)"
            if ok_p and not ok_b:
                st.success(
                    f"**Sửa lỗi Tầng 2 ({proto_tag}) — Mô hình Đề xuất PHÁT HIỆN ĐÚNG, MT-TTT Baseline sai lệch:** "
                    f"MT-TTT cho P(Misinfo) = **{base_p['p_misinfo_joint']*100:.1f}%**, trong khi mô hình đề xuất cho "
                    f"**{prop_p['p_misinfo_joint']*100:.1f}%** (Kết luận 4 lớp: **{prop_p['four_class_pred_name']}**, khớp nhãn thật `{gt_4name}`)."
                )
            elif ok_p and ok_b:
                st.info(
                    f"**Đồng thuận chính xác Tầng 2 ({proto_tag}):** Cả hai mô hình khớp nhãn Misinformation thật (`{gt_4name}`). "
                    f"Mô hình Đề xuất cho P(Misinfo) = **{prop_p['p_misinfo_joint']*100:.1f}%** (4 lớp: **{prop_p['four_class_pred_name']}**)."
                )
            elif not ok_p and not ok_b:
                st.warning(
                    f"**Ca biên khó trên {proto_tag}:** Trên kịch bản này cả hai mô hình chưa vượt ngưỡng phân loại cho nhãn `{gt_4name}` "
                    f"(Đề xuất: {prop_p['p_misinfo_joint']*100:.1f}% vs MT-TTT: {base_p['p_misinfo_joint']*100:.1f}% — chuyển sang kịch bản còn lại để đối chiếu)."
                )
            else:
                st.warning(
                    f"**Chênh lệch trên {proto_tag}:** MT-TTT ({base_p['p_misinfo_joint']*100:.1f}%) sát nhãn hơn mô hình đề xuất ({prop_p['p_misinfo_joint']*100:.1f}%)."
                )

        c_m1, c_m2 = st.columns(2)
        if use_cv5_view:
            with c_m1:
                if base_p:
                    render_stage2_card(
                        "Multi-Task TTT Baseline (5-Fold CV)",
                        "Frozen BERT + Cây lan truyền (KHÔNG User Credibility, KHÔNG NLI)",
                        base_p, "#94a3b8", gt_misinfo, proto_label="CV5",
                    )
            with c_m2:
                if prop_p:
                    render_stage2_card(
                        "Mô hình Đề xuất: CF-Twitter-RoBERTa + SNA + NLI (5-Fold CV)",
                        "End-to-End Fine-tuned Twitter-RoBERTa + Top-5 Bằng chứng NLI + 48-d SNA Gate (95.32% Acc • Lift@5% 10.74×)",
                        prop_p, "#60a5fa", gt_misinfo, proto_label="CV5",
                    )
        else:
            with c_m1:
                if base_p:
                    render_stage2_card(
                        "Multi-Task TTT Baseline (5-Fold LOEO)",
                        "Frozen BERT (KHÔNG User Credibility, KHÔNG NLI)",
                        base_p, "#94a3b8", gt_misinfo, proto_label="LOEO",
                    )
            with c_m2:
                if prop_p:
                    render_stage2_card(
                        "Mô hình Đề xuất: CF-Twitter-RoBERTa + SNA + NLI + DEAR-GRL (λ=0.15)",
                        "Event-Agnostic GRL + Orthogonality Loss (Đỉnh LOEO: 0.7339 AUROC • Lift@5% 2.73× • Top-10% Rec 27.5%)",
                        prop_p, "#60a5fa", gt_misinfo, proto_label="LOEO",
                    )

    # --- GIẢI THÍCH KÉP (MỤC 4.4 BÁO CÁO FINAL): TOP-3 BẰNG CHỨNG NLI + LOCAL EXACT TREESHAP ---
    st.markdown("#### Giải thích Kép (Dual Explainability — Khớp Bảng 6, Hình 4 & Hình 5 Báo cáo Final)")
    col_deb, col_shap = st.columns([1, 1.15])

    with col_deb:
        top_debunks = ms2.get("top_debunking_replies", [])
        nli_badge = "DeBERTa-v3-NLI thật (98,929 cặp)" if ms2.get("using_real_nli") else "Fallback Stance"
        st.markdown(f"**(A) Top-{len(top_debunks)} Bằng chứng Cộng đồng Bác bỏ** — *{nli_badge}*")
        if top_debunks:
            for rank_i, rep in enumerate(top_debunks, 1):
                v_tag = '<span style="color:#34d399; font-weight:700;">[Tick xanh]</span>' if rep["verified"] else '<span class="muted-note">[Chưa xác minh]</span>'
                c_pct = rep["p_contradict"] * 100.0
                c_col = "#ef4444" if c_pct >= 60 else ("#f59e0b" if c_pct >= 35 else "#94a3b8")
                st.markdown(f"""
                <div class="stage-card" style="border-left: 4px solid {c_col};">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:4px;">
                        <span><b>#{rank_i} @{rep['screen_name']}</b> {v_tag} • {rep['followers_count']:,} fol • +{rep['delta_t_min']}p</span>
                        <span>P(Bác bỏ): <b style="color:{c_col};">{c_pct:.1f}%</b> &nbsp;|&nbsp; Điểm: <b>{rep['debunk_score']:.2f}</b></span>
                    </div>
                    <div style="font-style:italic; opacity:0.95;">"{rep['text']}"</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Luồng này chưa có bình luận phản hồi để đối chiếu NLI.")

    with col_shap:
        st.markdown("**(B) Giải thích Cục bộ Exact TreeSHAP (48-d SNA + NLI — Patel et al., 2025)**")
        shap_global = ms2.get("shap_global_summary")
        if shap_global:
            g_res = shap_global.get("resolved_false_vs_true_cv5", {}).get("summary", {}).get("group_shares", {})
            sp_rho = shap_global.get("cross_event_stability", {}).get("spearman_rho_cv5_vs_loeo_48features", 0.0)
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Nhóm A: Cred", f"{g_res.get('group_a_user_cred', {}).get('share_pct', 0.0):.1f}%")
            sc2.metric("Nhóm B: Topo", f"{g_res.get('group_b_topology', {}).get('share_pct', 0.0):.1f}%")
            sc3.metric("Nhóm C+D: NLI", f"{g_res.get('group_c_nli_crowd', {}).get('share_pct', 0.0) + g_res.get('group_d_nli_cred_temp', {}).get('share_pct', 0.0):.1f}%")
            sc4.metric("Ổn định LOEO", f"ρ = {sp_rho:.3f}")

        local_shap = engine.explain_thread_local_shap(selected_thread, top_k=8)
        if local_shap and local_shap.get("top_factors"):
            df_shap = pd.DataFrame([
                {
                    "Đặc trưng (giá trị)": f"{f['display_name']} ({f['feature_value']:.2f})",
                    "SHAP (log-odds)": float(f["shap_value"]),
                    "Tác động": "Đẩy TĂNG Misinformation (False)" if f["shap_value"] >= 0 else "Đẩy GIẢM (hướng True Rumour)",
                    "AbsOrder": abs(float(f["shap_value"])),
                }
                for f in local_shap["top_factors"]
            ])
            src_tag = (
                "Exact OOF TreeSHAP (Khớp Hình 5 Báo cáo)"
                if local_shap.get("source_type") == "oof_kaggle_cv5"
                else "Live Exact TreeSHAP (LOEO LightGBM 48-d SNA+NLI)"
            )
            st.caption(
                f"**{src_tag}** | `Base = {local_shap['base_prob']*100:.1f}%` → Nhánh 48-d SNA+NLI `P(False|R) = {local_shap['oof_prob']*100:.1f}%`"
            )
            shap_bars = (
                alt.Chart(df_shap)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("SHAP (log-odds):Q", title="Đóng góp TreeSHAP (log-odds)"),
                    y=alt.Y(
                        "Đặc trưng (giá trị):N",
                        sort=alt.EncodingSortField(field="AbsOrder", order="descending"),
                        title=None,
                        axis=alt.Axis(labelLimit=280),
                    ),
                    color=alt.Color(
                        "Tác động:N",
                        scale=alt.Scale(
                            domain=["Đẩy TĂNG Misinformation (False)", "Đẩy GIẢM (hướng True Rumour)"],
                            range=["#ef4444", "#3b82f6"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Đặc trưng (giá trị)", alt.Tooltip("SHAP (log-odds):Q", format="+.3f"), "Tác động"],
                )
                .properties(height=255)
            )
            zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="x:Q")
            st.altair_chart(shap_bars + zero_rule, width="stretch")

    with st.expander("Phân tích Lan truyền & Phản biện của luồng này vs. Chuẩn Bảng 5 (Spread of Misinformation PHEME v5)"):
        t_c1, t_c2, t_c3, t_c4, t_c5 = st.columns(5)
        t_c1.metric("Phản biện (Deny%)", f"{telem.get('deny_pct', 0.0):.2f}%", f"{telem.get('deny_count', 0)} bài")
        t_c2.metric("Chất vấn (Query%)", f"{telem.get('query_pct', 0.0):.2f}%", f"{telem.get('query_count', 0)} bài")
        t_c3.metric("Structural Virality", f"{telem.get('structural_virality', 0.0):.2f}", "Wiener Index")
        t_c4.metric("Trung vị Δt phản hồi", f"{telem.get('median_reply_min', 0.0):.1f} phút")
        t_c5.metric("Độ sâu cây cực đại", f"{telem.get('max_depth', 0)} tầng")

        spread_bench = ms2.get("spread_benchmark")
        if spread_bench and "spread_metrics" in spread_bench:
            rows = []
            for k_name, m in spread_bench["spread_metrics"].items():
                rows.append({
                    "Nhóm nhãn PHEME v5": k_name,
                    "Số luồng": m["count"],
                    "Med phản hồi": m["median_reactions"],
                    "Độ sâu TB": m["mean_max_depth"],
                    "Med Δt (phút)": m["median_reply_min"],
                    "Tick xanh (%)": f"{m['source_verified_pct']:.1f}%",
                    "Deny (%)": f"{m['reaction_deny_pct']:.2f}%",
                    "Query (%)": f"{m['reaction_query_pct']:.2f}%",
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption("Chuẩn Bảng 5 Báo cáo Final: Tin sai lệch (False) có tỷ lệ phản biện Deny% cao gấp 2.16× Tin đồn đúng (3.88% vs 1.80%) và phản hồi nhanh gần gấp đôi Non-rumour (15.5 vs 29.3 phút).")

    # =========================================================================
    # MỤC 3: NỀN TẢNG TẦNG 1 — UC-TTT (12-d) vs TTT BASELINE (55 CHECKPOINTS LOEO)
    # =========================================================================
    st.markdown("---")
    with st.expander(
        "3. Nền tảng Giai đoạn 1 — Sàng lọc Tin đồn: UC-TTT Full (12-d) vs TTT Baseline (55 Checkpoints thật • Bảng 3 & Appendix A)",
        expanded=is_stage1_showcase,
    ):
        impact = results["impact"]
        if impact["status"] == "CORRECTED_BY_UC":
            st.success(f"**{impact['title']}** — {impact['description']}")
        elif impact["status"] == "BOTH_CORRECT":
            st.info(f"**{impact['title']}** — {impact['description']}")
        else:
            st.warning(f"**{impact['title']}** — {impact['description']}")

        t_s1_h2h, t_s1_gate, t_s1_curve, t_s1_abl = st.tabs([
            "Đối chiếu TTT vs UC-TTT & 9 Ablation Checkpoints",
            "Cổng Gated Attention & 12 Đặc trưng User",
            "Đường cong Phát hiện sớm (Early Rumor Curve)",
            "Bảng 3 & Appendix A (11 Cấu hình LOEO)",
        ])

        with t_s1_h2h:
            c_ttt, c_uc = st.columns(2)
            ttt = results["ttt_prediction"]
            uc = results["ucttt_prediction"]
            for col_w, hdr, sub, pred_d, border_c in [
                (c_ttt, "Baseline: TTT Gốc (Wu et al. 2025)", "BERT 768-d + Cây + Bi-GRU (0 đặc trưng User)", ttt, "#94a3b8"),
                (c_uc, "Đề xuất GĐ1: UC-TTT Full (Gated 12-d)", "Tích hợp 12 đặc trưng User Credibility (75.18% Acc, ±4.00%)", uc, "#60a5fa"),
            ]:
                with col_w:
                    lbl_c = "#f87171" if pred_d["label"] == 1 else "#34d399"
                    verd = (
                        '<span style="color:#34d399;">Chính xác (Khớp nhãn Rumour)</span>'
                        if pred_d["is_correct"]
                        else '<span style="color:#f87171;">Sai lệch nhãn Rumour</span>'
                    )
                    st.markdown(f"""
                    <div class="ui-card" style="border-top: 4px solid {border_c};">
                        <div style="font-weight:700; font-size:14.5px; color:{border_c};">{hdr}</div>
                        <div class="muted-note" style="margin-bottom:10px;">{sub}</div>
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                            <span style="background:{lbl_c}26; color:{lbl_c}; padding:3px 12px; border-radius:16px; font-weight:700; font-size:13px;">{pred_d['label_name']}</span>
                            <span style="font-size:13px; font-weight:600;">{verd}</span>
                        </div>
                        <div style="font-size:13px; margin:7px 0;">
                            <div style="display:flex; justify-content:space-between;"><span>P(Rumour):</span><b style="color:#f87171;">{pred_d['prob_rumour']*100:.2f}%</b></div>
                            <div class="progress-track"><div style="background:#ef4444; width:{pred_d['prob_rumour']*100}%; height:100%;"></div></div>
                        </div>
                        <div style="font-size:13px; margin:7px 0;">
                            <div style="display:flex; justify-content:space-between;"><span>P(Non-rumour):</span><b style="color:#34d399;">{pred_d['prob_non_rumour']*100:.2f}%</b></div>
                            <div class="progress-track"><div style="background:#10b981; width:{pred_d['prob_non_rumour']*100}%; height:100%;"></div></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            if st.button("Chạy đối chiếu đồng loạt cả 11 Checkpoint thật (Full + TTT + 9 Ablation) trên luồng này", key="btn_run_all_11"):
                with st.spinner("Đang suy luận 11 checkpoints thật..."):
                    all_11 = engine.predict_all_models_for_thread(selected_thread, fold_idx=active_fold)
                st.dataframe(pd.DataFrame([
                    {
                        "Mô hình / Biến thể": item["display_name"],
                        "Dự đoán": item["label_name"],
                        "P(Rumour)": f"{item['prob_rumour']*100:.2f}%",
                        "Đánh giá": "Đúng" if item["is_correct"] else ("Sai" if item["is_correct"] is False else "—"),
                        "Checkpoint": item["checkpoint_path"],
                    }
                    for item in all_11
                ]), width="stretch", hide_index=True)

        with t_s1_gate:
            interp = results["interpretability"]
            cw1, cw2 = st.columns([1, 1.3])
            with cw1:
                st.markdown(f"""
                <div class="ui-card">
                    <div class="ui-card-title">Trọng số Cổng Gated Attention (Tác giả gốc)</div>
                    <div style="margin-top: 10px; font-size:13.5px;">
                        <div style="display:flex; justify-content:space-between;"><span>Uy tín người dùng (User Weight):</span><b style="color:#60a5fa;">{interp['user_weight_pct']:.1f}%</b></div>
                        <div class="progress-track"><div style="background:#3b82f6; width:{interp['user_weight_pct']}%; height:100%;"></div></div>
                    </div>
                    <div style="margin-top: 12px; font-size:13.5px;">
                        <div style="display:flex; justify-content:space-between;"><span>Ngữ nghĩa văn bản (Text Weight):</span><b>{interp['text_weight_pct']:.1f}%</b></div>
                        <div class="progress-track"><div style="background:#94a3b8; width:{interp['text_weight_pct']}%; height:100%;"></div></div>
                    </div>
                    <div class="metric-callout">{interp['explanation_text']}</div>
                </div>
                """, unsafe_allow_html=True)
            with cw2:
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
                    {"Nhóm": "Profile", "Đặc trưng": "is_verified", "Giá trị": "1.0 (Tick xanh)" if src["verified"] else "0.0"},
                    {"Nhóm": "Profile", "Đặc trưng": "has_default_avatar", "Giá trị": "1.0" if is_def else "0.0"},
                    {"Nhóm": "Profile", "Đặc trưng": "has_description", "Giá trị": "1.0" if src["description"] else "0.0"},
                    {"Nhóm": "Profile", "Đặc trưng": "account_age (log)", "Giá trị": f"{int(age_days):,} ngày ({math.log1p(age_days):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "followers (log)", "Giá trị": f"{src['followers_count']:,} ({math.log1p(src['followers_count']):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "friends (log)", "Giá trị": f"{src['friends_count']:,} ({math.log1p(src['friends_count']):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "statuses (log)", "Giá trị": f"{src['statuses_count']:,} ({math.log1p(src['statuses_count']):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "favourites (log)", "Giá trị": f"{favs:,} ({math.log1p(favs):.2f})"},
                    {"Nhóm": "Counts", "Đặc trưng": "listed (log)", "Giá trị": f"{lists:,} ({math.log1p(lists):.2f})"},
                    {"Nhóm": "Ratios", "Đặc trưng": "reputation_ratio", "Giá trị": f"{src['reputation_ratio']:.2f}"},
                    {"Nhóm": "Ratios", "Đặc trưng": "activity_rate", "Giá trị": f"{st_rate:.2f} bài/ngày"},
                    {"Nhóm": "Ratios", "Đặc trưng": "engagement_ratio", "Giá trị": f"{fav_rate:.2f} likes/bài"},
                ]), width="stretch", hide_index=True)

        with t_s1_curve:
            tl_ttt = results["timeline"]["ttt"]
            tl_uc = results["timeline"]["ucttt"]
            rows_tl = []
            for i in range(len(tl_uc)):
                lbl = tl_uc[i]["elapsed_label"]
                rows_tl.append({"Mốc": lbl, "Mô hình": "UC-TTT Full (12-d)", "P(Rumour) %": tl_uc[i]["prob_rumour"] * 100.0, "Bài": tl_uc[i]["cum_posts"]})
                rows_tl.append({"Mốc": lbl, "Mô hình": "TTT Baseline", "P(Rumour) %": tl_ttt[i]["prob_rumour"] * 100.0, "Bài": tl_uc[i]["cum_posts"]})
            df_tl = pd.DataFrame(rows_tl)
            line_c = alt.Chart(df_tl).mark_line(point=True, strokeWidth=3).encode(
                x=alt.X("Mốc:N", sort=None, title="Thời điểm tích lũy (Cumulative Subtrees)"),
                y=alt.Y("P(Rumour) %:Q", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("Mô hình:N", scale=alt.Scale(domain=["UC-TTT Full (12-d)", "TTT Baseline"], range=["#2563eb", "#ea580c"])),
                tooltip=["Mốc", "Mô hình", alt.Tooltip("P(Rumour) %:Q", format=".1f"), "Bài"],
            ).properties(height=280)
            rule_c = alt.Chart(pd.DataFrame([{"y": 50}])).mark_rule(color="#ef4444", strokeDash=[6, 4]).encode(y="y:Q")
            st.altair_chart(line_c + rule_c, width="stretch")

        with t_s1_abl:
            abl_data = engine.get_ablation_benchmark_data()["models"]
            st.dataframe(pd.DataFrame([
                {
                    "Cấu hình Tầng 1 (LOEO)": m["name"],
                    "Chiều": m["features_count"],
                    "Mean LOEO Acc": f"{m['accuracy']:.2f}%",
                    "Mean LOEO F1 (±std)": f"{m['mean_f1']:.2f}% ± {m['f1_std']:.2f}%",
                    "Δ Mean F1": m["delta_f1"],
                    "Pooled F1": f"{m['pooled_f1']:.2f}%",
                }
                for m in abl_data
            ]), width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("""
    <div class="muted-note" style="text-align: center; font-size: 12.8px;">
        Đề tài: <b>G06-B.1 — Detecting the Spread of Misinformation in Social Networks</b> | Môn học: Mạng Xã Hội | GVHD: TS. Trần Hưng Nghiệp<br/>
        Nhóm 6: Trần Thiên Phú, Mạc Nguyễn Gia Huy, Võ Tấn Đạt, Nguyễn Thị Thanh Mai, Bùi Phạm Bích Phương.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
