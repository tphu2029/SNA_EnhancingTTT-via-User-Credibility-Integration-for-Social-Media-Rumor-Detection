import math
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.inference_engine import RumorDetectionDemoEngine, EVENT_FOLD_MAP, LABEL_NAMES
from demo.preset_cases import PRESET_CASES
from demo.utils import parse_twitter_datetime, UserCredibilityExtractor
from src.data.veracity_labels import extract_four_class_label

# Cấu hình trang Streamlit
st.set_page_config(
    page_title="Hệ Thống Phát Hiện Tin Đồn: UC-TTT vs. TTT Baseline",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS tương thích hoàn toàn cả Dark Mode và Light Mode (dùng biến màu hệ thống của Streamlit)
st.markdown("""
<style>
    .main-header {
        background-color: var(--secondary-background-color, #1e293b);
        padding: 20px 24px;
        border-radius: 12px;
        color: var(--text-color, #f8fafc);
        margin-bottom: 22px;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .main-header h1 {
        font-size: 24px;
        margin: 0;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--text-color, #f8fafc);
    }
    .main-header p {
        color: var(--text-color, #cbd5e1);
        opacity: 0.85;
        font-size: 14px;
        margin-top: 6px;
        margin-bottom: 0;
        max-width: 950px;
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
        font-weight: 500;
        color: var(--text-color, #e2e8f0);
        border: 1px solid rgba(148, 163, 184, 0.30);
    }
    .ui-card {
        background-color: var(--secondary-background-color, #1e293b);
        color: var(--text-color, #f8fafc);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 16px;
    }
    .ui-card-title {
        margin: 0 0 10px 0;
        color: #60a5fa;
        font-size: 15px;
        font-weight: 700;
    }
    .ui-subbox {
        background-color: rgba(148, 163, 184, 0.10);
        color: var(--text-color, #f1f5f9);
        padding: 12px 14px;
        border-radius: 8px;
        border: 1px solid rgba(148, 163, 184, 0.22);
    }
    .ui-claim-quote {
        font-size: 15px;
        font-style: italic;
        color: var(--text-color, #f8fafc);
        background-color: rgba(59, 130, 246, 0.08);
        padding: 14px;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
        margin: 8px 0 12px 0;
    }
    .metric-callout {
        background-color: rgba(59, 130, 246, 0.10);
        color: var(--text-color, #f1f5f9);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-left: 4px solid #3b82f6;
        padding: 12px 14px;
        border-radius: 6px;
        margin-top: 12px;
        font-size: 13.5px;
        line-height: 1.5;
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
        height: 12px;
        width: 100%;
        margin-top: 4px;
        overflow: hidden;
    }
    .muted-note {
        color: var(--text-color, #94a3b8);
        opacity: 0.78;
        font-size: 12.5px;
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
            <span class="badge-pill" style="font-weight: 700; color: #60a5fa;">HỆ THỐNG 2 GIAI ĐOẠN: RUMOUR → MISINFORMATION</span>
            <span class="badge-pill" style="color: #34d399; font-weight: 600;">PHEME v5 (5,447 LUỒNG • 360 MISINFO / 963 TRUE / 540 UNVERIFIED)</span>
            <span class="badge-pill" style="color: #a78bfa; font-weight: 600;">55 CHECKPOINTS UC-TTT + END-TO-END CF-TWITTER-ROBERTA</span>
        </div>
        <h1>Phát Hiện Tin Đồn &amp; Thông Tin Sai Lệch: UC-TTT &amp; CF-Twitter-RoBERTa + SNA + NLI</h1>
        <p>Hệ thống đối chứng 2 giai đoạn trên chuẩn PHEME v5: <b>Giai đoạn 1 (Rumour Detection LOEO)</b> giữa TTT Baseline (67.40% F1) và <b>UC-TTT Full Gated (75.18% Pool Acc / 69.65% ± 4.00% Mean F1)</b>; kế thừa đặc trưng Uy tín &amp; SNA sang <b>Giai đoạn 2 (Misinformation Detection End-to-End)</b> bằng <b>CF-Twitter-RoBERTa + Top-5 DeBERTa-NLI + 48-d SNA + DEAR-GRL</b> (95.32% E2E Acc CV5 • 0.734 AUROC &amp; Lift@5% 2.73× LOEO).</p>
        <div class="badge-bar">
            <span class="badge-pill">BERT-base (768-d max-pool)</span>
            <span class="badge-pill">Tree Transformer (6L / 12H)</span>
            <span class="badge-pill">Temporal Bi-GRU (k = 8 Cumulative)</span>
            <span class="badge-pill">12 User Credibility Features</span>
            <span class="badge-pill">PyTorch {torch_ver}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

def main():
    render_header()
    
    with st.spinner("Đang khởi tạo Inference Engine và nạp trọng số PyTorch..."):
        try:
            engine = get_engine()
        except Exception as e:
            st.error(f"Lỗi khởi tạo hệ thống: {e}")
            return

    # Sidebar Navigation
    st.sidebar.title("Bảng Điều Khiển")
    app_mode = st.sidebar.radio(
        "Chế độ hoạt động:",
        [
            "Ca thực nghiệm đối chứng (Case Studies)",
            "Khám phá toàn bộ dữ liệu PHEME",
        ]
    )
    st.sidebar.caption("Phạm vi đối chuẩn: Tập PHEME v5 chuẩn hóa (5,447 luồng tiếng Anh, min_reactions ≥ 1, đánh giá 5-Fold LOEO).")
    if st.sidebar.button("Quét lại kết quả Tầng 2 (Misinformation)", use_container_width=True):
        engine.load_misinformation_artifacts(force_reload=True)
        st.rerun()

    selected_thread = None
    active_fold = 3

    # =========================================================================
    # CHẾ ĐỘ 1: CÁC CA THỰC NGHIỆM ĐỐI CHỨNG (5 EVENTS BENCHMARK WU ET AL. 2025)
    # =========================================================================
    if app_mode == "Ca thực nghiệm đối chứng (Case Studies)":
        st.markdown("### Chọn Ca Thực Nghiệm Đối Chiếu (5 Sự Kiện Benchmark PHEME v5)")
        st.caption("Mỗi ca đại diện chính xác cho 1 trong 5 sự kiện benchmark theo chuẩn bài báo Wu et al. (PLOS ONE 2025): CH, SS, FG, OS, GC.")
        
        if "selected_case_idx" not in st.session_state:
            st.session_state.selected_case_idx = 0

        def _on_case_click(target_idx: int):
            st.session_state.selected_case_idx = target_idx

        cols = st.columns(len(PRESET_CASES))
        case_btn_labels = [
            "1. Charlie Hebdo (CH)\n@aellick (71.3% → 10.3%)",
            "2. Sydney Siege (SS)\n@BBCBreaking (2.1% → 77.2%)",
            "3. Ferguson (FG)\n@AntonioFrench (75.1% → 16.9%)",
            "4. Ottawa Shoot. (OS)\n@OttawaPolice (70.6% → 26.9%)",
            "5. Germanwings (GC)\n@itvnews (41.0% → 83.8%)",
        ]
        
        for idx, (col, lbl) in enumerate(zip(cols, case_btn_labels)):
            with col:
                is_active = (st.session_state.selected_case_idx == idx)
                st.button(
                    lbl,
                    key=f"case_btn_{idx}",
                    type="primary" if is_active else "secondary",
                    on_click=_on_case_click,
                    args=(idx,),
                    use_container_width=True,
                )
                
        preset = PRESET_CASES[st.session_state.selected_case_idx]
        thread_id = preset["thread_id"]
        selected_thread = engine.threads_by_id.get(thread_id)
        active_fold = preset["fold"]
        
        st.info(f"**{preset['title']}**\n\n**Danh mục:** {preset['category']}\n\n{preset['summary']}")

    # =========================================================================
    # CHẾ ĐỘ 2: KHÁM PHÁ TOÀN BỘ TẬP DỮ LIỆU PHEME
    # =========================================================================
    elif app_mode == "Khám phá toàn bộ dữ liệu PHEME":
        st.sidebar.subheader("Bộ lọc sự kiện:")
        events = engine.get_events()
        event_name = st.sidebar.selectbox("Sự kiện (Event):", events, index=3)
        active_fold = EVENT_FOLD_MAP[event_name]
        
        threads_in_event = engine.get_threads_for_event(event_name, min_replies=1)
        st.sidebar.write(f"Số lượng threads chuẩn (≥1 phản hồi): **{len(threads_in_event)}**")
        
        filter_label = st.sidebar.selectbox(
            "Lọc theo nhãn thực tế (PHEME Veracity):",
            [
                "Tất cả",
                "Chỉ Tin sai lệch — Misinformation (False)",
                "Chỉ Tin đồn đúng sự thật (True Rumour)",
                "Chỉ Tin đồn chưa kiểm chứng (Unverified)",
                "Chỉ Tin đồn (Tất cả Rumour)",
                "Chỉ Tin xác thực (Non-rumour)",
            ],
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

    # Chạy suy luận hai mô hình song song
    with st.spinner("Đang chạy forward pass song song TTT Baseline & UC-TTT qua các lát cắt thời gian..."):
        results = engine.predict_thread(selected_thread, fold_idx=active_fold)

    st.markdown("---")

    # =========================================================================
    # ĐÁNH GIÁ ĐỐI CHỨNG TRẠNG THÁI (VERDICT BANNER)
    # =========================================================================
    impact = results["impact"]
    if impact["status"] == "CORRECTED_BY_UC":
        st.success(f"**{impact['title']}**\n\n{impact['description']}")
    elif impact["status"] == "BOTH_CORRECT":
        st.info(f"**{impact['title']}**\n\n{impact['description']}")
    elif impact["status"] == "UNANNOTATED":
        st.warning(f"**{impact['title']}**\n\n{impact['description']}")
    else:
        st.error(f"**{impact['title']}**\n\n{impact['description']}")

    # =========================================================================
    # MỤC 1: DỮ LIỆU ĐẦU VÀO (SOURCE CLAIM & CASCADE)
    # =========================================================================
    st.subheader("1. Dữ liệu đầu vào (Source Claim & Propagation Cascade)")
    
    src = results["source_tweet"]
    col_auth, col_claim = st.columns([1, 2])
    
    with col_auth:
        cred_color = "#10b981" if src["credibility_score"] > 65 else ("#f59e0b" if src["credibility_score"] > 40 else "#ef4444")
        ver_badge = '<span style="color:#60a5fa; font-weight:600;">(Verified)</span>' if src["verified"] else ""
        ver_status = '<span style="color:#34d399; font-weight:700;">Đã xác minh (Tick xanh)</span>' if src["verified"] else '<span class="muted-note">Chưa xác minh</span>'
        st.markdown(f"""
        <div class="ui-card">
            <div class="ui-card-title">Hồ sơ tác giả (Author Profile)</div>
            <p style="margin: 3px 0;"><b>Tên hiển thị:</b> {src['author_name']} {ver_badge}</p>
            <p style="margin: 3px 0;"><b>Handle:</b> @{src['screen_name']}</p>
            <p style="margin: 3px 0;"><b>Trạng thái:</b> {ver_status}</p>
            <p style="margin: 3px 0;"><b>Followers:</b> {src['followers_count']:,} &nbsp;|&nbsp; <b>Following:</b> {src['friends_count']:,}</p>
            <p style="margin: 3px 0;"><b>Tỷ số Followers/Following:</b> {src['reputation_ratio']:.2f}</p>
            <p style="margin: 3px 0;"><b>Tổng số bài đăng:</b> {src['statuses_count']:,}</p>
            <div style="margin-top: 10px;">
                <span style="font-size: 13px; font-weight: 600;">Điểm uy tín tổng hợp (Heuristic UI Score):</span>
                <div class="progress-track">
                    <div style="background-color: {cred_color}; width: {src['credibility_score']}%; height: 100%; border-radius: 6px;"></div>
                </div>
                <div class="muted-note" style="margin-top: 3px;">Chỉ số tham chiếu: {src['credibility_score']}/100</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_claim:
        gt_col = "#f87171" if results["ground_truth"] == 1 else "#34d399"
        ms2_head = results.get("misinformation_stage2", {})
        ver_gt_name = ms2_head.get("ground_truth_4class_name", results["ground_truth_name"])
        ver_gt_col = (
            "#ef4444" if ms2_head.get("ground_truth_4class") == 1
            else ("#38bdf8" if ms2_head.get("ground_truth_4class") == 2
                  else ("#f59e0b" if ms2_head.get("ground_truth_4class") == 3 else "#34d399"))
        )
        st.markdown(f"""
        <div class="ui-card">
            <div class="ui-card-title">Nội dung bài đăng gốc (Source Claim)</div>
            <div class="ui-claim-quote">"{src['text']}"</div>
            <div style="display: flex; gap: 20px; font-size: 13px; flex-wrap: wrap; margin-bottom: 10px;">
                <span><b>Thời điểm:</b> {src['created_at']}</span>
                <span><b>Sự kiện:</b> {results['event']}</span>
                <span><b>Tầng 1 (Rumour):</b> <b style="color: {gt_col};">{results['ground_truth_name']}</b></span>
                <span><b>Tầng 2 (Veracity):</b> <b style="color: {ver_gt_col};">{ver_gt_name}</b></span>
            </div>
            <div class="ui-subbox" style="display: flex; gap: 22px; font-size: 13px; flex-wrap: wrap;">
                <span><b>Tổng số nút (Nodes):</b> {results['num_nodes']}</span>
                <span><b>Số phản hồi (Reactions):</b> {results['num_reactions']}</span>
                <span><b>Số lát cắt tích lũy (Windows):</b> {len(results['timeline']['ucttt'])}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Xem cây phản hồi phân nhánh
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
                    "Nội dung phản hồi": r.get("text", "")
                })
            st.dataframe(pd.DataFrame(reax_data), use_container_width=True, hide_index=True)
            if len(reactions) > 15:
                st.caption(f"Đang hiển thị 15 phản hồi tiêu biểu trên tổng số {len(reactions)} bài đăng.")
        else:
            st.info("Luồng hội thoại này không có phản hồi kèm theo.")

    # =========================================================================
    # MỤC 2: ĐỐI CHIẾU SONG SONG (HEAD-TO-HEAD)
    # =========================================================================
    st.subheader("2. Đối chiếu song song: TTT Baseline vs. UC-TTT (Gated)")

    c_ttt, c_uc = st.columns(2)
    ttt = results["ttt_prediction"]
    uc = results["ucttt_prediction"]
    
    with c_ttt:
        st.markdown("""
        <div class="ui-subbox" style="text-align: center; margin-bottom: 12px;">
            <div style="font-weight: 700; font-size: 16px;">Baseline: TTT Gốc (Wu et al. 2025)</div>
            <div class="muted-note">Văn bản BERT 768-d + Cây lan truyền + Bi-GRU (không có đặc trưng User)</div>
        </div>
        """, unsafe_allow_html=True)
        
        is_rumour_ttt = ttt["label"] == 1
        label_color_ttt = "#f87171" if is_rumour_ttt else "#34d399"
        verdict_ttt = (
            '<span style="color:#34d399;">Chính xác (Khớp nhãn thực tế)</span>'
            if ttt["is_correct"]
            else ('<span style="color:#f87171;">Sai lệch so với nhãn thực tế</span>' if ttt["is_correct"] is False else '<span class="muted-note">Không có nhãn đối chứng</span>')
        )
        
        st.markdown(f"""
        <div class="ui-card" style="border-top: 4px solid {label_color_ttt};">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <span class="muted-note" style="font-size: 14px;">Dự đoán của mô hình:</span>
                <span style="background: {label_color_ttt}26; color: {label_color_ttt}; padding: 4px 14px; border-radius: 20px; font-weight: 700; font-size: 14px;">
                    {ttt['label_name']}
                </span>
            </div>
            <div style="margin: 12px 0;">
                <div style="display: flex; justify-content: space-between; font-size: 13px;">
                    <span>Xác suất Rumour P(Rumour):</span>
                    <b style="color: #f87171;">{ttt['prob_rumour'] * 100:.2f}%</b>
                </div>
                <div class="progress-track">
                    <div style="background-color: #ef4444; width: {ttt['prob_rumour'] * 100}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
            <div style="margin: 12px 0;">
                <div style="display: flex; justify-content: space-between; font-size: 13px;">
                    <span>Xác suất Non-rumour P(Non-rumour):</span>
                    <b style="color: #34d399;">{ttt['prob_non_rumour'] * 100:.2f}%</b>
                </div>
                <div class="progress-track">
                    <div style="background-color: #10b981; width: {ttt['prob_non_rumour'] * 100}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
            <div style="text-align: center; margin-top: 14px; font-weight: 600; font-size: 14px;">
                {verdict_ttt}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c_uc:
        st.markdown("""
        <div class="ui-subbox" style="text-align: center; margin-bottom: 12px; border-color: rgba(59, 130, 246, 0.45); background-color: rgba(59, 130, 246, 0.12);">
            <div style="font-weight: 700; font-size: 16px; color: #60a5fa;">Mô hình đề xuất: UC-TTT Full (Gated 12-d)</div>
            <div class="muted-note">Tích hợp 12 đặc trưng User Credibility qua cơ chế Gated Attention</div>
        </div>
        """, unsafe_allow_html=True)
        
        is_rumour_uc = uc["label"] == 1
        label_color_uc = "#f87171" if is_rumour_uc else "#34d399"
        verdict_uc = (
            '<span style="color:#34d399;">Chính xác (Khớp nhãn thực tế)</span>'
            if uc["is_correct"]
            else ('<span style="color:#f87171;">Sai lệch so với nhãn thực tế</span>' if uc["is_correct"] is False else '<span class="muted-note">Không có nhãn đối chứng</span>')
        )
        
        st.markdown(f"""
        <div class="ui-card" style="border-top: 4px solid {label_color_uc}; border-color: rgba(59, 130, 246, 0.4);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <span class="muted-note" style="font-size: 14px;">Dự đoán của mô hình:</span>
                <span style="background: {label_color_uc}26; color: {label_color_uc}; padding: 4px 14px; border-radius: 20px; font-weight: 700; font-size: 14px;">
                    {uc['label_name']}
                </span>
            </div>
            <div style="margin: 12px 0;">
                <div style="display: flex; justify-content: space-between; font-size: 13px;">
                    <span>Xác suất Rumour P(Rumour):</span>
                    <b style="color: #f87171;">{uc['prob_rumour'] * 100:.2f}%</b>
                </div>
                <div class="progress-track">
                    <div style="background-color: #ef4444; width: {uc['prob_rumour'] * 100}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
            <div style="margin: 12px 0;">
                <div style="display: flex; justify-content: space-between; font-size: 13px;">
                    <span>Xác suất Non-rumour P(Non-rumour):</span>
                    <b style="color: #34d399;">{uc['prob_non_rumour'] * 100:.2f}%</b>
                </div>
                <div class="progress-track">
                    <div style="background-color: #10b981; width: {uc['prob_non_rumour'] * 100}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
            <div style="text-align: center; margin-top: 14px; font-weight: 600; font-size: 14px;">
                {verdict_uc}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Mở rộng: So sánh trực tiếp bằng 9 bộ checkpoint Ablation thật (+ đối chứng đồng loạt 11 mô hình)
    with st.expander("Đối chiếu trực tiếp bằng Checkpoint thật của 9 biến thể Ablation (55 Checkpoints)"):
        col_ab_sel, col_ab_out = st.columns([1, 2])
        with col_ab_sel:
            abl_variants_keys = [
                ("without_profile", "w/o Profile (8-d: Counts + Ratios — Đỉnh Mean F1 69.74%)"),
                ("without_ratios", "w/o Derived Ratios (9-d: Profile + Counts — 68.49% F1)"),
                ("without_tree_transformer", "w/o Tree Transformer (12-d — 68.01% F1)"),
                ("profile_only", "Profile Only (4-d — 67.75% F1)"),
                ("ratios_only", "Ratios Only (3-d — 66.95% F1)"),
                ("source_only", "Source User Only (12-d root — 66.45%, GC 53.91%)"),
                ("counts_only", "Counts Only (5-d — 66.34% F1)"),
                ("without_temporal_gru", "w/o Temporal GRU (12-d — 66.33% F1)"),
                ("without_counts", "w/o Raw Counts (7-d — Tụt sâu nhất 65.14%, -4.51%)"),
            ]
            chosen_abl_key = st.selectbox(
                "Chọn biến thể Ablation để suy luận từ checkpoint thật:",
                options=[k for k, _ in abl_variants_keys],
                format_func=lambda k: next(lbl for (code, lbl) in abl_variants_keys if code == k),
                index=0,
                key="select_ablation_pred"
            )
            st.caption("Hệ thống nạp đúng checkpoint của biến thể được train độc lập cho sự kiện này (khớp 100% theo LOEO test event, không leakage).")
        with col_ab_out:
            res_abl = engine.predict_ablation_variant(selected_thread, chosen_abl_key, fold_idx=active_fold)
            is_r_abl = res_abl["label"] == 1
            c_tag_abl = "#f87171" if is_r_abl else "#34d399"
            abl_verdict = (
                '<span style="color:#34d399; font-weight:600;">Chính xác (Khớp nhãn thực tế)</span>'
                if res_abl.get("is_correct")
                else ('<span style="color:#f87171; font-weight:600;">Sai lệch so với nhãn thực tế</span>' if res_abl.get("is_correct") is False else '')
            )
            st.markdown(f"""
            <div class="ui-subbox" style="border-color: rgba(167, 139, 250, 0.45); background-color: rgba(139, 92, 246, 0.10);">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                    <span style="font-weight: 600; color: #c4b5fd;">Checkpoint thật: <code>{chosen_abl_key}</code></span>
                    <span style="background: {c_tag_abl}26; color: {c_tag_abl}; padding: 3px 12px; border-radius: 12px; font-weight: bold;">
                        {res_abl['label_name']}
                    </span>
                </div>
                <div style="display: flex; gap: 20px; margin-top: 8px; font-size: 13.5px; flex-wrap: wrap;">
                    <span>P(Rumour): <b style="color: #f87171;">{res_abl['prob_rumour']*100:.2f}%</b></span>
                    <span>P(Non-rumour): <b style="color: #34d399;">{res_abl['prob_non_rumour']*100:.2f}%</b></span>
                    <span>{abl_verdict}</span>
                </div>
                <div class="muted-note" style="margin-top: 6px;">
                    File trọng số: <code>{res_abl.get('checkpoint_path', '')}</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")
        if st.button("Chạy đối chiếu đồng loạt cả 11 mô hình thật trên luồng này", key="btn_run_all_11"):
            with st.spinner("Đang nạp các checkpoint và suy luận đồng loạt 11 mô hình..."):
                all_11 = engine.predict_all_models_for_thread(selected_thread, fold_idx=active_fold)
            df_11 = pd.DataFrame([
                {
                    "Mô hình / Biến thể": item["display_name"],
                    "Dự đoán": item["label_name"],
                    "P(Rumour)": f"{item['prob_rumour']*100:.2f}%",
                    "P(Non-rumour)": f"{item['prob_non_rumour']*100:.2f}%",
                    "Đánh giá": "Đúng" if item["is_correct"] else ("Sai" if item["is_correct"] is False else "—"),
                    "Checkpoint": item["checkpoint_path"],
                }
                for item in all_11
            ])
            st.dataframe(df_11, use_container_width=True, hide_index=True)

    # =========================================================================
    # MỤC 2B: GIAI ĐOẠN 2 — BÀI TOÁN CHÍNH MISINFORMATION / VERACITY DETECTION
    # =========================================================================
    st.subheader("2b. Bài toán chính — Phát hiện Thông tin Sai lệch (CF-Twitter-RoBERTa + 48-d SNA + DeBERTa-NLI)")
    st.caption(
        "Kế thừa tư tưởng Uy tín người dùng & cấu trúc SNA từ UC-TTT (Mục 2), mô hình Giai đoạn 2 hợp nhất 48 đặc trưng SNA với Top-5 bằng chứng bác bỏ DeBERTa-NLI "
        "và huấn luyện đồng bộ End-to-End cả Head 1 P(Rumour) lẫn Head 2 P(Veracity|Rumour) nhằm tránh lệch thang xác suất khi ghép cứng hai mô hình rời."
    )
    ms2 = results.get("misinformation_stage2", {})
    telem = ms2.get("spread_telemetry", {})
    gt_misinfo = ms2.get("is_misinformation_gt", False)
    gt_4name = ms2.get("ground_truth_4class_name", "Non-rumour")

    if ms2.get("available"):
        def _render_stage2_card(title: str, subtitle: str, pred_obj: dict, accent: str, proto_label: str = "CV5"):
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
                '<span style="color:#34d399; font-weight:700;">Khớp nhãn Misinformation thật</span>'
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
                <div class="ui-subbox" style="margin:12px 0; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <span><b>Xác suất Tin sai lệch toàn cục</b> <code>P(R) × P(False|R) = {p_r:.1f}% × {p_f:.1f}%</code>:</span>
                    <span style="font-size:18px; font-weight:800; color:{alert_color};">{p_m:.2f}%</span>
                </div>
                <div style="margin:8px 0 10px 0; padding-bottom:8px; border-bottom:1px dashed rgba(148,163,184,0.25); font-size:13px;">
                    <div style="display:flex; justify-content:space-between;"><span><b>Head 1 — P(Rumour)</b> (của chính mô hình này):</span><b style="color:#a78bfa;">{p_r:.2f}%</b></div>
                    <div class="progress-track"><div style="background:#a78bfa; width:{p_r}%; height:100%;"></div></div>
                </div>
                <div style="margin:8px 0; font-size:13px;">
                    <div style="display:flex; justify-content:space-between;"><span>Head 2 — P(False / Misinformation | Rumour):</span><b style="color:#ef4444;">{p_f:.2f}%</b></div>
                    <div class="progress-track"><div style="background:#ef4444; width:{p_f}%; height:100%;"></div></div>
                </div>
                <div style="margin:8px 0; font-size:13px;">
                    <div style="display:flex; justify-content:space-between;"><span>Head 2 — P(True Rumour | Rumour):</span><b style="color:#38bdf8;">{p_t:.2f}%</b></div>
                    <div class="progress-track"><div style="background:#38bdf8; width:{p_t}%; height:100%;"></div></div>
                </div>
                <div style="margin:8px 0; font-size:13px;">
                    <div style="display:flex; justify-content:space-between;"><span>Head 2 — P(Unverified | Rumour):</span><b style="color:#f59e0b;">{p_u:.2f}%</b></div>
                    <div class="progress-track"><div style="background:#f59e0b; width:{p_u}%; height:100%;"></div></div>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:10px; font-size:12.5px; flex-wrap:wrap; gap:6px;">
                    <span>Kết luận 4 lớp: <b>{pred_obj['four_class_pred_name']}</b> &nbsp;|&nbsp; {ok_html}</span>
                    <span class="muted-note">Ngưỡng val: {pred_obj['threshold']*100:.1f}% • {src_label}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        stage2_proto_options = []
        if ms2.get("cv5_available"):
            stage2_proto_options.append("Giám sát trong sự kiện (5-Fold CV — 95.3% Acc, AUROC 0.918, Lift@5% 10.74×)")
        if ms2.get("loeo_available"):
            loeo_tag = ms2.get("ucttt_model_tag", "")
            loeo_lbl = (
                "Sự kiện mới hoàn toàn (5-Fold LOEO — DEAR-GRL: AUROC 0.734, Lift@5% 2.73×, Top-10% Rec 27.5%)"
                if "DEAR" in loeo_tag
                else "Sự kiện mới hoàn toàn (5-Fold LOEO — AUROC 0.731, Lift@5% 2.23×)"
            )
            stage2_proto_options.append(loeo_lbl)

        selected_s2_proto = st.radio(
            "Kịch bản đánh giá Bài toán chính (Misinformation / Veracity):",
            stage2_proto_options,
            horizontal=True,
            key="stage2_protocol_radio",
        )
        use_cv5_view = selected_s2_proto.startswith("Giám sát trong sự kiện")

        c_m1, c_m2 = st.columns(2)
        if use_cv5_view:
            with c_m1:
                if ms2.get("cv5_ttt"):
                    _render_stage2_card(
                        "Multi-Task TTT Baseline (5-Fold CV)",
                        "Frozen BERT + Cây lan truyền (KHÔNG User Credibility, KHÔNG NLI)",
                        ms2["cv5_ttt"],
                        "#94a3b8",
                        proto_label="CV5",
                    )
                else:
                    st.info("Chưa có file kết quả Multi-Task TTT CV5.")
            with c_m2:
                if ms2.get("cv5_ucttt"):
                    cv5_tag = ms2.get("cv5_ucttt_model_tag", "CF-Twitter-RoBERTa + SNA + NLI")
                    cv5_sub = (
                        "End-to-End Fine-tuned Twitter-RoBERTa + Top-5 Debunking Evidence + 48-d SNA Gate (95.32% Acc • 0.918 AUROC)"
                        if "CF-Twitter" in cv5_tag
                        else "12-d User Credibility + 5-d DeBERTa-v3-FEVER NLI Gated"
                    )
                    _render_stage2_card(
                        f"Mô hình Đề xuất: {cv5_tag} (5-Fold CV)",
                        cv5_sub,
                        ms2["cv5_ucttt"],
                        "#60a5fa",
                        proto_label="CV5",
                    )
                else:
                    st.info("Chưa có file kết quả Đề xuất Tầng 2 CV5.")
        else:
            with c_m1:
                if ms2.get("ttt"):
                    _render_stage2_card(
                        "Multi-Task TTT Baseline (5-Fold LOEO)",
                        "Frozen BERT (KHÔNG User Credibility, KHÔNG NLI)",
                        ms2["ttt"],
                        "#94a3b8",
                        proto_label="LOEO",
                    )
                else:
                    st.info("Chưa có file kết quả Multi-Task TTT Baseline LOEO.")
            with c_m2:
                if ms2.get("ucttt"):
                    uc_tag = ms2.get("ucttt_model_tag", "CF-Twitter-RoBERTa + SNA + NLI")
                    uc_sub = (
                        "End-to-End Fine-tuned Twitter-RoBERTa + Top-5 Evidence + 48-d SNA + DEAR Event-Agnostic GRL (0.734 AUROC • Lift@5% 2.73× • Top-10% Rec 27.5%)"
                        if "DEAR" in uc_tag
                        else (
                            "End-to-End Fine-tuned Twitter-RoBERTa + Top-5 Debunking Evidence + 48-d SNA Gate (0.731 AUROC • 72.63% Rumour F1)"
                            if "CF-Twitter" in uc_tag
                            else "2-Stage UC-TTT + NLI Crowd-Debunking + Credibility-Weighted SNA"
                        )
                    )
                    _render_stage2_card(
                        f"Mô hình Đề xuất: {uc_tag} (5-Fold LOEO)",
                        uc_sub,
                        ms2["ucttt"],
                        "#60a5fa",
                        proto_label="LOEO",
                    )
                else:
                    st.info("Chưa có file kết quả Đề xuất Tầng 2 LOEO.")
    else:
        st.info(
            f"**Nhãn Veracity thật của luồng này (PHEME):** `{gt_4name}` "
            f"({'ĐÂY LÀ MISINFORMATION — Rumour nhưng False' if gt_misinfo else 'Không phải Misinformation'}). "
            "\n\n**Trạng thái mô hình Tầng 2:** Đang chờ kết quả từ Kaggle (`feat/misinformation-veracity`). "
            "Khi chạy xong, chỉ cần giải nén `misinformation_results.zip` vào thư mục `results/misinformation/` "
            "(hoặc chép file `.pt` vào `results/checkpoints/misinformation/`) rồi bấm nút **\"Quét lại kết quả Tầng 2\"** ở thanh bên trái — giao diện sẽ tự động hiển thị dự đoán thật của cả **Multi-Task TTT** và **Multi-Task UC-TTT**!"
        )

    # Top-3 Bằng chứng Cộng đồng Bác bỏ (NLI Contradiction × Uy tín tác giả)
    top_debunks = ms2.get("top_debunking_replies", [])
    if top_debunks:
        nli_badge = "NLI DeBERTa-v3-FEVER thật" if ms2.get("using_real_nli") else "Fallback Stance (chưa nạp nli_stance_scores.pt)"
        with st.expander(f"Top {len(top_debunks)} Bằng chứng Cộng đồng Bác bỏ (Credibility-Weighted Debunking — {nli_badge})", expanded=bool(gt_misinfo)):
            for rank_i, rep in enumerate(top_debunks, 1):
                v_tag = '<span style="color:#34d399; font-weight:700;">[Tick xanh]</span>' if rep["verified"] else '<span class="muted-note">[Chưa xác minh]</span>'
                c_pct = rep["p_contradict"] * 100.0
                c_col = "#ef4444" if c_pct >= 60 else ("#f59e0b" if c_pct >= 35 else "#94a3b8")
                st.markdown(f"""
                <div class="stage-card" style="border-left: 4px solid {c_col};">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:4px;">
                        <span><b>#{rank_i} @{rep['screen_name']}</b> {v_tag} • {rep['followers_count']:,} followers • +{rep['delta_t_min']} phút</span>
                        <span>P(Bác bỏ): <b style="color:{c_col};">{c_pct:.1f}%</b> &nbsp;|&nbsp; Điểm uy tín×bác bỏ: <b>{rep['debunk_score']:.2f}</b></span>
                    </div>
                    <div style="font-style:italic; opacity:0.95;">"{rep['text']}"</div>
                </div>
                """, unsafe_allow_html=True)

    # Giải thích cục bộ Exact TreeSHAP cho 48 đặc trưng SNA + DeBERTa-NLI (cảm hứng Patel et al., 2025)
    with st.expander(
        "Giải thích Cục bộ Exact TreeSHAP — Tại sao 48 đặc trưng SNA + NLI đẩy tăng/giảm xác suất Misinformation?",
        expanded=bool(gt_misinfo),
    ):
        shap_global = ms2.get("shap_global_summary")
        if shap_global:
            g_res = shap_global.get("resolved_false_vs_true_cv5", {}).get("summary", {}).get("group_shares", {})
            sp_rho = shap_global.get("cross_event_stability", {}).get("spearman_rho_cv5_vs_loeo_48features", 0.0)
            s_c1, s_c2, s_c3, s_c4, s_c5 = st.columns(5)
            s_c1.metric("Nhóm A: User Cred", f"{g_res.get('group_a_user_cred', {}).get('share_pct', 0.0):.1f}%", "16 đặc trưng")
            s_c2.metric("Nhóm B: Topology", f"{g_res.get('group_b_topology', {}).get('share_pct', 0.0):.1f}%", "12 đặc trưng")
            s_c3.metric("Nhóm C: NLI Crowd", f"{g_res.get('group_c_nli_crowd', {}).get('share_pct', 0.0):.1f}%", "10 đặc trưng")
            s_c4.metric("Nhóm D: Cred×NLI", f"{g_res.get('group_d_nli_cred_temp', {}).get('share_pct', 0.0):.1f}%", "10 đặc trưng")
            s_c5.metric("Ổn định CV5↔LOEO", f"ρ = {sp_rho:.3f}", "Spearman 48-d")

        local_shap = engine.explain_thread_local_shap(selected_thread, top_k=8)
        if local_shap and local_shap.get("top_factors"):
            df_shap = pd.DataFrame([
                {
                    "Đặc trưng (giá trị thực)": f"{f['display_name']}  (val={f['feature_value']:.2f})",
                    "SHAP (log-odds)": float(f["shap_value"]),
                    "Tác động": "Đẩy TĂNG Misinformation (False)" if f["shap_value"] >= 0 else "Đẩy GIẢM (hướng True Rumour)",
                    "AbsOrder": abs(float(f["shap_value"])),
                }
                for f in local_shap["top_factors"]
            ])

            src_tag = (
                "Exact Out-of-Fold TreeSHAP (Kaggle CV5)"
                if local_shap.get("source_type") == "oof_kaggle_cv5"
                else "Live Exact TreeSHAP (LOEO LightGBM 48-d SNA + NLI)"
            )
            st.caption(
                f"**{src_tag}** — Xác suất nền `Base = {local_shap['base_prob']*100:.1f}%` → "
                f"Nhánh 48-d SNA+NLI dự đoán `P(False | Rumour) = {local_shap['oof_prob']*100:.1f}%`. "
                f"Thanh **ĐỎ** đẩy tăng khả năng Tin sai lệch; thanh **XANH** kéo về Tin đồn đúng."
            )

            shap_bars = (
                alt.Chart(df_shap)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("SHAP (log-odds):Q", title="Đóng góp TreeSHAP (log-odds)"),
                    y=alt.Y(
                        "Đặc trưng (giá trị thực):N",
                        sort=alt.EncodingSortField(field="AbsOrder", order="descending"),
                        title=None,
                        axis=alt.Axis(labelLimit=320),
                    ),
                    color=alt.Color(
                        "Tác động:N",
                        scale=alt.Scale(
                            domain=["Đẩy TĂNG Misinformation (False)", "Đẩy GIẢM (hướng True Rumour)"],
                            range=["#ef4444", "#3b82f6"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Đặc trưng (giá trị thực)", alt.Tooltip("SHAP (log-odds):Q", format="+.3f"), "Tác động"],
                )
                .properties(height=280)
            )
            zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="x:Q")
            st.altair_chart(shap_bars + zero_rule, use_container_width=True)
        else:
            st.info("Chưa khởi tạo được giải thích TreeSHAP cho luồng này.")

    # Tín hiệu lan truyền & phản biện của luồng hiện tại đối chiếu chuẩn Spread of Misinformation PHEME v5
    with st.expander("Phân tích Lan truyền & Phản biện của luồng này vs. Chuẩn Spread of Misinformation (PHEME v5)"):
        t_c1, t_c2, t_c3, t_c4, t_c5 = st.columns(5)
        t_c1.metric("Phản biện (Deny%)", f"{telem.get('deny_pct', 0.0):.2f}%", f"{telem.get('deny_count', 0)} bài")
        t_c2.metric("Chất vấn (Query%)", f"{telem.get('query_pct', 0.0):.2f}%", f"{telem.get('query_count', 0)} bài")
        t_c3.metric("Structural Virality", f"{telem.get('structural_virality', 0.0):.2f}", "Chỉ số Wiener")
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
                    "Emotion (%)": f"{m['reaction_emotion_pct']:.2f}%",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Insight Spread of Misinformation (5,447 luồng): Tin sai lệch (False) có tỷ lệ phản biện Deny% cao gấp 2.16× tin đồn đúng (3.88% vs 1.80%), tác giả tick xanh thấp hơn (61.9% vs 76.1%) và tốc độ phản hồi nhanh gần gấp đôi Non-rumour (15.5 vs 29.3 phút).")

    # =========================================================================
    # MỤC 3: PHÂN TÍCH CỔNG GATED ATTENTION & 12 ĐẶC TRƯNG
    # =========================================================================
    st.subheader("3. Phân tích cơ chế Gated Attention & 12 Đặc trưng Người dùng")
    
    interp = results["interpretability"]
    col_w1, col_w2 = st.columns([1, 1])
    
    with col_w1:
        st.markdown(f"""
        <div class="ui-card">
            <div class="ui-card-title">Tỷ trọng đóng góp trong Gated Attention Fusion</div>
            <div style="margin-top: 12px;">
                <div style="display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 4px;">
                    <span><b>Uy tín tác giả gốc (Root User Weight):</b></span>
                    <b style="color: #60a5fa;">{interp['user_weight_pct']:.1f}%</b>
                </div>
                <div class="progress-track">
                    <div style="background-color: #3b82f6; width: {interp['user_weight_pct']}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
            <div style="margin-top: 14px;">
                <div style="display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 4px;">
                    <span><b>Ngữ nghĩa văn bản gốc (Root Text Weight):</b></span>
                    <b class="muted-note" style="font-weight: 700;">{interp['text_weight_pct']:.1f}%</b>
                </div>
                <div class="progress-track">
                    <div style="background-color: #94a3b8; width: {interp['text_weight_pct']}%; height: 100%; border-radius: 6px;"></div>
                </div>
            </div>
            <div class="muted-note" style="margin-top: 12px;">
                <b>Trung bình toàn cây phản hồi:</b> User {interp.get('user_weight_tree_pct', interp['user_weight_pct']):.1f}% &nbsp;|&nbsp; Text {interp.get('text_weight_tree_pct', interp['text_weight_pct']):.1f}%
            </div>
            <div class="metric-callout">
                <b>Giải thích cơ chế:</b> {interp['explanation_text']}
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_w2:
        st.markdown("""
        <div class="ui-card">
            <div class="ui-card-title">Bóc tách 12 Đặc trưng Uy tín Người dùng (Tác giả gốc)</div>
        """, unsafe_allow_html=True)
        
        src_raw_u = selected_thread.get("source_tweet", {}).get("raw_user", selected_thread.get("source_tweet", {}).get("user", {}))
        favs = src_raw_u.get("favourites_count", 0) or 0
        lists = src_raw_u.get("listed_count", 0) or 0
        is_default_avatar = src_raw_u.get("default_profile_image", False)
        
        src_created_str = selected_thread.get("source_tweet", {}).get("created_at", "")
        u_created_str = src_raw_u.get("created_at", "")
        t_dt = parse_twitter_datetime(src_created_str)
        u_dt = parse_twitter_datetime(u_created_str)
        if t_dt and u_dt:
            if (t_dt.tzinfo is None) != (u_dt.tzinfo is None):
                t_dt = t_dt.replace(tzinfo=None)
                u_dt = u_dt.replace(tzinfo=None)
            age_days = max(0.0, (t_dt - u_dt).total_seconds() / 86400.0) if t_dt >= u_dt else 0.0
        else:
            age_days = 0.0
        
        st_rate = src["statuses_count"] / (age_days + 1.0)
        fav_rate = favs / (src["statuses_count"] + 1.0)

        feat_df = pd.DataFrame([
            {"Nhóm": "1. Xác minh", "Tên đặc trưng": "Tick xanh xác minh (is_verified)", "Giá trị": "CÓ (1.0)" if src["verified"] else "KHÔNG (0.0)", "Log-Transform": f"{1.0 if src['verified'] else 0.0:.1f}", "Tác động": "Tích cực (Chính danh)" if src["verified"] else "Trung tính"},
            {"Nhóm": "1. Xác minh", "Tên đặc trưng": "Avatar mặc định chưa đổi (has_default_avatar)", "Giá trị": "Mặc định" if is_default_avatar else "Đã đổi avatar", "Log-Transform": f"{1.0 if is_default_avatar else 0.0:.1f}", "Tác động": "Nguy cơ bot" if is_default_avatar else "Tài khoản thực"},
            {"Nhóm": "1. Xác minh", "Tên đặc trưng": "Mô tả tiểu sử Bio (has_description)", "Giá trị": "Có tiểu sử" if src["description"] else "Để trống", "Log-Transform": f"{1.0 if src['description'] else 0.0:.1f}", "Tác động": "Tích cực" if src["description"] else "Cảnh báo"},
            {"Nhóm": "2. Lịch sử", "Tên đặc trưng": "Tuổi thọ tài khoản (log_account_age_days)", "Giá trị": f"{int(age_days):,} ngày", "Log-Transform": f"{math.log1p(max(0.0, float(age_days))):.2f}", "Tác động": "Thâm niên cao" if age_days > 365 else "Mới tạo"},
            {"Nhóm": "2. Quy mô", "Tên đặc trưng": "Số người theo dõi (log_followers)", "Giá trị": f"{src['followers_count']:,}", "Log-Transform": f"{math.log1p(max(0.0, float(src['followers_count']))):.2f}", "Tác động": "Ảnh hưởng lớn" if src['followers_count'] > 50000 else "Bình thường"},
            {"Nhóm": "2. Quy mô", "Tên đặc trưng": "Số tài khoản theo dõi (log_friends)", "Giá trị": f"{src['friends_count']:,}", "Log-Transform": f"{math.log1p(max(0.0, float(src['friends_count']))):.2f}", "Tác động": "Bình thường"},
            {"Nhóm": "2. Quy mô", "Tên đặc trưng": "Tổng số bài đăng (log_statuses)", "Giá trị": f"{src['statuses_count']:,}", "Log-Transform": f"{math.log1p(max(0.0, float(src['statuses_count']))):.2f}", "Tác động": "Hoạt động đều"},
            {"Nhóm": "3. Tương tác", "Tên đặc trưng": "Số bài yêu thích đã bấm (log_favourites)", "Giá trị": f"{favs:,}", "Log-Transform": f"{math.log1p(max(0.0, float(favs))):.2f}", "Tác động": "Người dùng thực" if favs > 20 else "Ít tương tác"},
            {"Nhóm": "3. Tương tác", "Tên đặc trưng": "Số danh sách công khai (log_listed)", "Giá trị": f"{lists:,}", "Log-Transform": f"{math.log1p(max(0.0, float(lists))):.2f}", "Tác động": "Được công nhận" if lists > 10 else "Bình thường"},
            {"Nhóm": "4. Tỷ lệ", "Tên đặc trưng": "Tỷ lệ uy tín (log_reputation_ratio)", "Giá trị": f"{src['reputation_ratio']:.2f}", "Log-Transform": f"{math.log1p(max(0.0, float(src['reputation_ratio']))):.2f}", "Tác động": "Đáng tin cậy" if src['reputation_ratio'] > 5.0 else "Rủi ro"},
            {"Nhóm": "4. Tỷ lệ", "Tên đặc trưng": "Tần suất đăng bài (log_status_rate)", "Giá trị": f"{st_rate:.2f} bài/ngày", "Log-Transform": f"{math.log1p(max(0.0, float(st_rate))):.2f}", "Tác động": "Tự nhiên" if st_rate < 50 else "Nghi vấn spam"},
            {"Nhóm": "4. Tỷ lệ", "Tên đặc trưng": "Tỷ lệ thích / bài (log_favourite_rate)", "Giá trị": f"{fav_rate:.2f} likes/post", "Log-Transform": f"{math.log1p(max(0.0, float(fav_rate))):.2f}", "Tác động": "Bình thường"},
        ])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================================
    # MỤC 4: DIỄN BIẾN CẢNH BÁO THEO THỜI GIAN (EARLY DETECTION TIMELINE)
    # =========================================================================
    st.subheader("4. Diễn Biến Cảnh Báo Theo Thời Gian (Early Rumor Detection Curve)")
    st.markdown("""
    Do mô hình cấu trúc cây theo các lát cắt thời gian tích lũy (*Cumulative Subtrees* theo Wu et al. 2025), 
    đồ thị dưới đây thể hiện **Xác suất Tin đồn P(Rumour) biến thiên theo thời gian phản hồi tích lũy** từ khi tweet gốc xuất hiện cho đến khi luồng kết thúc.
    """)
    
    tl_ttt = results["timeline"]["ttt"]
    tl_uc = results["timeline"]["ucttt"]
    
    rows = []
    for i in range(len(tl_uc)):
        t_pt = tl_uc[i]
        t_ttt = tl_ttt[i]
        label = t_pt["elapsed_label"]
        rows.append({"Mốc": label, "Mô hình": "UC-TTT Proposed", "Xác suất Tin đồn (%)": t_pt["prob_rumour"] * 100.0, "Bài đăng": t_pt["cum_posts"]})
        rows.append({"Mốc": label, "Mô hình": "TTT Baseline", "Xác suất Tin đồn (%)": t_ttt["prob_rumour"] * 100.0, "Bài đăng": t_pt["cum_posts"]})
        
    df_long = pd.DataFrame(rows)
    
    c_chart, c_stages = st.columns([2, 1])
    
    with c_chart:
        color_scale = alt.Scale(domain=["UC-TTT Proposed", "TTT Baseline"], range=["#2563eb", "#ea580c"])
        line_chart = alt.Chart(df_long).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("Mốc:N", sort=None, title="Thời điểm trôi qua (Cumulative Subtrees)"),
            y=alt.Y("Xác suất Tin đồn (%):Q", scale=alt.Scale(domain=[0, 100]), title="Xác suất Tin đồn P(Rumour) %"),
            color=alt.Color("Mô hình:N", scale=color_scale),
            tooltip=["Mốc", "Mô hình", alt.Tooltip("Xác suất Tin đồn (%):Q", format=".1f"), "Bài đăng"]
        ).properties(height=320)
        
        rule = alt.Chart(pd.DataFrame([{"threshold": 50}])).mark_rule(color="#ef4444", strokeDash=[6, 4], strokeWidth=2).encode(
            y="threshold:Q"
        )
        rule_text = alt.Chart(pd.DataFrame([{"y": 53, "text": "Ngưỡng Cảnh báo Tin đồn (50%)"}])).mark_text(
            align="right", color="#ef4444", fontSize=12, fontWeight="bold"
        ).encode(
            x=alt.value(580),
            y="y:Q",
            text="text:N"
        )
        
        final_chart = line_chart + rule + rule_text
        st.altair_chart(final_chart, use_container_width=True)
        
    with c_stages:
        st.markdown("#### Diễn biến qua từng lát cắt:")
        for i in range(len(tl_uc)):
            p_uc = tl_uc[i]["prob_rumour"] * 100.0
            p_ttt = tl_ttt[i]["prob_rumour"] * 100.0
            time_lbl = tl_uc[i]["elapsed_label"]
            n_posts = tl_uc[i]["cum_posts"]
            alarm_tag = '<span style="color:#f87171; font-weight:600;">Rumour (≥50%)</span>' if p_uc >= 50 else '<span style="color:#34d399; font-weight:600;">Non-rumour (<50%)</span>'
            
            st.markdown(f"""
            <div class="stage-card" style="border-left: 4px solid {'#ef4444' if p_uc >= 50 else '#10b981'};">
                <b>Mốc {time_lbl}</b> ({n_posts} bài đăng):<br/>
                • UC-TTT: <b>{p_uc:.1f}%</b> ({alarm_tag})<br/>
                • TTT Baseline: <b>{p_ttt:.1f}%</b>
            </div>
            """, unsafe_allow_html=True)

    # =========================================================================
    # MỤC 5: BẢNG BÓC TÁCH ĐA MÔ HÌNH (100% GATED ON 5,447 THREADS)
    # =========================================================================
    st.markdown("---")
    st.subheader("5. Bảng Bóc Tách Đa Mô Hình (11 Cấu Hình Đồng Bộ Gated Fusion — 5,447 Luồng PHEME v5)")
    st.markdown("""
    Nghiên cứu tiến hành bóc tách toàn diện **9 biến thể UC-TTT Gated** cùng **UC-TTT Full (12-d)** và **TTT Baseline** theo chuẩn **5-Fold Leave-One-Event-Out (LOEO)** trên đúng **5,447 luồng (`min_reactions >= 1`)** để làm rõ đóng góp của từng nhóm đặc trưng uy tín người dùng và hai khối kiến trúc cốt lõi (Tree Transformer & Temporal BiGRU).
    """)

    abl_benchmark = engine.get_ablation_benchmark_data()
    all_models = abl_benchmark["models"]
    trade_off = abl_benchmark["trade_off"]

    m_full = next(m for m in all_models if m["id"] == "full")
    m_ttt = next(m for m in all_models if m["id"] == "ttt_baseline")
    m_wop = next((m for m in all_models if m["id"] == "without_profile"), m_full)
    m_woc = next((m for m in all_models if m["id"] == "without_counts"), m_full)

    # Huy hiệu số liệu trọng tâm (cập nhật động từ JSON)
    col_b1, col_b2, col_b3, col_b4 = st.columns(4)
    with col_b1:
        st.metric(
            label="UC-TTT Full (Gated 12-d)",
            value=f"{m_full['accuracy']:.2f}% Mean Acc",
            delta=f"F1 {m_full['mean_f1']:.2f}% (±{m_full['f1_std']:.2f}%) | Pool {m_full['pooled_f1']:.2f}%"
        )
    with col_b2:
        st.metric(
            label="Đỉnh Mean F1: w/o Profile (8-d)",
            value=f"{m_wop['mean_f1']:.2f}% Mean F1",
            delta=f"{m_wop['mean_f1'] - m_ttt['mean_f1']:+.2f}% vs TTT (Pool {m_wop['pooled_f1']:.2f}%)"
        )
    with col_b3:
        st.metric(
            label="TTT Baseline (Wu 2025 tái hiện)",
            value=f"{m_ttt['mean_f1']:.2f}% Mean F1",
            delta=f"Acc {m_ttt['accuracy']:.2f}% | Pool F1 {m_ttt['pooled_f1']:.2f}%",
            delta_color="off"
        )
    with col_b4:
        st.metric(
            label="Bỏ Raw Counts (w/o Counts 7-d)",
            value=f"{m_woc['delta_f1']} Mean F1",
            delta=f"Rớt xuống {m_woc['mean_f1']:.2f}% (Tụt sâu nhất)",
            delta_color="inverse"
        )

    tab_tbl, tab_folds, tab_tradeoff = st.tabs([
        "Bảng Tổng Hợp 11 Cấu Hình (Overview)",
        "So Sánh 5 Folds Sự Kiện (Cross-Event Benchmark)",
        "Ma Trận Chi Phí & Tính Khả Thi (Trade-off Matrix)"
    ])

    with tab_tbl:
        st.markdown("#### Bảng Tổng Hợp So Sánh Đồng Bộ 11 Cấu Hình (5-Fold LOEO — 5,447 Luồng)")
        tbl_data = []
        for m in all_models:
            tbl_data.append({
                "Tên Mô Hình": m["name"],
                "Phân Nhóm": m["category"],
                "Số Đ.Trưng": m["features_count"],
                "Mean LOEO Acc": f"{m['accuracy']:.2f}%",
                "Mean LOEO F1 (±std)": f"{m['mean_f1']:.2f}% ± {m['f1_std']:.2f}%",
                "Δ Mean F1": m["delta_f1"],
                "Pooled F1 (%)": f"{m['pooled_f1']:.2f}%",
                "VRAM GPU": m["vram"],
                "Thời Gian (5F)": m["speed"],
            })
        st.dataframe(pd.DataFrame(tbl_data), use_container_width=True, hide_index=True)
        st.caption(f"Ghi chú: Δ Mean F1 được tính tương đối so với UC-TTT Full Gated (12-d, Mean LOEO F1 = {m_full['mean_f1']:.2f}%, Mean Acc = {m_full['accuracy']:.2f}%).")

    with tab_folds:
        st.markdown("#### Phân Rã Hiệu Năng Chi Tiết Qua 5 Folds Sự Kiện (Charlie Hebdo, Sydney Siege, Ferguson, Ottawa Shooting, Germanwings)")
        
        ablation_selectable = [m for m in all_models if m["id"] not in ["full", "ttt_baseline"]]
        selected_abl_id = st.selectbox(
            "Chọn biến thể bóc tách để phân tích chuyên sâu:",
            options=[m["id"] for m in ablation_selectable],
            format_func=lambda x: next(m["name"] for m in ablation_selectable if m["id"] == x),
            index=0
        )
        target_model = next(m for m in all_models if m["id"] == selected_abl_id)
        full_model = next(m for m in all_models if m["id"] == "full")
        ttt_model = next(m for m in all_models if m["id"] == "ttt_baseline")

        # Chuẩn bị dữ liệu vẽ biểu đồ 5 events
        events_order = ["charliehebdo", "sydneysiege", "ferguson", "ottawashooting", "germanwings-crash"]
        event_labels = {
            "charliehebdo": "Charlie Hebdo (CH)",
            "sydneysiege": "Sydney Siege (SS)",
            "ferguson": "Ferguson (FG)",
            "ottawashooting": "Ottawa Shoot. (OS)",
            "germanwings-crash": "Germanwings (GC)",
        }
        
        chart_rows = []
        for ev in events_order:
            lbl = event_labels.get(ev, ev)
            f_val = target_model["event_f1"].get(ev, 0.0) * 100.0
            full_val = full_model["event_f1"].get(ev, 0.0) * 100.0
            ttt_val = ttt_model["event_f1"].get(ev, 0.0) * 100.0
            chart_rows.append({"Sự kiện": lbl, "Mô hình": target_model["name"], "Macro F1 (%)": f_val})
            chart_rows.append({"Sự kiện": lbl, "Mô hình": "UC-TTT Full (Proposed)", "Macro F1 (%)": full_val})
            chart_rows.append({"Sự kiện": lbl, "Mô hình": "TTT Baseline (Wu 2025)", "Macro F1 (%)": ttt_val})

        df_chart_folds = pd.DataFrame(chart_rows)
        bar_chart = alt.Chart(df_chart_folds).mark_bar().encode(
            x=alt.X("Mô hình:N", title=None, axis=alt.Axis(labels=False)),
            y=alt.Y("Macro F1 (%):Q", scale=alt.Scale(domain=[0, 100]), title="Macro F1 (%)"),
            color=alt.Color("Mô hình:N", scale=alt.Scale(
                domain=[target_model["name"], "UC-TTT Full (Proposed)", "TTT Baseline (Wu 2025)"],
                range=["#8b5cf6", "#2563eb", "#ea580c"]
            )),
            column=alt.Column("Sự kiện:N", title="5 Sự Kiện Thực Nghiệm Benchmark PHEME")
        ).properties(width=130, height=300)

        st.altair_chart(bar_chart)

        st.markdown(f"""
        <div class="ui-card">
            <div class="ui-card-title">Phân tích chuyên sâu: {target_model['name']}</div>
            <p style="margin: 4px 0;"><b>Phân nhóm:</b> {target_model['category']} &nbsp;|&nbsp; <b>Số đặc trưng đầu vào:</b> {target_model['features_count']} &nbsp;|&nbsp; <b>Mean LOEO F1:</b> {target_model['mean_f1']:.2f}% (Chênh lệch: <b>{target_model['delta_f1']}</b>)</p>
            <p style="margin: 4px 0;"><b>Mô tả biến thể:</b> {target_model['description']}</p>
            <div class="metric-callout">
                <b>Nhận xét cốt lõi:</b> {target_model['key_insight']}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab_tradeoff:
        st.markdown("#### Ma Trận Chi Phí Tính Toán & Tính Khả Thi Triển Khai Thực Tế")
        if trade_off:
            df_trade = pd.DataFrame([
                {
                    "Mô hình": r.get("model", ""),
                    "Dữ liệu Crawl / Thread": r.get("data_crawled_per_thread", ""),
                    "Bộ nhớ GPU VRAM": r.get("vram_footprint", ""),
                    "Thời gian huấn luyện": r.get("relative_training_time", ""),
                    "Mean LOEO F1": r.get("mean_loeo_f1", ""),
                    "Nguy cơ Thất bại (Failure Mode)": r.get("failure_mode", ""),
                    "Đánh giá Khả thi Thực tế": r.get("practical_viability", ""),
                }
                for r in trade_off
            ])
            st.dataframe(df_trade, use_container_width=True, hide_index=True)
        else:
            st.info("Dữ liệu ma trận chi phí đang được tổng hợp từ error_analysis_report.json.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="muted-note" style="text-align: center; font-size: 13px;">
        Đề tài: <b>G06-B.1 — Detecting the Spread of Misinformation in Social Networks</b> | Môn học: Mạng Xã Hội | GVHD: TS. Trần Hưng Nghiệp<br/>
        Nhóm 6: Trần Thiên Phú, Mạc Nguyễn Gia Huy, Võ Tấn Đạt, Nguyễn Thị Thanh Mai, Bùi Phạm Bích Phương.
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
