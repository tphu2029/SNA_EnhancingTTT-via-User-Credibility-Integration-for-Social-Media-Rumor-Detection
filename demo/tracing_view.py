"""Chế độ "Truy vết tin đã kiểm chứng": nhập một tin đã xác minh, tìm các bài PHEME liên quan."""
import json
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.models.claim_matcher import (
    FALSE,
    ClaimSimilarity,
    MiniLMEncoder,
    NLIScorer,
    clean_claim_text,
    fact_checked_claims,
    load_posts,
)

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "results" / "claim_matching" / "metrics.json"
EVENT_NAMES = {
    "sydneysiege": "Sydney Siege",
    "charliehebdo": "Charlie Hebdo",
    "germanwings-crash": "Germanwings",
    "ottawashooting": "Ottawa",
    "ferguson": "Ferguson",
}
VERDICT_NAMES = {0: "Tin sai", 1: "Tin đúng", 2: "Chưa rõ", -100: "Không phải tin đồn"}


def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_index():
    posts = load_posts(ROOT / "data" / "processed" / "pheme_processed.pkl")
    encoder = MiniLMEncoder()
    texts = [p.clean for p in posts]
    similarity = ClaimSimilarity(texts, encoder.encode(texts))
    return posts, encoder, similarity


@st.cache_resource
def load_nli() -> NLIScorer:
    return NLIScorer()


def render_tracing_view():
    st.markdown('<div class="section-title">Truy vết tin đã kiểm chứng</div>', unsafe_allow_html=True)
    st.caption("Người kiểm chứng xác minh một tin MỘT lần; hệ thống tìm các bài khác có nội dung gần với tin đó "
               "(có thể là bài lan tin, đính chính, hoặc chỉ cùng sự kiện) để người duyệt xem lại. Hệ thống không tự phán tin mới là đúng hay sai.")

    metrics = load_metrics()
    with st.spinner("Đang lập chỉ mục 5.447 bài đăng (MiniLM + TF-IDF)..."):
        posts, encoder, similarity = load_index()
    false_claims = [i for i in fact_checked_claims(posts) if posts[i].veracity == FALSE]

    source = st.radio("Nguồn tin", ["Chọn từ kho đã kiểm chứng", "Nhập tin mới"], horizontal=True)
    claim_index = None
    if source == "Chọn từ kho đã kiểm chứng":
        claim_index = st.selectbox(
            "Tin đã được xác minh là SAI",
            false_claims,
            format_func=lambda i: f"[{EVENT_NAMES[posts[i].event]}] {posts[i].clean[:110]}",
        )
        claim_text = posts[claim_index].text
    else:
        claim_text = st.text_area("Nội dung tin đã xác minh là sai (tiếng Anh)",
                                  placeholder="e.g. The co-pilot of the Germanwings plane had converted to Islam")

    default_threshold = 0.37
    if metrics:
        default_threshold = round(metrics["delays"]["0"]["combined"]["mean_threshold"], 2)
    c1, c2 = st.columns(2)
    threshold = c1.slider("Ngưỡng độ giống (thấp hơn = bắt nhiều hơn, nhầm nhiều hơn)",
                          0.10, 0.90, default_threshold, 0.01)
    check_hours = c2.select_slider("Giả sử kiểm chứng xong sau (giờ)", options=[0.5, 1, 3, 6, 24], value=1)
    use_nli = st.checkbox("Đọc thêm bằng NLI (DeBERTa) cho 30 bài giống nhất")

    query = clean_claim_text(claim_text)
    if not query:
        st.info("Nhập nội dung tin để bắt đầu truy vết.")
        return

    score = similarity.against([query], encoder.encode([query]))["combined"][:, 0]
    hits = [int(i) for i in np.argsort(-score, kind="stable") if score[i] >= threshold and i != claim_index]
    if not hits:
        st.warning("Không bài nào đạt ngưỡng. Hạ ngưỡng hoặc thử tin khác.")
        return

    # Tin nhập tay không biết xuất hiện lúc nào: lấy bài sớm nhất trong 5 bài giống nhất làm mốc,
    # để bài cùng sự kiện nhưng đăng trước đó mấy ngày không kéo lùi mốc này.
    start = posts[claim_index].time if claim_index is not None else min(posts[i].time for i in hits[:5])
    reply_hours = np.sort(np.concatenate([(posts[i].reply_times - start) / 3600.0 for i in hits]))
    reply_hours = reply_hours[reply_hours >= 0]
    still_to_come = float(np.mean(reply_hours > check_hours)) if reply_hours.size else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bài liên quan", len(hits))
    m2.metric("Tài khoản đăng", len({posts[i].screen_name for i in hits}))
    m3.metric("Phản hồi kéo theo", f"{reply_hours.size:,}")
    m4.metric(f"Còn cảnh báo kịp sau {check_hours:g} giờ", f"{still_to_come * 100:.0f}%")

    if reply_hours.size:
        curve = pd.DataFrame({"Giờ": reply_hours, "Phản hồi cộng dồn": np.arange(1, reply_hours.size + 1)})
        line = alt.Chart(curve).mark_line(interpolate="step-after", strokeWidth=2, color="#257de0").encode(
            x=alt.X("Giờ:Q", title="Số giờ từ khi tin xuất hiện", scale=alt.Scale(domain=[0, 24], clamp=True)),
            y=alt.Y("Phản hồi cộng dồn:Q"),
            tooltip=["Giờ:Q", "Phản hồi cộng dồn:Q"],
        )
        rule = alt.Chart(pd.DataFrame({"Giờ": [check_hours]})).mark_rule(strokeDash=[5, 4], color="#f47230").encode(x="Giờ:Q")
        st.altair_chart(line + rule, width="stretch")
        st.caption("Đường đứt nét: thời điểm kiểm chứng xong. Phần đường bên phải là phản hồi chưa đăng lúc đó.")

    nli = {}
    if use_nli:
        top = hits[:30]
        with st.spinner("Đang đọc từng cặp bằng NLI..."):
            values = load_nli().score([query] * len(top), [posts[i].clean for i in top])
        nli = dict(zip(top, values))

    rows = []
    for i in hits:
        p = posts[i]
        row = {
            "Độ giống": round(float(score[i]), 3),
            "Giờ (UTC)": datetime.fromtimestamp(p.time, tz=timezone.utc).strftime("%d/%m/%Y %H:%M"),
            "Sự kiện": EVENT_NAMES[p.event],
            "Tài khoản": p.screen_name,
            "Tick xanh": "Có" if p.verified else "",
            "Phản hồi": len(p.reply_times),
            "Bài đăng": p.text,
        }
        if use_nli:
            row["NLI ủng hộ"] = round(float(nli[i][0]), 2) if i in nli else None
            row["NLI mâu thuẫn"] = round(float(nli[i][1]), 2) if i in nli else None
        row["Nhãn PHEME (chỉ để đối chiếu)"] = VERDICT_NAMES[p.veracity]
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if claim_index is not None:
        correct = sum(posts[i].veracity == FALSE for i in hits)
        st.caption(f"Đối chiếu nhãn PHEME: {correct}/{len(hits)} bài bắt được thuộc tin sai "
                   f"({correct / len(hits) * 100:.0f}%). Số còn lại là báo động giả, cần người xem lại.")
