"""Vẽ sơ đồ quy trình và 4 hình cho Tầng 2 từ kết quả của run_claim_matching.py và run_pipeline_extensions.py.

Chạy: python experiments/plot_claim_matching.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.claim_matcher import FALSE, load_posts  # noqa: E402

RESULTS = ROOT / "results" / "claim_matching"
FIGURES = ROOT / "results" / "figures"

# Bảng màu phân loại đã kiểm định mù màu (thứ tự cố định), mực chữ trung tính.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bbbbbb",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"  {FIGURES / name}")


def plot_pipeline():
    """Sơ đồ quy trình: hàng trên tạo kho tin đã kiểm chứng, hàng dưới truy vết bài đăng khác."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(1, 36)
    ax.axis("off")
    width, height = 22, 12
    columns = [0.3, 26.1, 51.9, 77.7]

    def box(x, y, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=1.4",
                                    facecolor="white", edgecolor=color, linewidth=1.6))
        ax.text(x + width / 2, y + height - 3, title, ha="center", va="center", fontsize=8.8, fontweight="bold")
        ax.text(x + width / 2, y + (height - 5) / 2, body, ha="center", va="center", fontsize=8.5, color=MUTED,
                linespacing=1.35)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=INK, linewidth=1.3))

    top, bottom = 23, 2
    box(columns[0], top, "Bài đăng đầu tiên", "một câu chuyện mới\nxuất hiện", MUTED)
    box(columns[1], top, "Tầng 1: lọc tin đồn", "UC-TTT hoặc CF\ngợi ý bài cần kiểm", AQUA)
    box(columns[2], top, "Người kiểm chứng", "xác minh MỘT lần:\nđúng hay sai", ORANGE)
    box(columns[3], top, "Kho tin đã kiểm", "nội dung tin\nkèm kết luận", INK)
    box(columns[0], bottom, "Các bài đăng khác", "đã đăng hoặc\nđăng sau đó", MUTED)
    box(columns[1], bottom, "Tầng 2: so khớp", "TF-IDF + MiniLM\n(tùy chọn thêm NLI)", BLUE)
    box(columns[2], bottom, "Gắn cờ", "bài liên quan tin sai:\nngười duyệt xem lại", ORANGE)
    box(columns[3], bottom, "Đo lan truyền", "dòng thời gian,\ncây trả lời, follow", BLUE)
    for row in (top, bottom):
        for x in columns[:3]:
            arrow((x + width + 0.3, row + height / 2), (x + width + 3.6, row + height / 2))
    # Kho tin -> Tầng 2: đi xuống, sang trái giữa hai hàng, rồi xuống khung.
    middle, store, match = (top + bottom + height) / 2, columns[3] + width / 2, columns[1] + width / 2
    ax.plot([store, store, match], [top - 0.3, middle, middle], color=INK, linewidth=1.3, solid_joinstyle="miter")
    arrow((match, middle + 0.05), (match, bottom + height + 0.3))
    save(fig, "claim_matching_pipeline.png")


def plot_ranking(predictions, base_rate):
    scored = predictions[~predictions.is_claim]
    y = (scored.veracity == FALSE).to_numpy()
    ks = np.arange(10, 401, 5)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for column, label, color in (
        ("score_combined_nli", "So khớp + NLI", BLUE),
        ("score_combined", "So khớp", ORANGE),
        ("score_cf_model", "CF-RoBERTa (không có kho kiểm chứng)", AQUA),
    ):
        order = np.argsort(-scored[column].to_numpy(), kind="stable")
        hits = np.cumsum(y[order])
        ax.plot(ks, hits[ks - 1] / ks * 100, color=color, linewidth=2, label=label)
    ax.axhline(base_rate * 100, color=MUTED, linewidth=1, linestyle="--")
    ax.text(400, base_rate * 100 + 2, f"chọn ngẫu nhiên {base_rate*100:.0f}%", ha="right", color=MUTED, fontsize=9)
    ax.set_xlabel("Số bài nghi ngờ nhất được đem kiểm tra")
    ax.set_ylabel("Là bài thuộc tin sai (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(10, 400)
    ax.legend(loc="upper right")
    save(fig, "claim_matching_ranking.png")


def plot_spread(spread):
    hours = spread["hours"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for name, label, color in (("False", "Tin sai", BLUE), ("True", "Tin đúng", ORANGE)):
        values = np.array(spread["replies_posted_by_hour"][name]) * 100
        ax.plot(hours, values, color=color, linewidth=2, marker="o", markersize=4, label=label)
    for hour in (1, 6):
        value = spread["replies_posted_by_hour"]["False"][hours.index(hour)] * 100
        ax.annotate(f"{value:.0f}% sau {hour} giờ", (hour, value), xytext=(8, -16),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlabel("Số giờ từ khi câu chuyện xuất hiện")
    ax.set_ylabel("Phản hồi đã đăng (% cộng dồn)")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 1, 3, 6, 9, 12, 18, 24])
    ax.legend(loc="lower right")
    save(fig, "claim_spread_curve.png")


def plot_warnable(warnable):
    """Phần phản hồi của tin sai còn cảnh báo kịp: hệ thống thật và mức tối đa nếu tìm ra mọi bài."""
    keys = ["0.5", "1", "3", "6", "24"]
    labels = ["30 phút", "1 giờ", "3 giờ", "6 giờ", "24 giờ"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(keys))
    for offset, name, label, color in ((-0.2, "if_every_post_were_found", "Tối đa, nếu tìm ra mọi bài", "#c9d3df"),
                                       (0.2, "system", "Hệ thống tìm được", BLUE)):
        bars = ax.bar(x + offset, [warnable[k][name] * 100 for k in keys], width=0.38, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, color=INK, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Kiểm chứng xong sau khi câu chuyện xuất hiện")
    ax.set_ylabel("Phản hồi còn cảnh báo kịp (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "claim_warnable_replies.png")


TITLES_VI = {
    "The co-pilot was a convert to Islam": "Cơ phó đã cải sang đạo Hồi",
    "Hostages have been taken (at a business) in Dammartin-en-Goele": "Có người bị bắt làm con tin ở Dammartin",
    "Banksy drew a tribute to Charlie Hebdo featuring 3 red pencils": "Banksy vẽ tranh ba cây bút chì đỏ",
    "There was a shooting incident near/at the Rideau Centre": "Có nổ súng ở trung tâm Rideau",
    "There are multiple shooting suspects still at large": "Còn nhiều nghi phạm chưa bị bắt",
    "There were 148 people onboard the Germanwings plane": "Có 148 người trên máy bay",
}
EVENT_NAMES = {"germanwings-crash": "Germanwings", "charliehebdo": "Charlie Hebdo", "ottawashooting": "Ottawa",
               "sydneysiege": "Sydney", "ferguson": "Ferguson"}


def plot_timelines(posts, predictions, n_stories=6):
    """Mỗi hàng là một câu chuyện sai; mỗi dấu là một bài đăng theo thời gian."""
    flagged = dict(zip(predictions.thread_id, predictions.flagged))
    claims = set(predictions[predictions.is_claim].thread_id)
    stories = {}
    for p in posts:
        if p.veracity == FALSE:
            stories.setdefault(p.story, []).append(p)
    largest = sorted(stories.items(), key=lambda kv: -len(kv[1]))[:n_stories]

    fig, ax = plt.subplots(figsize=(7.2, 0.55 * n_stories + 1.6))
    seen = set()

    def mark(x, row, label, **style):
        ax.scatter(x, row, label=None if label in seen else label, **style)
        seen.add(label)

    labels = []
    for row, (story, members) in enumerate(largest):
        start = min(p.time for p in members)
        event, title = story.split("|", 1)
        title = TITLES_VI.get(title, title)
        title = title if len(title) <= 46 else title[:45].rstrip() + "…"
        labels.append(f"{title}\n({EVENT_NAMES[event]})")
        ax.axhline(row, color=GRID, linewidth=0.8, zorder=0)
        for p in members:
            minutes = max((p.time - start) / 60.0, 1.0)
            if p.thread_id in claims:
                mark(minutes, row, "Bài được kiểm chứng", marker="D", s=46, color=INK, zorder=4)
            elif flagged.get(p.thread_id):
                mark(minutes, row, "Hệ thống bắt được", marker="o", s=30, color=BLUE, zorder=3)
            else:
                mark(minutes, row, "Bỏ sót", marker="x", s=30, color=ORANGE, linewidth=1.6, zorder=3)
    ax.set_yticks(range(len(largest)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ticks = [1, 10, 60, 180, 360, 1440]
    ax.set_xticks(ticks, ["≤1 phút", "10 phút", "1 giờ", "3 giờ", "6 giờ", "24 giờ"])
    ax.minorticks_off()
    ax.set_xlabel("Thời gian từ bài đầu tiên của câu chuyện (thang log)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.01), ncol=3, fontsize=9)
    save(fig, "claim_story_timelines.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    predictions = pd.read_csv(RESULTS / "predictions.csv", dtype={"thread_id": str, "claim_thread_id": str})
    posts = load_posts(ROOT / "data/processed/pheme_processed.pkl")
    plot_pipeline()
    plot_ranking(predictions, metrics["protocol"]["base_rate"])
    plot_spread(metrics["spread"])
    extensions = json.loads((RESULTS / "extensions.json").read_text(encoding="utf-8"))
    plot_warnable(extensions["warnable"]["current"]["by_delay_hours"])
    plot_timelines(posts, predictions)


if __name__ == "__main__":
    main()
