"""
Ai có thể đã lấy tin từ ai? Phân tích đồ thị follow + retweet cho các luồng PHEME v5 có dữ liệu này.

Cần: data/raw/pheme_rumour_scheme/scheme.tar.bz2
     (https://figshare.com/articles/dataset/PHEME_rumour_scheme_dataset_journalism_use_case/2068650)
Chạy: python experiments/analyze_diffusion.py
Ghi:  results/diffusion/{threads.csv, summary.json}, results/figures/diffusion_{paths,example}.png
Chỉ ghi số liệu gộp theo luồng, không ghi id hay tên tài khoản.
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

from src.data.diffusion import load_cascades, top_bridge_cover, trace_paths  # noqa: E402
from src.models.claim_matcher import load_posts  # noqa: E402

ARCHIVE = ROOT / "data" / "raw" / "pheme_rumour_scheme" / "scheme.tar.bz2"
RESULTS = ROOT / "results" / "diffusion"
FIGURES = ROOT / "results" / "figures"

GROUPS = {"Tin sai": 0, "Tin đúng": 1, "Chưa xác minh": 2}
MIN_RETWEETERS = 10      # dưới mức này tỷ lệ phần trăm quá nhiễu
MIN_EXAMPLE = 50         # luồng ví dụ cần đủ lớn để nhìn ra cấu trúc
BOOTSTRAP = 5000
METRICS = ["direct", "relayed", "outside", "max_depth", "bridge3"]

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8b8b8"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
KINDS = [("direct", "Follow người đăng gốc", BLUE), ("relayed", "Qua người đã đăng lại", ORANGE),
         ("outside", "Không rõ đường", GRAY)]

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#bbbbbb",
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def thread_table(cascades: dict, posts: dict) -> pd.DataFrame:
    rows = []
    for thread_id, cascade in sorted(cascades.items()):
        post = posts[thread_id]
        paths = trace_paths(cascade["source"], cascade["retweeters"], cascade["follows"])
        size = len(paths)
        in_file = {user for edge in cascade["follows"] for user in edge}
        depths = [p["depth"] for p in paths if p["depth"] is not None]
        row = {"thread_id": thread_id, "event": post.event, "veracity": post.veracity, "story": post.story,
               "retweeters": size, "source_followers": cascade["source_followers"],
               "collected_share": min(size / max(cascade["retweet_count"], 1), 1.0),
               "no_follow_data": sum(p["user"] not in in_file for p in paths) / max(size, 1)}
        for kind, _, _ in KINDS:
            row[kind] = sum(p["kind"] == kind for p in paths) / max(size, 1)
        row["max_depth"] = max(depths, default=0)
        row["bridge3"] = top_bridge_cover(paths, k=3)
        rows.append(row)
    return pd.DataFrame(rows)


def story_bootstrap(table: pd.DataFrame, metric: str, seed: int = 42) -> dict:
    """Chênh lệch trung bình (tin sai - tin đúng), lấy mẫu lại theo câu chuyện."""
    rng = np.random.default_rng(seed)
    samples = []
    for code in (GROUPS["Tin sai"], GROUPS["Tin đúng"]):
        group = table[table.veracity == code].groupby("story")[metric].agg(["sum", "count"]).to_numpy()
        picks = rng.integers(0, len(group), size=(BOOTSTRAP, len(group)))
        samples.append(group[picks, 0].sum(1) / group[picks, 1].sum(1))
    difference = samples[0] - samples[1]
    observed = (table[table.veracity == 0][metric].mean() - table[table.veracity == 1][metric].mean())
    low, high = np.percentile(difference, [2.5, 97.5])
    return {"difference": float(observed), "ci95": [float(low), float(high)]}


def plot_paths(table: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    names = list(GROUPS)
    for row, name in enumerate(names):
        group = table[table.veracity == GROUPS[name]]
        left = 0.0
        for kind, label, color in KINDS:
            value = group[kind].mean() * 100
            ax.barh(row, value, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5,
                    label=label if row == 0 else None)
            if value >= 6:
                ax.text(left + value / 2, row, f"{value:.0f}%", ha="center", va="center", fontsize=9, color=INK)
            left += value
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} ({(table.veracity == GROUPS[n]).sum()} luồng)" for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Tỷ lệ người retweet (trung bình theo luồng, %)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=9, handlelength=1.2)
    fig.savefig(FIGURES / "diffusion_paths.png")
    plt.close(fig)


def radial_positions(source: str, paths: list) -> dict:
    """Nguồn ở tâm; mỗi bước chuyển tiếp ra xa thêm một vòng; góc chia theo số người phía sau."""
    connected = [p for p in paths if p["depth"] is not None]
    children = {}
    for path in connected:
        parent = path["parent"]
        if path["kind"] == "relayed":  # để vẽ cây: chọn người chuyển tiếp nông nhất, gần thời điểm nhất
            candidates = {q["user"]: q["depth"] for q in connected}
            options = [v for v in path["bridges"] if candidates.get(v) == path["depth"] - 1]
            parent = options[-1] if options else parent
        children.setdefault(parent, []).append(path["user"])

    def leaves(node):
        return sum(leaves(c) for c in children.get(node, [])) or 1

    positions = {source: (0.0, 0.0)}

    def place(node, start, end, level):
        total = sum(leaves(c) for c in children.get(node, []))
        angle = start
        for child in sorted(children.get(node, []), key=leaves, reverse=True):
            span = (end - start) * leaves(child) / total
            middle = angle + span / 2
            positions[child] = (level * np.cos(middle), level * np.sin(middle))
            place(child, angle, angle + span, level + 1)
            angle += span

    place(source, 0.0, 2 * np.pi, 1)
    return positions, children


def plot_example(table: pd.DataFrame, cascades: dict):
    """Vẽ luồng tin sai (>= MIN_EXAMPLE người) có thành phần ba nhóm gần trung bình của tin sai nhất."""
    false = table[table.veracity == 0]
    kinds = [kind for kind, _, _ in KINDS]
    distance = ((false[kinds] - false[kinds].mean()) ** 2).sum(axis=1)
    chosen = false.loc[distance[false.retweeters >= MIN_EXAMPLE].idxmin()]
    cascade = cascades[chosen.thread_id]
    paths = trace_paths(cascade["source"], cascade["retweeters"], cascade["follows"])
    positions, children = radial_positions(cascade["source"], paths)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for parent, kids in children.items():
        for kid in kids:
            ax.plot(*zip(positions[parent], positions[kid]), color="#cccccc", linewidth=0.7, zorder=1)

    others = [p for p in paths if p["user"] not in positions]
    radius = max((np.hypot(*xy) for xy in positions.values()), default=1.0) + 0.9
    for i, path in enumerate(others):
        angle = 2 * np.pi * i / max(len(others), 1)
        positions[path["user"]] = (radius * np.cos(angle), radius * np.sin(angle))

    for kind, label, color in KINDS:
        points = [positions[p["user"]] for p in paths if p["kind"] == kind]
        if points:
            ax.scatter(*zip(*points), s=26, color=color, edgecolor="white", linewidth=0.6, zorder=2,
                       label=f"{label} ({len(points)})")
    ax.scatter(0, 0, s=150, marker="D", color=INK, zorder=3, label="Người đăng gốc")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=9)
    fig.savefig(FIGURES / "diffusion_example.png")
    plt.close(fig)
    return {"retweeters": int(chosen.retweeters), "max_depth": int(chosen.max_depth), "event": chosen.event,
            **{kind: float(chosen[kind]) for kind in kinds}}


def main():
    posts = {p.thread_id: p for p in load_posts(ROOT / "data/processed/pheme_processed.pkl")}
    cascades = load_cascades(ARCHIVE, posts)
    table = thread_table(cascades, posts)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "threads.csv", index=False, encoding="utf-8")

    used = table[table.retweeters >= MIN_RETWEETERS]
    summary = {
        "threads_with_data": int(len(table)),
        "threads_used": int(len(used)),
        "min_retweeters": MIN_RETWEETERS,
        "counts_by_veracity_code": {str(k): int(v) for k, v in table.veracity.value_counts().items()},
        "no_follow_data_mean": float(used.no_follow_data.mean()),
        "collected_share_median": float(used.collected_share.median()),
        "groups": {},
        "false_minus_true": {m: story_bootstrap(used, m) for m in METRICS},
    }
    for name, code in GROUPS.items():
        group = used[used.veracity == code]
        summary["groups"][name] = {
            "threads": int(len(group)), "stories": int(group.story.nunique()),
            "median_retweeters": float(group.retweeters.median()),
            "median_source_followers": float(group.source_followers.median()),
            **{m: float(group[m].mean()) for m in METRICS},
        }
    plot_paths(used)
    summary["example"] = plot_example(used, cascades)
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
