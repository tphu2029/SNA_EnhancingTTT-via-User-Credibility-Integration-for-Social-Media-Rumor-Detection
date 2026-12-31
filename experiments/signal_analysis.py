"""Tín hiệu nào giúp phát hiện tin sai? Tin sai so với mọi bài còn lại, giấu từng sự kiện (LOEO).

Chạy ở thư mục gốc dự án:  python experiments/signal_analysis.py
Cấu hình cố định, không tinh chỉnh theo sự kiện thử; báo cáo đủ mọi dòng, không chọn riêng dòng đẹp.
LightGBM được thêm sau lần chạy đầu với hồi quy logistic (ghi rõ điều này khi viết báo cáo).
Khoảng tin cậy 95%: bootstrap theo câu chuyện, trong từng sự kiện, tách câu chuyện tin sai và phần còn lại.
Mô hình không huấn luyện lại trong bootstrap, nên khoảng này chỉ phản ánh độ bất định của tập thử.

Giới hạn cần ghi: đặc trưng phản hồi dùng toàn bộ phản hồi (trừ khi đặt --cutoff-minutes);
số follower/bài đăng là giá trị lúc thu thập dữ liệu, không chắc là lúc đăng.

Kết quả ghi vào results/signal_analysis/ (không đụng tới kết quả cũ).
"""
import argparse
import hashlib
import json
import pickle
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.data.misinfo_features import TOPOLOGY_NAMES, USER_CRED_NAMES, extract_misinfo_thread_features
from src.data.veracity_labels import extract_misinformation_binary_label

warnings.filterwarnings("ignore")
EVENTS = ["charliehebdo", "ferguson", "germanwings-crash", "ottawashooting", "sydneysiege"]
TIME_NAMES = ["log_first_reply_min", "log_median_reply_min", "log_duration_min", "reply_velocity_per_hr"]


def encode(texts, model_name):
    """Vector câu (mean pooling, chuẩn hoá L2) bằng mô hình có sẵn, không huấn luyện thêm."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Mã hoá {len(texts):,} bài bằng {model_name} trên {device}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
    return np.vstack(out)


def story_id(t):
    """Giống src/models/claim_matcher.py; bài không thuộc câu chuyện nào là một cụm riêng."""
    category = (t.get("annotation") or {}).get("category")
    return f"{t['event']}|{category}" if category else f"single|{t['thread_id']}"


def cluster_bootstrap(preds, y, event, story, n_boot, seed=42):
    """Trả về {tên: mảng n_boot AUROC trung bình 5 sự kiện}; mọi mô hình dùng chung mẫu (so cặp)."""
    rng = np.random.default_rng(seed)
    strata = []
    for ev in EVENTS:
        in_ev = np.flatnonzero(event == ev)
        groups = {}
        for i in in_ev:
            groups.setdefault(story[i], []).append(i)
        clusters = [np.array(v) for v in groups.values()]
        pos = [c for c in clusters if y[c].any()]
        neg = [c for c in clusters if not y[c].any()]
        strata.append((pos, neg))
    draws = {n: np.zeros(n_boot) for n in preds}
    for b in range(n_boot):
        for pos, neg in strata:
            idx = np.concatenate([g[j] for g in (pos, neg) for j in rng.integers(0, len(g), len(g))])
            for n, p in preds.items():
                draws[n][b] += roc_auc_score(y[idx], p[idx]) / len(EVENTS)
    return draws


def permutation_p(Xtr_te, y, event, observed, n_perm):
    """Kiểm định hoán vị: xáo nhãn trong từng sự kiện, huấn luyện lại, p = tỷ lệ lần xáo đạt >= kết quả thật."""
    hits = 0
    for seed in range(n_perm):
        rng = np.random.default_rng(seed)
        yp = y.copy()
        for ev in EVENTS:
            yp[event == ev] = rng.permutation(y[event == ev])
        scores = []
        for ev, (Xtr, Xte) in zip(EVENTS, Xtr_te):
            m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Xtr, yp[event != ev])
            scores.append(roc_auc_score(yp[event == ev], m.predict_proba(Xte)[:, 1]))
        hits += np.mean(scores) >= observed
    return (1 + hits) / (1 + n_perm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/pheme_processed.pkl")
    ap.add_argument("--out", default="results/signal_analysis")
    ap.add_argument("--no-deep", action="store_true", help="bỏ MiniLM và MPNet (không cần tải mô hình)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--cutoff-minutes", type=float, default=None,
                    help="chỉ dùng phản hồi trong N phút đầu (nên đặt --out khác)")
    ap.add_argument("--shuffle-labels", action="store_true",
                    help="phép kiểm rò rỉ: xáo nhãn trong từng sự kiện, AUROC phải quanh 0.5")
    ap.add_argument("--permutations", type=int, default=100,
                    help="số lần xáo nhãn cho kiểm định hoán vị (chỉ các mô hình hồi quy logistic); 0 để bỏ")
    args = ap.parse_args()

    with open(args.data, "rb") as f:
        data = pickle.load(f)
    threads = [t for t in data if t["event"] in EVENTS and len(t.get("reactions", [])) >= 1]
    y = np.array([extract_misinformation_binary_label(t) for t in threads])
    event = np.array([t["event"] for t in threads])
    story = np.array([story_id(t) for t in threads])
    print(f"{len(threads):,} luồng, {y.sum()} thuộc tin sai")
    assert (len(threads), int(y.sum())) == (5447, 360), "Số luồng khác báo cáo, kiểm lại dữ liệu"
    if args.shuffle_labels:
        rng = np.random.default_rng(0)
        for ev in EVENTS:
            y[event == ev] = rng.permutation(y[event == ev])

    text = pd.Series([t["source_tweet"]["text"] for t in threads]).str.replace(r"https?://\S+|@\w+", " ", regex=True)
    sna = np.stack([extract_misinfo_thread_features(t, include_nli=False, cutoff_minutes=args.cutoff_minutes)
                    for t in threads])
    names = list(USER_CRED_NAMES) + list(TOPOLOGY_NAMES)
    assert np.abs(sna[:, :len(USER_CRED_NAMES)]).sum() > 0, "Đặc trưng người đăng toàn số 0"
    user = [names.index(n) for n in USER_CRED_NAMES]
    timing = [names.index(n) for n in TIME_NAMES]
    shape = [names.index(n) for n in TOPOLOGY_NAMES if n not in TIME_NAMES]

    dense = {}
    if not args.no_deep:
        dense["Chữ: MiniLM"] = encode(text.tolist(), "sentence-transformers/all-MiniLM-L6-v2")
        dense["Chữ: MPNet"] = encode(text.tolist(), "sentence-transformers/all-mpnet-base-v2")
    bert = ROOT / "data/processed/text_embeddings_bert.pt"
    if not args.no_deep and bert.exists():
        import torch
        emb = torch.load(bert, map_location="cpu", weights_only=False)
        dense["Chữ: BERT"] = np.stack([np.asarray(emb[str(t["source_tweet"]["id"])], dtype=np.float32).reshape(-1)
                                       for t in threads])

    def lr(Xtr, ytr, Xte):
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]

    preds, matrices = {}, {}
    for ev in EVENTS:
        te = event == ev
        tr = ~te
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Ttr, Tte = v.fit_transform(text[tr]), v.transform(text[te])
        p = {"Chữ: TF-IDF": lr(Ttr, y[tr], Tte)}
        matrices.setdefault("Chữ: TF-IDF", []).append((Ttr, Tte))
        for name, X in dense.items():
            p[name] = lr(X[tr], y[tr], X[te])
            matrices.setdefault(name, []).append((X[tr], X[te]))
        s = StandardScaler().fit(sna[tr])
        Z = s.transform(sna)
        for name, cols in [("Người đăng và người phản hồi", user), ("Hình dạng cây", shape),
                           ("Thời gian phản hồi", timing), ("Toàn bộ mạng xã hội", user + shape + timing)]:
            p[name] = lr(Z[tr][:, cols], y[tr], Z[te][:, cols])
            matrices.setdefault(name, []).append((Z[tr][:, cols], Z[te][:, cols]))
            gbm = LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.03, min_child_samples=30,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                 random_state=42, n_jobs=1, verbose=-1)
            p[name + " (LightGBM)"] = gbm.fit(sna[tr][:, cols], y[tr]).predict_proba(sna[te][:, cols])[:, 1]
        # Gộp muộn: trung bình xác suất của mô hình chữ và mô hình mạng xã hội (tỷ lệ cố định 50/50)
        p["Gộp: TF-IDF + mạng xã hội"] = (p["Chữ: TF-IDF"] + p["Toàn bộ mạng xã hội"]) / 2
        p["Gộp: TF-IDF + mạng xã hội (LightGBM)"] = (p["Chữ: TF-IDF"] + p["Toàn bộ mạng xã hội (LightGBM)"]) / 2
        for name, pr in p.items():
            preds.setdefault(name, np.zeros(len(y)))[te] = pr
        print("xong sự kiện", ev)

    rows = []
    for name, pr in preds.items():
        for ev in EVENTS:
            te = event == ev
            yt, pt = y[te], pr[te]
            top = np.argsort(-pt, kind="stable")[: round(0.1 * te.sum())]
            rows.append({"tin_hieu": name, "su_kien": ev, "auroc": roc_auc_score(yt, pt),
                         "ap": average_precision_score(yt, pt), "recall_top10": yt[top].sum() / yt.sum()})
    r = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "per_event.csv", index=False, encoding="utf-8-sig")
    mean = r.groupby("tin_hieu", sort=False)[["auroc", "ap", "recall_top10"]].mean()
    base = r[r.tin_hieu == "Chữ: TF-IDF"].set_index("su_kien").auroc
    mean["so_su_kien_hon_TFIDF"] = [int((r[r.tin_hieu == n].set_index("su_kien").auroc > base).sum()) for n in mean.index]
    print("Đang bootstrap (vài phút)...")
    draws = cluster_bootstrap(preds, y, event, story, args.n_boot)
    for n in mean.index:
        mean.loc[n, ["auroc_lo", "auroc_hi"]] = np.percentile(draws[n], [2.5, 97.5])
        diff = draws[n] - draws["Chữ: TF-IDF"]
        mean.loc[n, ["hon_TFIDF_lo", "hon_TFIDF_hi"]] = np.percentile(diff, [2.5, 97.5])
    if args.permutations:
        print(f"Đang kiểm định hoán vị ({args.permutations} lần mỗi mô hình)...")
        for n, m in matrices.items():
            mean.loc[n, "p_hoan_vi"] = permutation_p(m, y, event, mean.loc[n, "auroc"], args.permutations)
            print("  xong", n)
    saved = pd.DataFrame({"thread_id": [str(t["thread_id"]) for t in threads], "event": event, "story": story, "y": y})
    for n, p in preds.items():
        saved[n] = p
    saved.to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    import lightgbm, sklearn
    digest = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    (out / "config.json").write_text(json.dumps({
        "args": vars(args), "data_sha256": digest, "python": platform.python_version(),
        "numpy": np.__version__, "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
        "so_cau_chuyen_tin_sai": int(len(set(story[y == 1])))}, ensure_ascii=False, indent=2), encoding="utf-8")
    mean.round(4).to_csv(out / "summary.csv", encoding="utf-8-sig")
    print("\nTrung bình 5 sự kiện (đoán bừa: AUROC 0.5)")
    print(mean.round(3).to_string())


if __name__ == "__main__":
    main()
