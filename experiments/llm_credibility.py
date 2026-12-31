"""LLM chấm độ đáng tin của bài gốc (zero-shot, không huấn luyện), so với TF-IDF của signal_analysis.py.

Chạy từ thư mục gốc repo, sau experiments/signal_analysis.py:
    pip install bitsandbytes accelerate
    python experiments/llm_credibility.py --limit 20     # chạy thử 20 bài
    python experiments/llm_credibility.py                # chạy đủ 5,447 bài

Điểm = P("Yes") / (P("Yes") + P("No")) ở token trả lời đầu tiên. Câu lệnh cố định trước khi xem
kết quả. LLM có thể đã biết các sự kiện 2014-2015 này từ dữ liệu huấn luyện của nó.
"""
import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from signal_analysis import EVENTS, cluster_bootstrap  # noqa: E402

SYSTEM = "You are a careful fact-checking assistant."
PROMPT = ('Tweet posted during a breaking news event:\n"{text}"\n\n'
          "Is this tweet likely to be spreading false or misleading information? Answer with one word: Yes or No.")


def clean(text):
    return re.sub(r"https?://\S+|@\w+", " ", text).strip()


def score(ids, texts, model_name, batch_size, cache):
    """Chấm các bài chưa có trong cache; ghi ra đĩa sau mỗi lô nên dừng giữa chừng vẫn chạy tiếp được."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    done = pd.read_csv(cache, dtype={"thread_id": str}) if cache.exists() else pd.DataFrame(columns=["thread_id", "p_llm"])
    seen = set(done.thread_id)
    todo = [(i, t) for i, t in zip(ids, texts) if i not in seen]
    if not todo:
        return done
    assert torch.cuda.is_available(), "Không thấy GPU CUDA"
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant, device_map={"": 0}).eval()
    yes, no = tok.encode("Yes", add_special_tokens=False), tok.encode("No", add_special_tokens=False)
    assert len(yes) == 1 and len(no) == 1, "Yes/No phải là một token"
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        chats = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(text=t)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, t in batch]
        enc = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, [yes[0], no[0]]].float()
        p = torch.softmax(logits, dim=1)[:, 0].cpu().numpy()
        new = pd.DataFrame({"thread_id": [i for i, _ in batch], "p_llm": p})
        new.to_csv(cache, mode="a", header=not cache.exists(), index=False)
        done = pd.concat([done, new], ignore_index=True)
        print(f"\r{start + len(batch):,}/{len(todo):,}", end="", flush=True)
    print()
    return done


def evaluate(pred, out, n_boot):
    y, event, story = pred.y.values, pred.event.values, pred.story.values
    models = {"Chữ: TF-IDF": pred["Chữ: TF-IDF"].values,
              "LLM chấm độ đáng tin": pred.p_llm.values.astype(float),
              "Gộp: TF-IDF + LLM": (pred["Chữ: TF-IDF"].values + pred.p_llm.values.astype(float)) / 2}
    draws = cluster_bootstrap(models, y, event, story, n_boot)
    per_event, rows = [], []
    for name, p in models.items():
        for ev in EVENTS:
            yt, pt = y[event == ev], p[event == ev]
            top = np.argsort(-pt, kind="stable")[: round(0.1 * len(yt))]
            per_event.append({"tin_hieu": name, "su_kien": ev, "auroc": roc_auc_score(yt, pt),
                              "ap": average_precision_score(yt, pt), "recall_top10": yt[top].sum() / yt.sum()})
        mine = pd.DataFrame(per_event).query("tin_hieu == @name")
        lo, hi = np.percentile(draws[name], [2.5, 97.5])
        dlo, dhi = np.percentile(draws[name] - draws["Chữ: TF-IDF"], [2.5, 97.5])
        rows.append({"tin_hieu": name, "auroc": mine.auroc.mean(), "ap": mine.ap.mean(),
                     "recall_top10": mine.recall_top10.mean(), "auroc_lo": lo, "auroc_hi": hi,
                     "hon_TFIDF_lo": dlo, "hon_TFIDF_hi": dhi})
    pd.DataFrame(per_event).to_csv(out / "per_event.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--data", default="data/processed/pheme_processed.pkl")
    ap.add_argument("--out", default="results/llm_credibility")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="chỉ chấm thử N bài, không đánh giá")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv("results/signal_analysis/predictions.csv", encoding="utf-8-sig", dtype={"thread_id": str})
    with open(args.data, "rb") as f:
        source = {str(t["thread_id"]): clean(t["source_tweet"]["text"]) for t in pickle.load(f)}
    ids = pred.thread_id.tolist()[: args.limit]
    cache = out / ("scores_test.csv" if args.limit else "scores.csv")
    scores = score(ids, [source[i] for i in ids], args.model, args.batch_size, cache)
    if args.limit:
        print(scores.describe().to_string(), "\nChạy thử xong.")
        return
    pred["p_llm"] = pred.thread_id.map(dict(zip(scores.thread_id, scores.p_llm)))
    assert pred.p_llm.notna().all(), "thiếu điểm LLM cho một số bài"
    (out / "config.json").write_text(json.dumps(
        {"args": vars(args), "system": SYSTEM, "prompt": PROMPT, "quantization": "4bit-nf4"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    evaluate(pred, out, args.n_boot)


if __name__ == "__main__":
    main()
