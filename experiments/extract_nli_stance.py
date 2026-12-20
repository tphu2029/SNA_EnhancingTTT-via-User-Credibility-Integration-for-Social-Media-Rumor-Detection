"""Trích xuất tín hiệu NLI Crowd-Debunking cho từng cặp (phản hồi, bài gốc) trên PHEME.

Sử dụng mô hình Natural Language Inference (NLI) tiền huấn luyện (zero-shot, KHÔNG rò rỉ dữ liệu PHEME),
mặc định: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (đã học sẵn trên MNLI + FEVER fact-checking + ANLI).

Chiều suy luận NLI:
  - Premise    = nội dung bài phản hồi (reply_i)
  - Hypothesis = nội dung bài đăng gốc (source_tweet)
  Nếu phản hồi nói "No, police confirmed this is fake", nó MÂU THUẪN (Contradiction) với bài gốc.
  Nếu phản hồi nói "Confirmed by BBC", nó CỦNG CỐ (Entailment) bài gốc.

Đầu ra gọn (~2-3 MB) lưu tại data/processed/nli_stance_scores.pt:
  {
    "model_name": "...",
    "order": ("entailment", "contradiction", "neutral"),
    "scores": {reply_id_str: tensor([p_entail, p_contradict, p_neutral], dtype=float16)}
  }

Hỗ trợ chia shard chạy song song trên 2 GPU T4 Kaggle (~4-6 phút cho toàn bộ ~97k cặp):
  GPU 0: CUDA_VISIBLE_DEVICES=0 python experiments/extract_nli_stance.py --shard_idx 0 --num_shards 2
  GPU 1: CUDA_VISIBLE_DEVICES=1 python experiments/extract_nli_stance.py --shard_idx 1 --num_shards 2
  Gộp  : python experiments/extract_nli_stance.py --merge_shards --num_shards 2
"""
import argparse
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def clean_tweet_for_nli(text: str) -> str:
    """Làm sạch nhẹ URL/khoảng trắng thừa nhưng giữ nguyên @mention ngữ nghĩa, phủ định và dấu câu."""
    if not text:
        return ""
    s = _URL_RE.sub("", str(text))
    s = _SPACE_RE.sub(" ", s).strip()
    return s if s else "empty"


def resolve_nli_label_indices(id2label: Dict[int, str]) -> Tuple[int, int, int]:
    """Tự động dò vị trí (entailment_idx, contradiction_idx, neutral_idx) từ config.id2label của bất kỳ model NLI nào."""
    ent_idx = con_idx = neu_idx = None
    for idx, raw_lbl in id2label.items():
        lbl = str(raw_lbl).strip().lower()
        i = int(idx)
        if "entail" in lbl:
            ent_idx = i
        elif "contra" in lbl:
            con_idx = i
        elif "neut" in lbl:
            neu_idx = i
    if None in (ent_idx, con_idx, neu_idx):
        raise ValueError(f"Không nhận diện đủ 3 nhãn entailment/contradiction/neutral trong id2label={id2label}")
    return ent_idx, con_idx, neu_idx


def collect_reaction_pairs(threads: List[dict], rumours_only: bool = False) -> List[Tuple[str, str, str]]:
    """Thu thập danh sách (reply_id, premise=reply_text, hypothesis=source_text) duy nhất."""
    pairs: List[Tuple[str, str, str]] = []
    seen = set()
    for th in threads:
        if rumours_only and int(th.get("label", 0)) != 1:
            continue
        src_text = clean_tweet_for_nli(th.get("source_tweet", {}).get("text", ""))
        for r in th.get("reactions", []):
            rid = str(r.get("id", ""))
            if not rid or rid in seen:
                continue
            seen.add(rid)
            r_text = clean_tweet_for_nli(r.get("text", ""))
            pairs.append((rid, r_text, src_text))
    return pairs


def shard_output_path(base_out: Path, shard_idx: int, num_shards: int) -> Path:
    if num_shards <= 1:
        return base_out
    return base_out.with_name(f"{base_out.stem}.shard{shard_idx}of{num_shards}{base_out.suffix}")


def parse_args():
    parser = argparse.ArgumentParser(description="Trích xuất NLI Crowd-Debunking scores cho PHEME")
    parser.add_argument("--data_path", type=str, default=str(ROOT / "data/processed/pheme_processed.pkl"))
    parser.add_argument("--output_path", type=str, default=str(ROOT / "data/processed/nli_stance_scores.pt"))
    parser.add_argument(
        "--model_name",
        type=str,
        default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        help="Mô hình NLI tiền huấn luyện trên HuggingFace (mặc định DeBERTa-v3-base-mnli-fever-anli)",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--rumours_only", action="store_true", default=False,
                        help="Chỉ trích xuất cho các luồng Rumour (~31k cặp thay vì ~97k cặp)")
    parser.add_argument("--shard_idx", type=int, default=0, help="Chỉ số shard hiện tại (0 .. num_shards-1)")
    parser.add_argument("--num_shards", type=int, default=1, help="Tổng số shard chạy song song trên nhiều GPU")
    parser.add_argument("--merge_shards", action="store_true", default=False,
                        help="Gộp tất cả các file shard thành 1 file output_path duy nhất")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def merge_all_shards(output_path: Path, num_shards: int):
    merged_scores: Dict[str, torch.Tensor] = {}
    model_name = None
    for s in range(num_shards):
        sp = shard_output_path(output_path, s, num_shards)
        if not sp.exists():
            raise FileNotFoundError(f"Thiếu shard file: {sp}")
        payload = torch.load(sp, map_location="cpu", weights_only=False)
        model_name = payload.get("model_name", model_name)
        merged_scores.update(payload["scores"])
        print(f"  [MERGE] {sp.name}: {len(payload['scores']):,} pairs")

    out_payload = {
        "model_name": model_name,
        "order": ("entailment", "contradiction", "neutral"),
        "scores": merged_scores,
    }
    os.makedirs(output_path.parent, exist_ok=True)
    torch.save(out_payload, output_path)
    sz_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Đã gộp {len(merged_scores):,} NLI pairs -> {output_path} ({sz_mb:.2f} MB)")


def main():
    args = parse_args()
    out_path = Path(args.output_path)

    if args.merge_shards:
        merge_all_shards(out_path, args.num_shards)
        return

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print("=" * 80)
    print(f" TRÍCH XUẤT NLI CROWD-DEBUNKING: {args.model_name}")
    print("=" * 80)
    device = torch.device(args.device)
    print(f"Device: {device} | Shard: {args.shard_idx + 1}/{args.num_shards} | Batch: {args.batch_size}")

    with open(args.data_path, "rb") as f:
        threads = pickle.load(f)

    all_pairs = collect_reaction_pairs(threads, rumours_only=args.rumours_only)
    # Chia shard đều theo chỉ số modulo để cân bằng độ dài giữa các GPU
    shard_pairs = [p for idx, p in enumerate(all_pairs) if idx % args.num_shards == args.shard_idx]
    # Sắp xếp theo tổng độ dài ký tự để giảm padding và tăng tốc 2x trên GPU
    shard_pairs.sort(key=lambda x: len(x[1]) + len(x[2]))
    print(f"Tổng cặp phản hồi: {len(all_pairs):,} | Shard này xử lý: {len(shard_pairs):,} cặp.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name).to(device)
    model.eval()

    ent_idx, con_idx, neu_idx = resolve_nli_label_indices(model.config.id2label)
    print(f"Label mapping: entail={ent_idx}, contradict={con_idx}, neutral={neu_idx} ({model.config.id2label})")

    scores: Dict[str, torch.Tensor] = {}
    t0 = time.time()
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for start in tqdm(range(0, len(shard_pairs), args.batch_size), desc=f"NLI Shard {args.shard_idx}"):
            batch = shard_pairs[start : start + args.batch_size]
            rids = [b[0] for b in batch]
            premises = [b[1] for b in batch]
            hypotheses = [b[2] for b in batch]

            enc = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits

            probs = torch.softmax(logits.float(), dim=-1).cpu()
            ordered = torch.stack([probs[:, ent_idx], probs[:, con_idx], probs[:, neu_idx]], dim=-1).to(torch.float16)
            for rid, vec in zip(rids, ordered):
                scores[rid] = vec

    elapsed = time.time() - t0
    save_path = shard_output_path(out_path, args.shard_idx, args.num_shards)
    os.makedirs(save_path.parent, exist_ok=True)
    torch.save(
        {
            "model_name": args.model_name,
            "order": ("entailment", "contradiction", "neutral"),
            "scores": scores,
        },
        save_path,
    )
    sz_mb = save_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Xong shard {args.shard_idx + 1}/{args.num_shards}: {len(scores):,} pairs trong {elapsed:.1f}s -> {save_path} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    main()
