"""Tầng 2: so khớp bài đăng với kho tin đã kiểm chứng (claim matching).

Người kiểm chứng xác minh một tin MỘT lần; mô-đun này tìm những bài khác có nội dung liên quan (cần người duyệt lọc tiếp).
Dùng chung cho experiments/run_claim_matching.py và demo/app.py.

  - Độ giống câu : trung bình cosine TF-IDF và cosine MiniLM (không cần huấn luyện).
  - NLI (tuỳ chọn): DeBERTa-v3 MNLI/FEVER/ANLI đọc cặp (tin đã kiểm chứng, bài đăng).
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.dataset import _parse_time
from src.data.veracity_labels import extract_veracity_label

EVENTS_5 = ("charliehebdo", "sydneysiege", "ferguson", "ottawashooting", "germanwings-crash")
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
FALSE, TRUE = 0, 1

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_SPACE_RE = re.compile(r"\s+")


def clean_claim_text(text: str) -> str:
    """Bỏ URL và @mention (không mang nội dung tin), gộp khoảng trắng."""
    s = _MENTION_RE.sub("", _URL_RE.sub("", str(text or "")))
    return _SPACE_RE.sub(" ", s).strip()


@dataclass
class Post:
    thread_id: str
    event: str
    text: str
    clean: str
    time: float
    veracity: int                 # 0 False, 1 True, 2 Unverified, -100 Non-rumour
    story: Optional[str]          # chỉ dùng để DỰNG KHO và CHẤM ĐIỂM, không đưa vào độ giống
    screen_name: str
    verified: bool
    followers: int
    reply_times: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))


def load_posts(pkl_path: str | Path) -> List[Post]:
    """Nạp các luồng 5 sự kiện PHEME có ít nhất 1 phản hồi (5,447 luồng)."""
    with open(pkl_path, "rb") as f:
        threads = pickle.load(f)

    posts: List[Post] = []
    for th in threads:
        if th.get("event") not in EVENTS_5 or not th.get("reactions"):
            continue
        src = th["source_tweet"]
        user = src.get("raw_user") or src.get("user") or {}
        veracity = int(extract_veracity_label(th))
        story = None
        if veracity >= 0:
            category = (th.get("annotation") or {}).get("category")
            story = f"{th['event']}|{category}"
        posts.append(Post(
            thread_id=str(th["thread_id"]),
            event=th["event"],
            text=str(src.get("text", "")),
            clean=clean_claim_text(src.get("text", "")),
            time=_parse_time(src.get("created_at")),
            veracity=veracity,
            story=story,
            screen_name=str(user.get("screen_name", "")),
            verified=bool(user.get("verified", False)),
            followers=int(user.get("followers_count") or 0),
            reply_times=np.array(sorted(_parse_time(r.get("created_at")) for r in th["reactions"])),
        ))
    return posts


def fact_checked_claims(posts: Sequence[Post]) -> List[int]:
    """Giả lập kho đã kiểm chứng: bài ĐẦU TIÊN của mỗi câu chuyện đã có kết luận False/True."""
    first: dict[str, int] = {}
    for i in np.argsort([p.time for p in posts], kind="stable"):
        story = posts[i].story
        if story is not None and story not in first:
            first[story] = int(i)
    return sorted(i for i in first.values() if posts[i].veracity in (FALSE, TRUE))


class MiniLMEncoder:
    """all-MiniLM-L6-v2 với mean pooling, trả về vector đã chuẩn hoá L2."""

    def __init__(self, device: Optional[str] = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MINILM_MODEL)
        self.model = AutoModel.from_pretrained(MINILM_MODEL).to(self.device).eval()

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = self.tokenizer(list(texts[i:i + batch_size]), padding=True, truncation=True,
                                       max_length=128, return_tensors="pt").to(self.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


class ClaimSimilarity:
    """Độ giống giữa các bài trong kho PHEME và một tập tin đã kiểm chứng.

    TF-IDF được fit trên toàn bộ bài gốc (không dùng nhãn) để có đủ từ vựng của mọi sự kiện.
    """

    def __init__(self, corpus: Sequence[str], corpus_embeddings: np.ndarray):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.corpus_tfidf = self.vectorizer.fit_transform(corpus)
        self.corpus_embeddings = corpus_embeddings

    def against(self, claim_texts: Sequence[str], claim_embeddings: np.ndarray) -> dict[str, np.ndarray]:
        """Trả về ma trận [số bài, số tin] cho 'tfidf', 'minilm' và 'combined'."""
        tfidf = (self.corpus_tfidf @ self.vectorizer.transform(claim_texts).T).toarray()
        minilm = np.clip(self.corpus_embeddings @ claim_embeddings.T, 0.0, 1.0)
        return {"tfidf": tfidf, "minilm": minilm, "combined": (tfidf + minilm) / 2.0}


class NLIScorer:
    """P(entailment), P(contradiction) cho từng cặp (premise, hypothesis)."""

    def __init__(self, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(self.device).eval()
        self.model = model.half() if self.device.startswith("cuda") else model
        labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
        self.columns = [labels["entailment"], labels["contradiction"]]

    def score(self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        if not len(premises):
            return np.zeros((0, 2), dtype=np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(premises), batch_size):
                batch = self.tokenizer(list(premises[i:i + batch_size]), list(hypotheses[i:i + batch_size]),
                                       padding=True, truncation=True, max_length=160,
                                       return_tensors="pt").to(self.device)
                out.append(torch.softmax(self.model(**batch).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)[:, self.columns].astype(np.float32)


def nearest_claim(similarity: np.ndarray, claim_times: np.ndarray, claim_ids: Sequence[int],
                  post_times: np.ndarray, delay: float = 0.0) -> np.ndarray:
    """Với mỗi bài, cột của tin giống nhất ĐÃ kiểm chứng xong tại thời điểm bài đăng (-1 nếu chưa có).

    delay: số giây từ lúc tin xuất hiện đến lúc có kết luận kiểm chứng.
    """
    available = (claim_times[None, :] + delay) <= post_times[:, None]
    for column, post_index in enumerate(claim_ids):
        available[post_index, column] = False      # bài không tự khớp với chính nó
    masked = np.where(available, similarity, -np.inf)
    best = masked.argmax(axis=1)
    best[~available.any(axis=1)] = -1
    return best


def similarity_without_event_mean(post_embeddings: np.ndarray, claim_embeddings: np.ndarray, post_events: np.ndarray,
                                  post_times: np.ndarray, shrink: float = 20.0) -> np.ndarray:
    """Cosine MiniLM sau khi bớt phần nội dung chung của sự kiện, trả về [số bài, số tin].

    Hai bài về cùng một vụ luôn khá giống nhau dù nói hai tin khác nhau. Với mỗi bài, vector trung bình của các bài
    CÙNG SỰ KIỆN đã đăng tới lúc đó (không dùng bài đăng sau, không dùng nhãn) được trừ khỏi cả bài lẫn tin rồi mới so.
    `shrink` kéo trung bình về 0 khi sự kiện mới có ít bài: chia cho (số bài + shrink).
    """
    posts, claims = post_embeddings.astype(np.float64), claim_embeddings.astype(np.float64)
    claim_norm2 = (claims ** 2).sum(1)
    out = np.zeros((len(posts), len(claims)))
    for event in np.unique(post_events):
        index = np.flatnonzero(post_events == event)
        index = index[np.argsort(post_times[index], kind="stable")]
        x = posts[index]
        mean = np.cumsum(x, axis=0) / (np.arange(1, len(index) + 1) + shrink)[:, None]
        mean2, x_mean, claim_mean = (mean ** 2).sum(1), (x * mean).sum(1), mean @ claims.T
        dot = x @ claims.T - x_mean[:, None] - claim_mean + mean2[:, None]
        x_norm = np.sqrt(np.maximum((x ** 2).sum(1) - 2 * x_mean + mean2, 1e-12))
        c_norm = np.sqrt(np.maximum(claim_norm2[None, :] - 2 * claim_mean + mean2[:, None], 1e-12))
        out[index] = dot / (x_norm[:, None] * c_norm)
    return np.clip(out, 0.0, 1.0)


def flag_from_checked(similarity: np.ndarray, checked: np.ndarray, checked_is_false: np.ndarray,
                      threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Người kiểm chứng đã xem các bài `checked`; gắn cờ những bài CHƯA xem mà bài đã xem giống nhất là tin sai.

    similarity: ma trận vuông giữa các bài của một sự kiện. Trả về (cờ của từng bài, chỉ số bài đã xem giống nhất).
    """
    to_checked = similarity[:, checked]
    best = to_checked.argmax(axis=1)
    flag = checked_is_false[best] & (to_checked[np.arange(len(similarity)), best] >= threshold)
    flag[checked] = False
    return flag, checked[best]
