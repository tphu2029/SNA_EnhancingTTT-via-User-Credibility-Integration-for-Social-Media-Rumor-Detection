import re
from functools import lru_cache
from typing import Tuple

import numpy as np

STANCE_NAMES: Tuple[str, ...] = ("support", "deny", "query", "comment")
STANCE_DIM = len(STANCE_NAMES)
SOURCE_STANCE = (1.0, 0.0, 0.0, 0.0)

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")

_DENY = re.compile(
    r"\b(fake|hoax|false|untrue|not true|isn'?t true|is not true|not real|isn'?t real|"
    r"lie|lies|lying|liar|debunk\w*|bs|bullshit|misinformation|disinformation|"
    r"no evidence|nonsense|didn'?t happen|doesn'?t exist|wrong)\b",
    re.I,
)
_QUERY_PHRASE = re.compile(
    r"\b(is (?:this|it|that) (?:true|real|confirmed)|any (?:proof|evidence|source)s?|"
    r"can (?:you|anyone|someone) confirm|unconfirmed|not confirmed|source please|link please)\b",
    re.I,
)
_SUPPORT = re.compile(
    r"\b(confirmed|confirms|can confirm|indeed|agree|agreed|exactly|correct|"
    r"official(?:ly)?|verified|true|yes|yep)\b",
    re.I,
)


def _clean(text: str) -> str:
    text = _URL.sub(" ", text or "")
    text = _MENTION.sub(" ", text)
    return text.strip()


@lru_cache(maxsize=300000)
def _stance_tuple(text: str) -> Tuple[float, float, float, float]:
    t = _clean(text)
    deny = bool(_DENY.search(t))
    query = ("?" in t) or bool(_QUERY_PHRASE.search(t))
    support = bool(_SUPPORT.search(t)) and not deny and not query
    comment = not (deny or query or support)
    return (float(support), float(deny), float(query), float(comment))


def stance_vector(text: str, is_source: bool = False) -> np.ndarray:
    """Vector thai do [support, deny, query, comment] (float32, shape [4])."""
    if is_source:
        return np.asarray(SOURCE_STANCE, dtype=np.float32)
    return np.asarray(_stance_tuple(text or ""), dtype=np.float32)


def stance_distribution(texts) -> dict:
    """Ti le tung loai thai do tren mot danh sach tweet (dung de kiem tra / thong ke)."""
    n = 0
    total = np.zeros(STANCE_DIM, dtype=np.float64)
    for x in texts:
        total += stance_vector(x)
        n += 1
    return {name: (float(total[i]) / n if n else 0.0) for i, name in enumerate(STANCE_NAMES)}
