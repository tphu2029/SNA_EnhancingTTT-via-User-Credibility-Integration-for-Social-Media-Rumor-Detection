import re
from functools import lru_cache
from typing import Tuple

import numpy as np

# 5 tín hiệu thái độ & cảm xúc độc lập sự kiện (domain-agnostic cho LOEO):
#   0: support  — xác nhận / chứng thực nguồn tin (loại bỏ từ chung chung như yes/agree)
#   1: deny     — phản bác / hoài nghi tính xác thực (loại bỏ 'wrong' mang nghĩa lên án đạo đức)
#   2: query    — chất vấn / hỏi xác minh nguồn tin (loại bỏ dấu '?' hỏi thăm thông thường)
#   3: emotion  — phản hồi cảm xúc chia buồn / sốc / emoji (lọc nhiễu cảm xúc thảm kịch)
#   4: comment  — bình luận trung tính khác
STANCE_NAMES: Tuple[str, ...] = ("support", "deny", "query", "emotion", "comment")
STANCE_DIM = len(STANCE_NAMES)
SOURCE_STANCE = (1.0, 0.0, 0.0, 0.0, 0.0)

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")

# 1. Phản bác / Phủ nhận & Hoài nghi tính xác thực của tuyên bố (không chứa từ đặc thù sự kiện)
_DENY = re.compile(
    r"\b("
    r"fake|hoax|false|untrue|not true|isn'?t true|is not true|not real|isn'?t real|"
    r"lie|lies|lying|liar|debunk\w*|bs|bullshit|misinformation|disinformation|"
    r"no evidence|nonsense|didn'?t happen|doesn'?t exist|fabricated|photoshop\w*|"
    r"old (?:photo|pic|picture|video|image)|not accurate|inaccurate|misleading|"
    r"doubt|skeptic\w*|suspicious|conspiracy|cover[- ]?up|propaganda|speculat\w*|"
    r"jump\w* to conclusions|wait for (?:facts|confirmation|official)|"
    r"unconfirmed|not confirmed|stop spreading|rumou?rs?"
    r")\b",
    re.I,
)

# 2. Chất vấn / Hỏi xác minh nguồn tin (KHÔNG bắt dấu '?' đơn lẻ hỏi thăm thông thường)
_QUERY_PHRASE = re.compile(
    r"\b("
    r"are you sure|is (?:this|it|that) (?:true|real|confirmed|fake|a hoax|verified)|"
    r"any (?:proof|evidence|source|confirmation)s?|"
    r"can (?:you|anyone|someone) (?:confirm|verify)|"
    r"source please|link please|what'?s (?:your|the) source|"
    r"how (?:do|did) (?:you|they) know|who (?:said|confirmed|reported)|"
    r"where (?:did you|is the) (?:hear|get|source|proof)|"
    r"say what|is that verified"
    r")\b",
    re.I,
)
# Các dấu câu hỏi xác minh trực tiếp hoặc dấu hỏi dồn dập ('really?', 'source?', '??', '?!')
_QUERY_PUNCT = re.compile(
    r"(\?\?+|\?!|!\?|\b(?:really|seriously|confirmed|true|real|source|proof|evidence|link)\s*\?)",
    re.I,
)

# 3. Xác nhận / Chứng thực cụ thể (loại bỏ 'yes', 'yep', 'agree', 'true' chung chung)
_SUPPORT = re.compile(
    r"\b("
    r"confirmed|confirms|can confirm|officially confirmed|verified|"
    r"i can confirm|saw it|witnessed|eyewitness|can verify|true story|confirmed by"
    r")\b",
    re.I,
)

# 4. Cảm xúc chia buồn / sốc / thương tiếc & emoji khóc thương (tách riêng khỏi comment)
_EMOTION = re.compile(
    r"(\b("
    r"rip|r\.i\.p|pray\w*|thoughts and prayers|so sad|heart\s*break\w*|"
    r"terrible|horrible|tragic|tragedy|awful|omg|omfg|condolences|"
    r"rest in peace|my heart|devastating|shocking|stay safe|god bless"
    r")\b|"
    r"[\U0001F622\U0001F62D\U0001F614\U0001F629\U0001F61F\U0001F631"
    r"\U0001F64F\U0001F494\U0001F625\U0001F61E\U0001F630\U0001F628])",
    re.I,
)


def _clean(text: str) -> str:
    text = _URL.sub(" ", text or "")
    text = _MENTION.sub(" ", text)
    return text.strip()


@lru_cache(maxsize=300000)
def _stance_tuple(text: str) -> Tuple[float, float, float, float, float]:
    t = _clean(text)
    deny = bool(_DENY.search(t))
    query = bool(_QUERY_PHRASE.search(t)) or bool(_QUERY_PUNCT.search(t))
    support = bool(_SUPPORT.search(t)) and not deny and not query
    emotion = bool(_EMOTION.search(t))
    comment = not (deny or query or support or emotion)
    return (float(support), float(deny), float(query), float(emotion), float(comment))


def stance_vector(text: str, is_source: bool = False) -> np.ndarray:
    """Vector thai do & cam xuc 5 chieu [support, deny, query, emotion, comment] (float32)."""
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
