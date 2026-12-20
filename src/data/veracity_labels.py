"""Trích xuất nhãn xác thực (Veracity / Misinformation) chuẩn từ annotation PHEME.

Theo chuẩn PHEME Veracity (Zubiaga et al., PLOS ONE 2016; Kochkina et al., COLING 2018):
  - Rumour Detection (Tầng 1): Non-rumour (0) vs Rumour (1).
  - Veracity / Misinformation Classification (Tầng 2 trên các luồng Rumour):
      * 0 = False (Misinformation): annotation["misinformation"] == "1"
      * 1 = True (Tin đồn đúng sự thật): annotation["true"] == "1"
      * 2 = Unverified (Chưa kiểm chứng được): rumour nhưng cả misinformation và true đều "0"
      * IGNORE_VERACITY_INDEX (-100): dành cho Non-rumour để CrossEntropyLoss tự bỏ qua.

Lưu ý trên PHEME v5 (5,447 luồng, min_reactions >= 1):
  - Non-rumour : 3,584
  - False (Misinformation) : 360 (19.3% số Rumour)
  - True Rumour            : 963 (51.7% số Rumour)
  - Unverified Rumour      : 540 (29.0% số Rumour)
"""
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Tuple

IGNORE_VERACITY_INDEX: int = -100

VERACITY_3CLASS_NAMES: Tuple[str, str, str] = (
    "False (Misinformation)",
    "True",
    "Unverified",
)

VERACITY_4CLASS_NAMES: Tuple[str, str, str, str] = (
    "Non-rumour",
    "False (Misinformation)",
    "True",
    "Unverified",
)

MISINFO_BINARY_NAMES: Tuple[str, str] = (
    "Non-misinformation",
    "Misinformation (False)",
)


def _flag_is_one(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return int(val) == 1
    return str(val).strip().lower() in ("1", "true", "yes")


def extract_veracity_label(thread: Dict[str, Any]) -> int:
    """Trả về nhãn Veracity 3 lớp cho luồng Rumour, hoặc IGNORE_VERACITY_INDEX (-100) cho Non-rumour.

    Quy ước:
      0 -> False (Misinformation)
      1 -> True (Verified True Rumour)
      2 -> Unverified Rumour
      -100 -> Non-rumour (không có nhãn veracity trong PHEME)
    """
    if int(thread.get("label", 0)) == 0:
        return IGNORE_VERACITY_INDEX

    ann = thread.get("annotation")
    if isinstance(ann, dict):
        is_misinfo = _flag_is_one(ann.get("misinformation"))
        is_true = _flag_is_one(ann.get("true"))
        if is_misinfo and not is_true:
            return 0
        if is_true and not is_misinfo:
            return 1
        return 2

    # Fallback nếu thread chưa đính kèm dict annotation
    return 2


def extract_four_class_label(thread: Dict[str, Any]) -> int:
    """Nhãn 4 lớp toàn cục: 0=Non-rumour, 1=False(Misinformation), 2=True, 3=Unverified."""
    v = extract_veracity_label(thread)
    if v == IGNORE_VERACITY_INDEX:
        return 0
    return v + 1


def extract_misinformation_binary_label(thread: Dict[str, Any]) -> int:
    """Nhãn nhị phân phát hiện tin sai lệch trực tiếp: 1=Misinformation (False), 0=Non-misinformation."""
    return 1 if extract_veracity_label(thread) == 0 else 0


def summarize_veracity_distribution(threads: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Thống kê phân bố 4 lớp (Non-rumour / False / True / Unverified) tổng thể và theo từng sự kiện."""
    total_counts: Counter = Counter()
    per_event: Dict[str, Counter] = defaultdict(Counter)

    for th in threads:
        ev = str(th.get("event", "unknown"))
        cls4 = extract_four_class_label(th)
        name = VERACITY_4CLASS_NAMES[cls4]
        total_counts[name] += 1
        per_event[ev][name] += 1

    total_n = sum(total_counts.values())
    total_rumours = total_n - total_counts["Non-rumour"]
    return {
        "total_threads": total_n,
        "total_rumours": total_rumours,
        "overall": {name: int(total_counts[name]) for name in VERACITY_4CLASS_NAMES},
        "per_event": {
            ev: {name: int(cnt[name]) for name in VERACITY_4CLASS_NAMES}
            for ev, cnt in sorted(per_event.items())
        },
    }
