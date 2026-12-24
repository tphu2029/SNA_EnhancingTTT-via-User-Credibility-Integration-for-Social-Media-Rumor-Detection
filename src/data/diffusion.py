"""
Đường lan của một bài đăng, suy từ dữ liệu retweet và follow (PHEME rumour scheme dataset, Zubiaga et al. 2016).

Mỗi người retweet được xếp vào một trong ba nhóm, không cần đoán ai là "cha" của ai:
  direct  – follow người đăng gốc
  relayed – không follow người đăng gốc, nhưng follow một người đã retweet TRƯỚC đó
  outside – trước đó không ai họ follow đã đăng lại (tìm kiếm, hashtag, xu hướng, hoặc thiếu dữ liệu follow)

Đây là khả năng tiếp xúc, không phải bằng chứng: quan hệ follow được thu thập sau sự kiện, và số retweet thu được
không đầy đủ.
"""

import json
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

TIME_FORMAT = "%a %b %d %H:%M:%S %z %Y"


def load_cascades(tar_path: str | Path, wanted: Iterable[str]) -> Dict[str, dict]:
    """
    Đọc thẳng từ file .tar.bz2 (không giải nén ra đĩa). Chỉ lấy luồng tiếng Anh có id trong `wanted`.
    Trả về {thread_id: {source, source_followers, retweet_count, retweeters (theo thời gian), follows}},
    trong đó (a, b) thuộc follows nghĩa là a follow b.
    """
    wanted = set(wanted)
    raw: Dict[str, dict] = {}
    with tarfile.open(tar_path, "r:bz2") as tar:
        for member in tar:
            parts = member.name.split("/")
            name = parts[-1]
            if not member.isfile() or name.startswith("._") or len(parts) < 6:
                continue
            if parts[2] != "en" or parts[4] not in wanted:
                continue
            thread = raw.setdefault(parts[4], {})
            if name == "retweets.json":
                lines = tar.extractfile(member).read().splitlines()
                thread["retweets"] = [json.loads(line) for line in lines if line.strip()]
            elif name == "who-follows-whom.dat":
                lines = tar.extractfile(member).read().decode().splitlines()
                thread["follows"] = {tuple(line.split()) for line in lines if len(line.split()) == 2}
            elif parts[5] == "source-tweets":
                thread["source"] = json.loads(tar.extractfile(member).read())

    cascades = {}
    for thread_id, thread in raw.items():
        if not {"retweets", "follows", "source"} <= thread.keys():
            continue
        source = str(thread["source"]["user"]["id"])
        ordered = sorted(thread["retweets"], key=lambda r: datetime.strptime(r["created_at"], TIME_FORMAT))
        retweeters = list(dict.fromkeys(str(r["user"]["id"]) for r in ordered))  # giữ lần đầu của mỗi người
        cascades[thread_id] = {
            "source": source,
            "source_followers": int(thread["source"]["user"].get("followers_count", 0)),
            "retweeters": [u for u in retweeters if u != source],
            "retweet_count": int(thread["source"].get("retweet_count", 0)),
            "follows": thread["follows"],
        }
    return cascades


def trace_paths(source: str, retweeters: List[str], follows: Set[Tuple[str, str]]) -> List[dict]:
    """
    Với từng người retweet (theo thứ tự thời gian): nhóm, người chuyển tiếp mà họ follow, và độ sâu.
    `depth` là số bước follow ngắn nhất về người đăng gốc; None nếu không nối về được.
    `parent` (chỉ để vẽ) là người gần nhất trước đó mà họ follow.
    """
    followees: Dict[str, Set[str]] = {}
    for follower, followee in follows:
        followees.setdefault(follower, set()).add(followee)

    order: Dict[str, int] = {}
    depth: Dict[str, Optional[int]] = {source: 0}
    paths = []
    for position, user in enumerate(retweeters):
        mine = followees.get(user, set())
        earlier = [v for v in mine if v in order]
        reached = [depth[v] for v in earlier if depth[v] is not None]
        if source in mine:
            kind, parent, level = "direct", source, 1
        elif earlier:
            kind, parent = "relayed", max(earlier, key=order.__getitem__)
            level = 1 + min(reached) if reached else None
        else:
            kind, parent, level = "outside", None, None
        paths.append({"user": user, "kind": kind, "parent": parent, "depth": level, "bridges": earlier})
        order[user] = position
        depth[user] = level
    return paths


def top_bridge_cover(paths: List[dict], k: int = 3) -> float:
    """Tỷ lệ người 'relayed' tiếp cận được qua k tài khoản chuyển tiếp tốt nhất (chọn tham lam)."""
    audience: Dict[str, Set[str]] = {}
    for path in paths:
        if path["kind"] == "relayed":
            for bridge in path["bridges"]:
                audience.setdefault(bridge, set()).add(path["user"])
    total = sum(path["kind"] == "relayed" for path in paths)
    covered: Set[str] = set()
    for _ in range(k):
        if not audience:
            break
        best = max(audience, key=lambda bridge: len(audience[bridge] - covered))
        covered |= audience.pop(best)
    return len(covered) / total if total else 0.0
