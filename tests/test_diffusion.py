from src.data.diffusion import top_bridge_cover, trace_paths


def test_trace_paths_groups_and_depth():
    # a -> follow nguồn; b -> follow a; c -> không follow ai; d -> follow c; e -> follow b và nguồn
    follows = {("a", "s"), ("b", "a"), ("d", "c"), ("e", "b"), ("e", "s")}
    paths = {p["user"]: p for p in trace_paths("s", ["a", "b", "c", "d", "e"], follows)}

    assert [paths[u]["kind"] for u in "abcde"] == ["direct", "relayed", "outside", "relayed", "direct"]
    assert [paths[u]["depth"] for u in "abcde"] == [1, 2, None, None, 1]
    assert paths["d"]["parent"] == "c"


def test_trace_paths_only_uses_earlier_sharers():
    # f follow g, nhưng g retweet SAU f nên f không thể thấy bài qua g
    paths = trace_paths("s", ["f", "g"], {("f", "g"), ("g", "s")})

    assert [p["kind"] for p in paths] == ["outside", "direct"]


def test_top_bridge_cover():
    follows = {("a", "s"), ("b", "s"), ("c", "a"), ("d", "a"), ("e", "b")}
    paths = trace_paths("s", ["a", "b", "c", "d", "e"], follows)

    assert top_bridge_cover(paths, k=1) == 2 / 3
    assert top_bridge_cover(paths, k=2) == 1.0
    assert top_bridge_cover(trace_paths("s", ["a"], follows)) == 0.0
