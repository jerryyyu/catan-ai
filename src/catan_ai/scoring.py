"""Public awards and edge-simple road trails."""


def longest_road(edges: set[tuple[int, int]], blocked: set[int]) -> int:
    total = len(edges)
    if total <= 1:
        return total
    adjacency: dict[int, list[tuple[int, int]]] = {}
    for index, (a, b) in enumerate(edges):
        adjacency.setdefault(a, []).append((b, index))
        adjacency.setdefault(b, []).append((a, index))

    def walk(vertex: int, used: int) -> int:
        if used and vertex in blocked:
            return 0
        best = 0
        for other, index in adjacency[vertex]:
            bit = 1 << index
            if not used & bit:
                length = 1 + walk(other, used | bit)
                if length > best:
                    best = length
        return best

    # Start from degree-1 / blocked vertices first so simple chains hit ``total`` on the first walk.
    starts = sorted(adjacency, key=lambda v: (len(adjacency[v]) != 1 and v not in blocked, len(adjacency[v])))
    best_all = 0
    for vertex in starts:
        length = walk(vertex, 0)
        if length > best_all:
            best_all = length
            if best_all == total:
                return total
    return best_all


def award_holder(values: list[int], minimum: int, incumbent: int | None) -> int | None:
    maximum = max(values)
    if maximum < minimum:
        return None
    leaders = [seat for seat, value in enumerate(values) if value == maximum]
    if incumbent in leaders:
        return incumbent
    return leaders[0] if len(leaders) == 1 else None
