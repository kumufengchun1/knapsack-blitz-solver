import os
import sys
from bisect import bisect_left, bisect_right
from itertools import accumulate, repeat, compress, chain
from math import gcd
from operator import add, sub, gt


SH = 40
MASK = (1 << SH) - 1


def _front(part, W):
    """Pareto front of subsets with weight <= W, each subset packed as (weight << SH) | value,
    sorted ascending (so by weight, then value)."""
    comb = [0]
    for w, v in part:
        cut = bisect_left(comb, (W - w + 1) << SH)
        if not cut:
            continue
        comb = sorted(comb + list(map(((w << SH) + v).__add__, comb[:cut])))
        vals = list(map(MASK.__and__, comb))
        comb = list(compress(comb, map(gt, vals, chain((-1,), accumulate(vals, max)))))
    return comb


def mitm(items, W):
    """Meet in the middle with Pareto pruning; items = [(w, v)] with w <= W, v > 0."""
    h = len(items) // 2
    A = _front(items[:h], W)
    B = _front(items[h:], W)
    aw = [x >> SH for x in A]
    av = map(MASK.__and__, A)
    bw = [x >> SH for x in B]
    pref = [-(1 << 100)]
    pref += map(MASK.__and__, B)
    idx = map(bisect_right, repeat(bw), map(sub, repeat(W), aw))
    return max(map(add, av, map(pref.__getitem__, idx)))


def cap_dp(items, W):
    g = 0
    for w, _ in items:
        g = gcd(g, w)
    if g > 1:
        items = [(w // g, v) for w, v in items]
        W //= g
    # for equal weight w at most W // w items can be used: keep the best values
    items.sort(key=lambda t: (t[0], -t[1]))
    kept = []
    lw = -1
    k = 0
    for it in items:
        w = it[0]
        if w != lw:
            lw = w
            k = W // w
        if k:
            k -= 1
            kept.append(it)
    items = kept
    dp = [0]
    cur = 0
    for w, v in items:
        nc = cur + w
        if nc > W:
            nc = W
        if nc > cur:
            dp.extend([dp[-1]] * (nc - cur))
            cur = nc
        dp[w:] = map(max, dp[w:], map(v.__add__, dp[: cur + 1 - w]))
    return dp[-1]


def val_dp(items, W):
    g = 0
    for _, v in items:
        g = gcd(g, v)
    if g > 1:
        items = [(w, v // g) for w, v in items]
    tv = 0
    for _, v in items:
        tv += v
    # for equal value v at most tv // v items can be used: keep the lightest
    items.sort(key=lambda t: (t[1], t[0]))
    kept = []
    lv = -1
    k = 0
    for it in items:
        v = it[1]
        if v != lv:
            lv = v
            k = tv // v
        if k:
            k -= 1
            kept.append(it)
    items = kept
    INF = W + 1
    dp = [0]
    cur = 0
    for w, v in items:
        dp.extend([INF] * v)
        cur += v
        dp[v:] = map(min, dp[v:], map(w.__add__, dp[: cur + 1 - v]))
    for i in range(cur, -1, -1):
        if dp[i] <= W:
            return i * g
    return 0


def solve_case(W, items):
    # items already filtered: w <= W, v > 0
    n = len(items)
    if n == 0:
        return 0
    tw = 0
    tv = 0
    for w, v in items:
        tw += w
        tv += v
    if tw <= W:
        return tv
    if n == 1:
        return items[0][1]
    wc = W if W < tw else tw
    D = wc if wc < tv else tv
    dp_cost = n * D
    if n <= 40:
        m_cost = (1 << (n - n // 2)) * 2
        if m_cost < dp_cost:
            return mitm(items, W)
    if wc <= tv:
        return cap_dp(items, W)
    return val_dp(items, W)


def main(indir="/input", outdir="/output"):
    name = os.listdir(indir)[0]
    with open(os.path.join(indir, name), "rb") as f:
        data = f.read().split()
    vals = list(map(int, data))
    T = vals[0]
    pos = 1
    out = []
    for _ in range(T):
        n = vals[pos]
        W = vals[pos + 1]
        pos += 2
        end = pos + 2 * n
        ws = vals[pos:end:2]
        vs = vals[pos + 1:end:2]
        pos = end
        items = [(w, v) for w, v in zip(ws, vs) if w <= W and v > 0]
        out.append(solve_case(W, items))
    os.makedirs(outdir, exist_ok=True)
    base = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(outdir, base + ".out"), "w") as f:
        f.write("\n".join(map(str, out)))
        f.write("\n")


if __name__ == "__main__":
    main()
