import sys
sys.setrecursionlimit(10000)

def solve_one(U, sets):
    full = (1 << U) - 1
    # dedupe, drop empty
    uniq = list({s & full for s in sets if s & full})
    union = 0
    for s in uniq:
        union |= s
    if union != full:
        return -1
    if full in uniq:
        return 1
    # remove dominated sets: A subset of B -> drop A
    uniq.sort(key=lambda s: -s.bit_count())
    kept = []
    for s in uniq:
        dominated = False
        for t in kept:
            if s & ~t == 0:
                dominated = True
                break
        if not dominated:
            kept.append(s)
    sets = kept
    m = len(sets)
    max_size = max(s.bit_count() for s in sets)

    # greedy upper bound (also try a few randomized-ish deterministic variants)
    def greedy(uncovered, order_bias=0):
        cnt = 0
        while uncovered:
            best_s = 0
            best_gain = -1
            for s in sets:
                g = (s & uncovered).bit_count()
                if g > best_gain:
                    best_gain = g
                    best_s = s
            if best_gain <= 0:
                return 10 ** 9
            uncovered &= ~best_s
            cnt += 1
        return cnt

    best = greedy(full)

    # element -> list of set indices covering it; neighbor mask
    elem_sets = [[] for _ in range(U)]
    neighbor = [0] * U
    for i, s in enumerate(sets):
        mm = s
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            elem_sets[e].append(i)
            neighbor[e] |= s
            mm ^= lsb

    # root lower bound check
    def packing_lb(uncovered):
        cnt = 0
        u = uncovered
        while u:
            lsb = u & -u
            e = lsb.bit_length() - 1
            cnt += 1
            u &= ~neighbor[e]
        return cnt

    lb0 = packing_lb(full)
    lb0 = max(lb0, -(-U // max_size))
    if lb0 >= best:
        return best

    seen = {}

    # branch and bound: branch on uncovered element with fewest covering sets
    def dfs(uncovered, depth):
        nonlocal best
        if uncovered == 0:
            if depth < best:
                best = depth
            return
        # lower bounds
        pc = uncovered.bit_count()
        # ceil(pc / max_size) is weak but cheap; packing usually stronger for sparse
        if depth + (-(-pc // max_size)) >= best:
            return
        if depth + packing_lb(uncovered) >= best:
            return
        # dynamic max-gain bound, only when the cheap bound is borderline
        # (gated to larger sets, where it pays for its scan)
        if max_size >= 8 and depth + (-(-pc // max_size)) >= best - 1:
            mg = 0
            for s in sets:
                g = (s & uncovered).bit_count()
                if g > mg:
                    mg = g
            if mg and depth + (-(-pc // mg)) >= best:
                return
        prev = seen.get(uncovered)
        if prev is not None and prev <= depth:
            return
        seen[uncovered] = depth

        # choose element with fewest covering sets (that add coverage)
        chosen = -1
        chosen_list = None
        u = uncovered
        while u:
            lsb = u & -u
            e = lsb.bit_length() - 1
            u ^= lsb
            lst = elem_sets[e]
            if chosen_list is None or len(lst) < len(chosen_list):
                chosen = e
                chosen_list = lst
                if len(lst) <= 1:
                    break
        # sets we may still use and still beat best
        r = best - 1 - depth
        if r == 1:
            for i in chosen_list:
                if sets[i] & uncovered == uncovered:
                    best = depth + 1
                    return
            return
        # a branch set must cover enough that r-1 further sets can finish;
        # order surviving branches by gain descending
        min_gain = pc - (r - 1) * max_size
        branches = []
        for i in chosen_list:
            s = sets[i]
            g = (s & uncovered).bit_count()
            if g >= min_gain:
                branches.append((-g, s))
        branches.sort()
        for _, s in branches:
            dfs(uncovered & ~s, depth + 1)

    dfs(full, 0)
    return best

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    idx = 1
    n = len(data)
    for _ in range(t):
        if idx >= n:
            break
        U = data[idx]; M = data[idx + 1]; idx += 2
        sets = []
        for _ in range(M):
            k = data[idx]; idx += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << data[idx]; idx += 1
            sets.append(mask)
        out.append(str(solve_one(U, sets)))
    sys.stdout.write("\n".join(out))

if __name__ == "__main__":
    main()
