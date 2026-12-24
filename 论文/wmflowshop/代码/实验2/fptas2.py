import time
from bisect import bisect_right
from fractions import Fraction


from 代码.实验2.dp2 import build_schedule, gen_instance, solve_dp2


# 实验配置
CONFIG = dict(
    m=2,
    n=50,

    p_max=150,
    w_max=150,

    seed=1111,
    eps=0.5,        # 越小越好，速度越慢
)
CONFIG["e_max"] = int(
    CONFIG["w_max"] * CONFIG["p_max"] * (CONFIG["n"] + CONFIG["m"]) / 0.1
)
CONFIG["U"] = int(
    CONFIG["w_max"] * CONFIG["p_max"] * (CONFIG["n"] + CONFIG["m"]) / 10
)


def dominance(records):
    groups = {}
    for record in records:
        groups.setdefault(record[1], []).append(record)

    result = {}
    for items in groups.values():
        items.sort(key=lambda x: (x[0], x[2]))
        ts = sorted({x[0] for x in items})
        bit = [float('inf')] * (len(ts) + 1)

        for T, _, E, key, value in items:
            i = bisect_right(ts, T)

            # 前缀最小值查询：已处理状态中 T' <= T 的最小 E'
            best = float('inf')
            k = i
            while k:
                if bit[k] < best:
                    best = bit[k]
                k -= k & -k

            # 存在 T' <= T、E' <= E 的状态，当前状态被支配
            if best <= E:
                continue

            result[key] = value

            # 单点更新：登记当前状态的 E
            k = i
            while k < len(bit):
                if E < bit[k]:
                    bit[k] = E
                k += k & -k

    return result


def solve_aux(jobs, m, U):
    n = len(jobs)
    order = sorted(range(n), key=lambda j: -jobs[j][2])

    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        S = L = F = 0
        for j in sorted(order[:mid]):
            p_j, w_j, _ = jobs[j]
            S += p_j
            L = max(L, p_j)
            F = max(F, w_j * (S + (m - 1) * L))
        if F <= U:
            lo = mid
        else:
            hi = mid - 1

    return 0 if lo == n else jobs[order[lo]][2]


def solve_dp_eps2(jobs, m, U, ZLB, ZUB, eps):
    n = len(jobs)
    eps_f = Fraction(str(eps))
    ZLB_f = Fraction(ZLB)
    ZUB_f = Fraction(ZUB)

    theta = eps_f * ZLB_f / n
    cutoff = ZUB_f + eps_f * ZLB_f
    num, den = theta.denominator, theta.numerator
    cutoff_num, cutoff_den = cutoff.numerator, cutoff.denominator

    def Delta(x):
        return (x * num) // den

    sum_p = sum(j[0] for j in jobs)
    max_p = max((j[0] for j in jobs), default=0)
    sum_e = sum(j[2] for j in jobs)

    cutoff_floor = cutoff_num // cutoff_den
    max_E = min(sum_e, cutoff_floor)

    DEbase = Delta(max_E) + 1

    bits_T = max(1, sum_p.bit_length())
    bits_L = max(1, max_p.bit_length())
    bits_E = max(1, max_E.bit_length())

    mask_T = (1 << bits_T) - 1
    mask_L = (1 << bits_L) - 1
    mask_E = (1 << bits_E) - 1

    shift_E = 1
    shift_L = shift_E + bits_E
    shift_T = shift_L + bits_L
    shift_prev = shift_T + bits_T

    layers = [dict() for _ in range(n + 1)]
    layers[0][0] = 0

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        for label, val in layers[j - 1].items():
            E = (val >> shift_E) & mask_E
            L = (val >> shift_L) & mask_L
            T = (val >> shift_T) & mask_T

            # 拒绝 J_j
            E2 = E + e_j
            if E2 * cutoff_den <= cutoff_num:
                new_label = L * DEbase + Delta(E2)
                old = cur.get(new_label)
                if old is None or T < ((old >> shift_T) & mask_T):
                    cur[new_label] = ((label << shift_prev) | (T << shift_T) |
                                      (L << shift_L) | (E2 << shift_E))

            # 接受 J_j
            T2 = T + p_j
            L2 = p_j if p_j > L else L
            if w_j * (T2 + (m - 1) * L2) <= U:
                new_label = L2 * DEbase + Delta(E)
                old = cur.get(new_label)
                if old is None or T2 < ((old >> shift_T) & mask_T):
                    cur[new_label] = ((label << shift_prev) | (T2 << shift_T) |
                                      (L2 << shift_L) | (E << shift_E) | 1)

        # Lemma 5.1：同 L 下被 (T,E) 都不差的状态支配则删除
        layers[j] = dominance([
            ((val >> shift_T) & mask_T, (val >> shift_L) & mask_L,
             (val >> shift_E) & mask_E, label, val)
            for label, val in cur.items()
        ])

    if not layers[n]:
        return None, None, None

    best_label = None
    best_E = None
    for lb, val in layers[n].items():
        E = (val >> shift_E) & mask_E
        if best_E is None or E < best_E:
            best_E = E
            best_label = lb

    decisions = []
    label = best_label
    for j in range(n, 0, -1):
        val = layers[j][label]
        decisions.append(('A', -1) if (val & 1) else ('R', -1))
        label = val >> shift_prev
    decisions.reverse()

    return best_E, build_schedule(jobs, m, decisions), decisions


def shrink_bounds(jobs, m, U, ZLB, ZUB):
    lb = Fraction(ZLB)
    ub = Fraction(ZUB)
    if ub <= 3 * lb:
        return lb, ub

    # 推论 5.2：在对数刻度 R_k = lb * 2^k 上二分，
    # 每次调用 AR(X, Y) 时取 Y = R_k, X = Y/2，使 Y/X = 2。
    K = 0
    Y = lb
    while Y < ub:
        Y *= 2
        K += 1

    cache = {}

    def evaluate(k):
        if k in cache:
            return cache[k]
        Y = lb * 2 ** k
        X = Y / 2
        z, _, _ = solve_dp_eps2(jobs, m, U, lb, Y, X / lb)
        cache[k] = z
        return z

    lo, hi = 0, K
    while lo < hi:
        mid = (lo + hi) // 2
        Y = lb * 2 ** mid
        X = Y / 2
        z = evaluate(mid)
        if z is None or z > Y + X:
            lo = mid + 1
        else:
            hi = mid

    lower = lb * 2 ** (lo - 1) if lo else lb
    z = evaluate(lo)
    upper = min(ub, Fraction(z))
    return lower, upper


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    n = len(jobs)
    U = cfg["U"]
    eps = cfg["eps"]

    t0 = time.time()
    Z_AUX = solve_aux(jobs, m, U)
    if Z_AUX == 0:
        z = 0
    else:
        ZLB = Fraction(Z_AUX)
        ZUB = Fraction(n * Z_AUX)
        ZLB2, ZUB2 = shrink_bounds(jobs, m, U, ZLB, ZUB)
        z, _, _ = solve_dp_eps2(jobs, m, U, ZLB2, ZUB2, eps)
    elapsed = time.time() - t0

    z_dp, _ = solve_dp2(jobs, m, U)
    ratio = z / z_dp if z_dp else float('nan')

    print(f"Zbar2 = {z}")
    print(f"Z2* = {z_dp}")
    print(f"Zbar2/Z2* = {ratio:.6f}")
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
