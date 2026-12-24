import random
import time
from bisect import bisect_right
from fractions import Fraction


# 实验配置
CONFIG = dict(
    m=2,
    n=100,

    p_max= 100,
    w_max=100,

    seed=1122,
    eps=0.5,        # 越小越好，速度越慢
)
CONFIG["e_max"] = int(
    CONFIG["w_max"] * CONFIG["p_max"] / 0.1
)


def gen_instance(cfg):
    rng = random.Random(cfg["seed"])
    jobs = [(rng.randint(1, cfg["p_max"]),
             rng.randint(1, cfg["w_max"]),
             rng.randint(1, cfg["e_max"])) for _ in range(cfg["n"])]
    jobs.sort(key=lambda j: -j[1])
    return jobs, cfg["m"]


def build_schedule(jobs, m, decisions):
    rows = []
    S = L = 0
    pos = 0
    for j, (kind, _) in enumerate(decisions):
        if kind == 'A':
            p_j, w_j, _ = jobs[j]
            S += p_j
            L = max(L, p_j)
            C = S + (m - 1) * L
            pos += 1
            rows.append(dict(pos=pos, job=j + 1, p=p_j, w=w_j,
                             C=C, wC=w_j * C))
    return rows


def dominance(records):
    groups = {}
    for record in records:
        groups.setdefault(record[1], []).append(record)

    result = {}
    for items in groups.values():
        items.sort(key=lambda x: (x[0], x[2], x[3]))
        es = sorted({x[2] for x in items})
        bit = [float('inf')] * (len(es) + 1)

        for _, _, E, F, key, value in items:
            i = bisect_right(es, E)

            # 前缀最小值查询：已处理状态中 E' <= E 的最小 F'
            best = float('inf')
            k = i
            while k:
                if bit[k] < best:
                    best = bit[k]
                k -= k & -k

            # 存在 T' <= T、E' <= E、F' <= F 的状态，当前状态被支配
            if best <= F:
                continue

            result[key] = value

            # 单点更新：登记当前状态的 F
            k = i
            while k < len(bit):
                if F < bit[k]:
                    bit[k] = F
                k += k & -k

    return result


def solve_H1(jobs, m):
    best = None
    for e in sorted(set([j[2] for j in jobs] + [0])):
        S = L = F = E = 0
        for p_j, w_j, e_j in jobs:
            if e_j > e:
                S += p_j
                L = max(L, p_j)
                F = max(F, w_j * (S + (m - 1) * L))
            else:
                E += e_j
        if best is None or E + F < best:
            best = E + F
    return best


def solve_dp_eps(jobs, m, ZLB, ZUB, eps):
    n = len(jobs)
    eps_f = Fraction(str(eps))
    ZLB_f = Fraction(ZLB)
    ZUB_f = Fraction(ZUB)

    theta = eps_f * ZLB_f / (2 * n)
    cutoff = ZUB_f + eps_f * ZLB_f / 2
    num, den = theta.denominator, theta.numerator
    cutoff_num, cutoff_den = cutoff.numerator, cutoff.denominator

    def Delta(x):
        return (x * num) // den

    sum_p = sum(j[0] for j in jobs)
    max_p = max((j[0] for j in jobs), default=0)
    max_w = max((j[1] for j in jobs), default=0)
    sum_e = sum(j[2] for j in jobs)

    cutoff_floor = cutoff_num // cutoff_den
    max_E = min(sum_e, cutoff_floor)
    max_F = min(max_w * (sum_p + (m - 1) * max_p), cutoff_floor)

    DEbase = Delta(max_E) + 1
    DFbase = Delta(max_F) + 1

    bits_T = max(1, sum_p.bit_length())
    bits_L = max(1, max_p.bit_length())
    bits_E = max(1, max_E.bit_length())
    bits_F = max(1, max_F.bit_length())

    mask_T = (1 << bits_T) - 1
    mask_L = (1 << bits_L) - 1
    mask_E = (1 << bits_E) - 1
    mask_F = (1 << bits_F) - 1

    shift_E = 1 + bits_F
    shift_L = shift_E + bits_E
    shift_T = shift_L + bits_L
    shift_prev = shift_T + bits_T

    layers = [dict() for _ in range(n + 1)]
    layers[0][0] = 0

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        for label, val in layers[j - 1].items():
            F = (val >> 1) & mask_F
            E = (val >> shift_E) & mask_E
            L = (val >> shift_L) & mask_L
            T = (val >> shift_T) & mask_T

            # 拒绝 J_j
            E2 = E + e_j
            if E2 * cutoff_den <= cutoff_num:
                new_label = (L * DEbase + Delta(E2)) * DFbase + Delta(F)
                old = cur.get(new_label)
                if old is None or T < ((old >> shift_T) & mask_T):
                    cur[new_label] = ((label << shift_prev) | (T << shift_T) |
                                      (L << shift_L) | (E2 << shift_E) |
                                      (F << 1))

            # 接受 J_j
            T2 = T + p_j
            L2 = p_j if p_j > L else L
            f_j = w_j * (T2 + (m - 1) * L2)
            if f_j * cutoff_den <= cutoff_num:
                F2 = F if F > f_j else f_j
                new_label = (L2 * DEbase + Delta(E)) * DFbase + Delta(F2)
                old = cur.get(new_label)
                if old is None or T2 < ((old >> shift_T) & mask_T):
                    cur[new_label] = ((label << shift_prev) | (T2 << shift_T) |
                                      (L2 << shift_L) | (E << shift_E) |
                                      (F2 << 1) | 1)

        # Lemma 4.1：同 L 下被 (T,E,F) 都不差的状态支配则删除
        layers[j] = dominance([
            ((val >> shift_T) & mask_T, (val >> shift_L) & mask_L,
             (val >> shift_E) & mask_E, (val >> 1) & mask_F, label, val)
            for label, val in cur.items()
        ])

    if not layers[n]:
        return None, None, None

    best_label = None
    best_sum = None
    best_E = 0
    best_F = 0
    for lb, val in layers[n].items():
        E = (val >> shift_E) & mask_E
        F = (val >> 1) & mask_F
        s = E + F
        if best_sum is None or s < best_sum:
            best_sum = s
            best_label = lb
            best_E = E
            best_F = F

    decisions = []
    label = best_label
    for j in range(n, 0, -1):
        val = layers[j][label]
        decisions.append(('A', -1) if (val & 1) else ('R', -1))
        label = val >> shift_prev
    decisions.reverse()

    return best_E + best_F, build_schedule(jobs, m, decisions), decisions


def shrink_bounds(jobs, m, ZLB, ZUB):
    lb = Fraction(ZLB)
    ub = Fraction(ZUB)
    if ub <= 3 * lb:
        return lb, ub

    # 推论 4.1：在对数刻度 R_k = lb * 2^k 上二分，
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
        z, _, _ = solve_dp_eps(jobs, m, lb, Y, X / lb)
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
    eps = cfg["eps"]

    t0 = time.time()
    Z_H1 = solve_H1(jobs, m)
    ZLB = Fraction(Z_H1, n)
    ZUB = Fraction(Z_H1)
    ZLB2, ZUB2 = shrink_bounds(jobs, m, ZLB, ZUB)
    z, _, _ = solve_dp_eps(jobs, m, ZLB2, ZUB2, eps)
    elapsed = time.time() - t0

    print(f"Zbar1 = {z}")
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
