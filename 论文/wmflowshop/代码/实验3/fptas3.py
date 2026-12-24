import math
import time
from bisect import bisect_right


from 代码.实验3.dp3 import build_schedule, gen_instance, solve_dp3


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
CONFIG["V"] = int(
    CONFIG["e_max"] * CONFIG["n"] / 10
)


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


def solve_dp_eps3(jobs, m, V, eps):
    n = len(jobs)
    theta = (1 + eps) ** (1 / n)
    log_theta = math.log(theta)

    # θ^Δ(x) <= x < θ^(Δ(x)+1)，并规定 Δ(0) = -1
    def Delta(x):
        return -1 if x == 0 else int(math.log(x) / log_theta)

    sum_p = sum(j[0] for j in jobs)
    max_p = max((j[0] for j in jobs), default=0)
    max_w = max((j[1] for j in jobs), default=0)
    sum_e = sum(j[2] for j in jobs)

    Lbase = max_p + 1
    max_F = max_w * (sum_p + (m - 1) * max_p)

    DTbase = Delta(sum_p) + 2
    DFbase = Delta(max_F) + 2

    bits_T = max(1, sum_p.bit_length())
    bits_L = max(1, max_p.bit_length())
    bits_E = max(1, sum_e.bit_length())
    bits_F = max(1, max_F.bit_length())

    mask_T = (1 << bits_T) - 1
    mask_L = (1 << bits_L) - 1
    mask_E = (1 << bits_E) - 1
    mask_F = (1 << bits_F) - 1

    shift_E = 1
    shift_F = shift_E + bits_E
    shift_L = shift_F + bits_F
    shift_T = shift_L + bits_L
    shift_prev = shift_T + bits_T

    layers = [dict() for _ in range(n + 1)]
    layers[0][0] = 0

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        for label, val in layers[j - 1].items():
            E = (val >> shift_E) & mask_E
            F = (val >> shift_F) & mask_F
            L = (val >> shift_L) & mask_L
            T = (val >> shift_T) & mask_T

            # 拒绝 J_j，总拒绝成本不能超过 V；同标签保留 E 最小者
            E2 = E + e_j
            if E2 <= V:
                new_label = ((Delta(T) + 1) * Lbase + L) * DFbase + (Delta(F) + 1)
                old = cur.get(new_label)
                if old is None or E2 < ((old >> shift_E) & mask_E):
                    cur[new_label] = ((label << shift_prev) | (T << shift_T) |
                                      (L << shift_L) | (E2 << shift_E) |
                                      (F << shift_F))

            # 接受 J_j
            T2 = T + p_j
            L2 = p_j if p_j > L else L
            c = w_j * (T2 + (m - 1) * L2)
            F2 = F if F > c else c
            new_label = ((Delta(T2) + 1) * Lbase + L2) * DFbase + (Delta(F2) + 1)
            old = cur.get(new_label)
            if old is None or E < ((old >> shift_E) & mask_E):
                cur[new_label] = ((label << shift_prev) | (T2 << shift_T) |
                                  (L2 << shift_L) | (E << shift_E) |
                                  (F2 << shift_F) | 1)

        # Lemma 4.1：同 L 下被 (T,E,F) 都不差的状态支配则删除
        layers[j] = dominance([
            ((val >> shift_T) & mask_T, (val >> shift_L) & mask_L,
             (val >> shift_E) & mask_E, (val >> shift_F) & mask_F, label, val)
            for label, val in cur.items()
        ])

    if not layers[n]:
        return None, None, None

    best_label = None
    best_F = None
    for lb, val in layers[n].items():
        F = (val >> shift_F) & mask_F
        if best_F is None or F < best_F:
            best_F = F
            best_label = lb

    decisions = []
    label = best_label
    for j in range(n, 0, -1):
        val = layers[j][label]
        decisions.append(('A', -1) if (val & 1) else ('R', -1))
        label = val >> shift_prev
    decisions.reverse()

    return best_F, build_schedule(jobs, m, decisions), decisions


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    V = cfg["V"]
    eps = cfg["eps"]

    t0 = time.time()
    z, _, _ = solve_dp_eps3(jobs, m, V, eps)
    elapsed = time.time() - t0

    z_dp, _ = solve_dp3(jobs, m, V)
    ratio = z / z_dp if z_dp else float('nan')

    print(f"Zbar3 = {z}")
    print(f"Z3* = {z_dp}")
    print(f"Zbar3/Z3* = {ratio:.6f}")
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
