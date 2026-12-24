import random
import time
from bisect import bisect_right


# 实验配置
CONFIG = dict(
    m=2,
    n=100,

    p_max=100,
    w_max=100,

    seed=1111,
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
    for pos, j in enumerate([j for j, (kind, _) in enumerate(decisions)
                              if kind == 'A'], start=1):
        p_j, w_j, _ = jobs[j]
        S += p_j
        L = max(L, p_j)
        C = S + (m - 1) * L
        rows.append(dict(pos=pos, job=j + 1, p=p_j, w=w_j, C=C, wC=w_j * C))
    return rows


def solve_dp3(jobs, m, V):
    n = len(jobs)
    sum_p = sum(j[0] for j in jobs)
    max_p = max((j[0] for j in jobs), default=0)
    max_w = max((j[1] for j in jobs), default=0)
    sum_e = sum(j[2] for j in jobs)

    Lbase = max_p + 1
    Ebase = sum_e + 1
    LEbase = Lbase * Ebase

    max_F = max_w * (sum_p + (m - 1) * max_p)
    bits_F = max(1, max_F.bit_length())
    mask_F = (1 << bits_F) - 1
    shift_prev = bits_F + 1

    layers = [dict() for _ in range(n + 1)]
    layers[0][0] = 0

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        p_shift = p_j * LEbase

        for key, val in layers[j - 1].items():
            F = (val >> 1) & mask_F
            T, rem = divmod(key, LEbase)
            L, E = divmod(rem, Ebase)

            # 拒绝 J_j，总拒绝成本不能超过 V
            E2 = E + e_j
            if E2 <= V:
                new_key = key + e_j
                old = cur.get(new_key)
                if old is None or F < ((old >> 1) & mask_F):
                    cur[new_key] = (key << shift_prev) | (F << 1)

            # 接受 J_j
            T2 = T + p_j
            L2 = p_j if p_j > L else L
            c = w_j * (T2 + (m - 1) * L2)
            F2 = F if F > c else c
            new_key = key + p_shift + (L2 - L) * Ebase
            old = cur.get(new_key)
            if old is None or F2 < ((old >> 1) & mask_F):
                cur[new_key] = (key << shift_prev) | (F2 << 1) | 1

        # Lemma 4.1：同 L 下被 (T,E,F) 都不差的状态支配则删除
        layers[j] = dominance([
            (key // LEbase, (key % LEbase) // Ebase, key % Ebase,
             (val >> 1) & mask_F, key, val)
            for key, val in cur.items()
        ])

    best_key = None
    best_F = None
    for key, val in layers[n].items():
        F = (val >> 1) & mask_F
        if best_F is None or F < best_F:
            best_F = F
            best_key = key

    decisions = []
    key = best_key
    for j in range(n, 0, -1):
        val = layers[j][key]
        decisions.append(('A', -1) if (val & 1) else ('R', -1))
        key = val >> shift_prev
    decisions.reverse()

    return best_F, build_schedule(jobs, m, decisions)


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    V = cfg["V"]

    t0 = time.time()
    z, _ = solve_dp3(jobs, m, V)
    elapsed = time.time() - t0

    print(f"Z3* = {z}")
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
