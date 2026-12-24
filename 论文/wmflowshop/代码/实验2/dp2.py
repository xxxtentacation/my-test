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


def solve_dp2(jobs, m, U):
    n = len(jobs)
    sum_p = sum(j[0] for j in jobs)
    max_p = max((j[0] for j in jobs), default=0)
    sum_e = sum(j[2] for j in jobs)

    Lbase = max_p + 1
    bits_E = max(1, sum_e.bit_length())
    mask_E = (1 << bits_E) - 1
    shift_prev = bits_E + 1

    layers = [dict() for _ in range(n + 1)]
    layers[0][0] = 0

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]

        for key, val in layers[j - 1].items():
            E = (val >> 1) & mask_E
            T, L = divmod(key, Lbase)

            # 拒绝 J_j
            E2 = E + e_j
            old = cur.get(key)
            if old is None or E2 < ((old >> 1) & mask_E):
                cur[key] = (key << shift_prev) | (E2 << 1)

            # 接受 J_j
            T2 = T + p_j
            L2 = p_j if p_j > L else L
            if w_j * (T2 + (m - 1) * L2) <= U:
                new_key = T2 * Lbase + L2
                old = cur.get(new_key)
                if old is None or E < ((old >> 1) & mask_E):
                    cur[new_key] = (key << shift_prev) | (E << 1) | 1

        # Lemma 5.1：同 L 下被 (T,E) 都不差的状态支配则删除
        layers[j] = dominance([
            (key // Lbase, key % Lbase, (val >> 1) & mask_E, key, val)
            for key, val in cur.items()
        ])

    best_key = None
    best_E = None
    for key, val in layers[n].items():
        E = (val >> 1) & mask_E
        if best_E is None or E < best_E:
            best_E = E
            best_key = key

    decisions = []
    key = best_key
    for j in range(n, 0, -1):
        val = layers[j][key]
        decisions.append(('A', -1) if (val & 1) else ('R', -1))
        key = val >> shift_prev
    decisions.reverse()

    return best_E, build_schedule(jobs, m, decisions)


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    U = cfg["U"]

    t0 = time.time()
    z, _ = solve_dp2(jobs, m, U)
    elapsed = time.time() - t0

    print(f"Z2* = {z}")
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
