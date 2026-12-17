import random
import time


# 实验配置
CONFIG = dict(
    m=2,
    n=3,

    p_max=10,
    w_max=10,
    e_max=30,

    U=36,             # 最大加权完工时间约束 WCmax(A) <= U

    seed=1234,
)


# 按配置随机生成实例，并按 w_j 非增（LW 序）重新编号
def gen_instance(cfg):
    m, n = cfg["m"], cfg["n"]
    p_max, w_max, e_max = cfg["p_max"], cfg["w_max"], cfg["e_max"]
    rng = random.Random(cfg["seed"])

    jobs = [(rng.randint(1, p_max), rng.randint(1, w_max),
             rng.randint(1, e_max)) for _ in range(n)]
    jobs.sort(key=lambda j: -j[1])
    return jobs, m


# 返回 (最优目标值 Z2*, 调度明细列表)
def solve_dp2(jobs, m, U):
    n = len(jobs)

    # 同 (T, L) 只保留 E 最小者
    def offer(cur, key, E, prev, act):
        old = cur.get(key)
        if old is None or E < old[0]:
            cur[key] = (E, prev, act)

    # layers[j]: 第 j 层状态表（已处理前 j 个工件）
    # 状态 (T, L)：已接受工件总加工时间、最大加工时间
    # 值 (E, prev_key, action)：该状态下最小总拒绝成本 E、上一层状态键、本层决策
    # action 说明：('A', -1) 工件被接受；('R', -1) 工件被拒绝
    layers = [dict() for _ in range(n + 1)]
    layers[0][(0, 0)] = (0, None, None)

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        for key, (E, _, _) in layers[j - 1].items():
            T, L = key

            # 情形 1：J_j 被拒绝
            offer(cur, (T, L), E + e_j, key, ('R', -1))

            # 情形 2：J_j 被接受，按 LW 序排在最后（引理 3.1、3.2）
            # 仅当 w_j C_j <= U 时该接受决策可行
            T2 = T + p_j
            L2 = max(L, p_j)
            C_j = T2 + (m - 1) * L2
            if w_j * C_j <= U:
                offer(cur, (T2, L2), E, key, ('A', -1))

    # 取 E 最小者并回溯
    best_key, best = min(layers[n].items(), key=lambda kv: kv[1][0])
    E_star = best[0]
    decisions = []
    key = best_key
    for j in range(n, 0, -1):
        E, prev, act = layers[j][key]
        decisions.append(act)
        key = prev
    decisions.reverse()

    return E_star, build_schedule(jobs, m, decisions)


# 按 LW 序还原同排序
def build_schedule(jobs, m, decisions):
    accepted = [j for j, (kind, _) in enumerate(decisions) if kind == 'A']
    rows = []
    S = 0
    Lmax = 0
    for pos, j in enumerate(accepted, start=1):
        p_j, w_j, _ = jobs[j]
        S += p_j
        Lmax = max(Lmax, p_j)
        C = S + (m - 1) * Lmax
        rows.append(dict(pos=pos, job=j + 1, p=p_j, w=w_j, C=C, wC=w_j * C))
    return rows


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    U = cfg["U"]

    print(f"实例,m={m},n={len(jobs)},p_max={cfg['p_max']},w_max={cfg['w_max']},"
          f"e_max={cfg['e_max']},U={U},seed={cfg['seed']}")
    print("随机生成的作业（工件,p,w,e），按 LW 序：")
    for j, (p_j, w_j, e_j) in enumerate(jobs, start=1):
        print(f"J{j},{p_j},{w_j},{e_j}")

    t0 = time.time()
    z, rows = solve_dp2(jobs, m, U)
    elapsed = time.time() - t0

    accepted = {r['job'] - 1 for r in rows}
    rejected = [j + 1 for j in range(len(jobs)) if j not in accepted]
    wcmax = max((r['wC'] for r in rows), default=0)

    print(f"最优目标函数值 Z2* = {z}")
    print(f"最大加权完工时间 WCmax = {wcmax} (<= U = {U})")
    print("调度（位置,作业,p,w,完工时间C,w*C）：")
    for r in rows:
        print(f"{r['pos']},J{r['job']},{r['p']},{r['w']},{r['C']},{r['wC']}")
    print("拒绝," + (",".join(f"J{j}" for j in rejected) if rejected else "无"))
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
