import random
import time
from fractions import Fraction

from dp1 import build_schedule, gen_instance


# 实验配置
CONFIG = dict(
    m=2,
    n=3,

    p_max=10,
    w_max=10,
    e_max=30,

    seed=1234,
    eps=0.2,          # FPTAS 近似参数 ε 
    use_bip=True,     # 是否执行 BIP 区间收缩
)


# 给定接受集，按引理 3.1 算目标值 (目标值, WCmax(A), 拒绝成本)
def eval_accepted(jobs, m, accepted):
    accepted = set(accepted)
    S = L = 0
    F = 0
    for j in sorted(accepted):                  # LW 序 = 编号顺序
        p_j, w_j, _ = jobs[j]
        S += p_j
        L = max(L, p_j)
        F = max(F, w_j * (S + (m - 1) * L))
    E = sum(jobs[j][2] for j in range(len(jobs)) if j not in accepted)
    return E + F, F, E


# Algorithm H1（图 2 Step 1）：n-近似算法，返回 (Z_H1, 接受集)
def solve_H1(jobs, m):
    n = len(jobs)
    best = None
    for e in sorted(set([j[2] for j in jobs] + [0])):
        accepted = [j for j in range(n) if jobs[j][2] > e]
        val, _, _ = eval_accepted(jobs, m, accepted)
        if best is None or val < best[0]:
            best = (val, accepted)
    return best


# Algorithm DP^ε_1(Z1LB, Z1UB)近似过程
# 返回 (Zbar1, 调度明细, 决策)
def solve_dp_eps(jobs, m, ZLB, ZUB, eps):
    n = len(jobs)
    eps_f = Fraction(str(eps))
    ZLB_f = Fraction(ZLB)
    ZUB_f = Fraction(ZUB)

    theta = eps_f * ZLB_f / (2 * n)             # θ_1 = ε Z1LB / (2n)
    cutoff = ZUB_f + eps_f * ZLB_f / 2          # 剪枝阈值 Z1UB + ε Z1LB / 2

    # Δ_1(x) = floor(x / θ_1)：把 θ 写成 num/den 后用整数运算加速
    num = theta.denominator
    den = theta.numerator
    cutoff_num = cutoff.numerator
    cutoff_den = cutoff.denominator

    def Delta(x):
        return (x * num) // den

    def within(x):                              # x <= cutoff，用整数交叉相乘判断
        return x * cutoff_den <= cutoff_num

    # layers[j]: 按标签组织的第 j 层状态表（标签 = (L, Δ(E), Δ(F))）
    #   值 (T, L, E, F, prev_label, action)：同标签只保留 T 最小者
    # action 说明：('A', -1) 工件被接受；('R', -1) 工件被拒绝
    layers = [dict() for _ in range(n + 1)]
    layers[0][(0, Delta(0), Delta(0))] = (0, 0, 0, 0, None, None)

    def offer(cur, label, T, L, E, F, prev_label, act):
        old = cur.get(label)
        if old is None or T < old[0]:           # 同标签只保留 T 最小者
            cur[label] = (T, L, E, F, prev_label, act)

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        for label, (T, L, E, F, _, _) in layers[j - 1].items():
            # 拒绝 J_j：E' = E + e_j，标签 (L, Δ(E+e_j), Δ(F))
            if within(E + e_j):
                new_label = (L, Delta(E + e_j), Delta(F))
                offer(cur, new_label, T, L, E + e_j, F, label, ('R', -1))

            # 接受 J_j：按 LW 序排在最后，f_j = w_j (T + p_j + (m-1) max{L, p_j})
            T2 = T + p_j
            L2 = max(L, p_j)
            f_j = w_j * (T2 + (m - 1) * L2)
            if within(f_j):
                F2 = max(F, f_j)
                new_label = (L2, Delta(E), Delta(F2))   # 标签 (L', Δ(E), Δ(F'))
                offer(cur, new_label, T2, L2, E, F2, label, ('A', -1))

    # 在 H^ε_n 中取 E + F 最小者并回溯
    best_label = min(layers[n], key=lambda lb: layers[n][lb][2] + layers[n][lb][3])
    T, L, E, F, _, _ = layers[n][best_label]

    decisions = []
    label = best_label
    for j in range(n, 0, -1):
        Tj, Lj, Ej, Fj, prev_label, act = layers[j][label]
        decisions.append(act)
        label = prev_label
    decisions.reverse()

    return E + F, build_schedule(jobs, m, decisions), decisions


# 把 [ZLB, ZUB] 收缩成 [ZLB', 3*ZLB']
# 取 X = 2*ZLB（即近似参数 ε_bip = X/ZLB = 2，θ = X/(2n) = ZLB/n）跑一次 AR，
# 返回的解 Zbar 满足 Zbar <= Z* + X，于是 Zbar - X <= Z* <= Zbar，
# 新区间比值 Zbar / max(ZLB, Zbar - X) <= 3。
def shrink_bounds(jobs, m, ZLB, ZUB):
    eps_bip = Fraction(2)
    zbar, _, _ = solve_dp_eps(jobs, m, ZLB, ZUB, eps_bip)
    X = 2 * ZLB
    lb_new = max(Fraction(ZLB), Fraction(zbar) - X)
    ub_new = min(Fraction(ZUB), Fraction(zbar))
    return lb_new, ub_new


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    n = len(jobs)
    eps = cfg["eps"]

    print(f"实例,m={m},n={n},p_max={cfg['p_max']},w_max={cfg['w_max']},"
          f"e_max={cfg['e_max']},seed={cfg['seed']},eps={eps}")
    print("随机生成的作业（工件,p,w,e），按 LW 序：")
    for j, (p_j, w_j, e_j) in enumerate(jobs, start=1):
        print(f"J{j},{p_j},{w_j},{e_j}")

    t0 = time.time()

    # Step 1：Algorithm H1 求 Z_H1，得 Z1LB = Z_H1 / n，Z1UB = Z_H1
    Z_H1, _ = solve_H1(jobs, m)
    ZLB = Fraction(Z_H1, n)
    ZUB = Fraction(Z_H1, 1)

    # Step 2：收缩区间到 [Z1LB', 3*Z1LB']
    if cfg.get("use_bip", True):
        ZLB2, ZUB2 = shrink_bounds(jobs, m, ZLB, ZUB)
    else:
        ZLB2, ZUB2 = ZLB, ZUB

    # Step 3：运行 Algorithm DP^ε_1(Z1LB, Z1UB)
    z, rows, decisions = solve_dp_eps(jobs, m, ZLB2, ZUB2, eps)

    elapsed = time.time() - t0

    accepted = {r['job'] - 1 for r in rows}
    rejected = [j + 1 for j in range(n) if j not in accepted]

    print(f"H1 目标值 Z_H1 = {Z_H1}")
    print(f"下界 Z1LB = Z_H1/n = {Z_H1}/{n} = {float(ZLB):.4f}")
    print(f"上界 Z1UB = Z_H1 = {ZUB}")
    if cfg.get("use_bip", True):
        print(f"收缩后 Z1LB' = {float(ZLB2):.4f}, Z1UB' = {float(ZUB2):.4f} "
              f"(比值 {float(ZUB2 / ZLB2):.3f})")
    print(f"FPTAS 目标函数值 Zbar1 = {z}")
    print("调度（位置,作业,p,w,完工时间C,w*C）：")
    for r in rows:
        print(f"{r['pos']},J{r['job']},{r['p']},{r['w']},{r['C']},{r['wC']}")
    print("拒绝," + (",".join(f"J{j}" for j in rejected) if rejected else "无"))
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
