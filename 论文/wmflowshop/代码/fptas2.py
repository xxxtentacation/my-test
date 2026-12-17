import random
import time
from fractions import Fraction

from dp2 import build_schedule, gen_instance


# 实验配置
CONFIG = dict(
    m=2,
    n=3,

    p_max=10,
    w_max=10,
    e_max=30,

    U=36,             # 最大加权完工时间约束 WCmax(A) <= U

    seed=1234,
    eps=0.2,          # FPTAS 近似参数 ε 
    use_bip=True,     # 是否执行 BIP 区间收缩
)


# 给定接受集，记算 (WCmax(A), 总拒绝成本)
def eval_accepted(jobs, m, accepted):
    accepted = set(accepted)
    S = L = F = 0
    
    # LW 序 
    for j in sorted(accepted):
        p_j, w_j, _ = jobs[j]
        S += p_j
        L = max(L, p_j)
        F = max(F, w_j * (S + (m - 1) * L))
    E = sum(jobs[j][2] for j in range(len(jobs)) if j not in accepted)
    return F, E


# 求解辅助问题 P_Aux：在 WCmax(A) <= U 下最小化 max{e_j : J_j ∈ R}
# 按拒绝成本从大到小取前缀接受，二分找最大可行前缀长度 υ
# 返回 (Z_Aux*, 最优辅助解接受集)
def solve_aux(jobs, m, U):
    n = len(jobs)
    order = sorted(range(n), key=lambda j: -jobs[j][2])

    def feasible(ups):
        accepted = set(order[:ups])
        F, _ = eval_accepted(jobs, m, accepted)
        return F <= U

    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if feasible(mid):
            lo = mid
        else:
            hi = mid - 1

    ups = lo
    if ups == n:
        return 0, set(range(n))
    return jobs[order[ups]][2], set(order[:ups])


# Algorithm DP^ε_2(Z2LB, Z2UB)近似过程
# 返回 (Zbar2, 调度明细, 决策)
def solve_dp_eps2(jobs, m, U, ZLB, ZUB, eps):
    n = len(jobs)
    eps_f = Fraction(str(eps))
    ZLB_f = Fraction(ZLB)
    ZUB_f = Fraction(ZUB)

    # θ_2 = ε Z2LB / n
    theta = eps_f * ZLB_f / n         
             
    # 剪枝阈值 Z2UB + ε Z2LB
    cutoff = ZUB_f + eps_f * ZLB_f             

    # Δ_2(x) = floor(x / θ_2)：把 θ 写成 num/den 后用整数运算加速
    num = theta.denominator
    den = theta.numerator
    cutoff_num = cutoff.numerator
    cutoff_den = cutoff.denominator

    def Delta(x):
        return (x * num) // den

    # x <= cutoff，用整数交叉相乘判断
    def within(x):                              
        return x * cutoff_den <= cutoff_num

    # layers[j]: 按标签组织的第 j 层状态表（标签 = (L, Δ(E))）
    # 值 (T, L, E, prev_label, action)：同标签只保留 T 最小者
    # action 说明：('A', -1) 工件被接受；('R', -1) 工件被拒绝
    layers = [dict() for _ in range(n + 1)]
    layers[0][(0, Delta(0))] = (0, 0, 0, None, None)

    def offer(cur, label, T, L, E, prev_label, act):
        old = cur.get(label)
        
        # 同标签只保留 T 最小者
        if old is None or T < old[0]:
            cur[label] = (T, L, E, prev_label, act)

    for j in range(1, n + 1):
        p_j, w_j, e_j = jobs[j - 1]
        cur = layers[j]
        for label, (T, L, E, _, _) in layers[j - 1].items():
            # 拒绝 J_j：E' = E + e_j，标签 (L, Δ(E+e_j))
            if within(E + e_j):
                new_label = (L, Delta(E + e_j))
                offer(cur, new_label, T, L, E + e_j, label, ('R', -1))

            # 接受 J_j：按 LW 序排在最后，需满足硬约束 w_j C_j <= U
            T2 = T + p_j
            L2 = max(L, p_j)
            C_j = T2 + (m - 1) * L2
            if w_j * C_j <= U:
                # 标签 (L', Δ(E))
                new_label = (L2, Delta(E))
                offer(cur, new_label, T2, L2, E, label, ('A', -1))

    # 在 K^ε_n 中取 E 最小者并回溯
    best_label = min(layers[n], key=lambda lb: layers[n][lb][2])
    T, L, E, _, _ = layers[n][best_label]

    decisions = []
    label = best_label
    for j in range(n, 0, -1):
        Tj, Lj, Ej, prev_label, act = layers[j][label]
        decisions.append(act)
        label = prev_label
    decisions.reverse()

    return E, build_schedule(jobs, m, decisions), decisions


# 区间收缩：取 X = 2*ZLB（即近似参数 ε_bip = X/ZLB = 2）跑一次 DP^ε_2，
# 返回的解 Zbar 满足 Zbar <= Z2* + X，于是 Zbar - X <= Z2* <= Zbar，
# 新区间比值 Zbar / max(ZLB, Zbar - X) <= 3。
def shrink_bounds(jobs, m, U, ZLB, ZUB):
    eps_bip = Fraction(2)
    zbar, _, _ = solve_dp_eps2(jobs, m, U, ZLB, ZUB, eps_bip)
    X = 2 * ZLB
    lb_new = max(Fraction(ZLB), Fraction(zbar) - X)
    ub_new = min(Fraction(ZUB), Fraction(zbar))
    return lb_new, ub_new


def main():
    cfg = CONFIG
    jobs, m = gen_instance(cfg)
    n = len(jobs)
    U = cfg["U"]
    eps = cfg["eps"]

    print(f"实例,m={m},n={n},p_max={cfg['p_max']},w_max={cfg['w_max']},"
          f"e_max={cfg['e_max']},U={U},seed={cfg['seed']},eps={eps}")
    print("随机生成的作业（工件,p,w,e），按 LW 序：")
    for j, (p_j, w_j, e_j) in enumerate(jobs, start=1):
        print(f"J{j},{p_j},{w_j},{e_j}")

    t0 = time.time()

    # Step 1：二分求解 P_Aux，得 Z_Aux*
    # 论文等式 (12) 与 Corollary 5.1 给出 Z_Aux* <= Z2* <= n*Z_Aux*
    Z_AUX, _ = solve_aux(jobs, m, U)

    if Z_AUX == 0:
        # 接受全部工件并按 LW 序调度即为 P2 最优解
        rows = build_schedule(jobs, m, [('A', -1)] * n)
        z = 0
        elapsed = time.time() - t0
        print("Aux 目标值 Z_Aux* = 0，接受全部工件即为最优解")
        print(f"FPTAS 目标函数值 Zbar2 = {z}")
        print("调度（位置,作业,p,w,完工时间C,w*C）：")
        for r in rows:
            print(f"{r['pos']},J{r['job']},{r['p']},{r['w']},{r['C']},{r['wC']}")
        print("拒绝,无")
        print(f"耗时 {elapsed:.4f} s")
        return

    ZLB = Fraction(Z_AUX, 1)
    ZUB = Fraction(n * Z_AUX, 1)

    # Step 2：收缩区间到 [Z2LB', 3*Z2LB']
    if cfg.get("use_bip", True):
        ZLB2, ZUB2 = shrink_bounds(jobs, m, U, ZLB, ZUB)
    else:
        ZLB2, ZUB2 = ZLB, ZUB

    # Step 3：运行 Algorithm DP^ε_2(Z2LB, Z2UB)
    z, rows, decisions = solve_dp_eps2(jobs, m, U, ZLB2, ZUB2, eps)

    elapsed = time.time() - t0

    accepted = {r['job'] - 1 for r in rows}
    rejected = [j + 1 for j in range(n) if j not in accepted]
    wcmax = max((r['wC'] for r in rows), default=0)

    print(f"Aux 目标值 Z_Aux* = {Z_AUX}")
    print(f"下界 Z2LB = Z_Aux* = {Z_AUX}")
    print(f"上界 Z2UB = n*Z_Aux* = {n}*{Z_AUX} = {ZUB}")
    if cfg.get("use_bip", True):
        print(f"收缩后 Z2LB' = {float(ZLB2):.4f}, Z2UB' = {float(ZUB2):.4f} "
              f"(比值 {float(ZUB2 / ZLB2):.3f})")
    print(f"FPTAS 目标函数值 Zbar2 = {z}")
    print(f"最大加权完工时间 WCmax = {wcmax} (<= U = {U})")
    print("调度（位置,作业,p,w,完工时间C,w*C）：")
    for r in rows:
        print(f"{r['pos']},J{r['job']},{r['p']},{r['w']},{r['C']},{r['wC']}")
    print("拒绝," + (",".join(f"J{j}" for j in rejected) if rejected else "无"))
    print(f"耗时 {elapsed:.4f} s")


if __name__ == "__main__":
    main()
