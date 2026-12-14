# -*- coding: utf-8 -*-
"""
同速机口径（Pm -> F2）下近似常数与下界族的穷举核对。

核对《下界分析.md》中的命题（m 台同速机，工序时间与机号无关）：
  T1  前缀比 gamma <= 2 - 1/m：贪心前缀 makespan <= (2-1/m) * OPT^Pm(S_k)（Graham 列表调度界）
  T2  加性形式：贪心前缀 makespan <= (1/m) * P(S_k) + (1-1/m) * p_max(S_k)
  T3  组件槽下界 LB^Pm(S_k) <= OPT^Pm(S_k)，且 OPT^Pm(S_k) <= 贪心前缀 makespan
  T4  ALG <= (4-1/m) * OPT
  T5  ALG <= (4-1/m) * LB
  T6  Rmax_k（权重前缀内作业的组件完工上确界）= 贪心前缀 makespan

用法：python test_pm_theory.py
"""
from __future__ import annotations
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import milp_rm_f2_wcmax as M

EPS = 1e-9


def weight_classes(inst):
    """按权重降序分组：[[jobs], W]，顺序为 W_1 > W_2 > ... """
    order = sorted(range(inst.n), key=lambda j: (-inst.w[j], -inst.total_p[j]))
    out = []
    cur = []
    curw = None
    for j in order:
        if curw is not None and inst.w[j] != curw:
            out.append((cur, curw))
            cur = []
        curw = inst.w[j]
        cur.append(j)
    if cur:
        out.append((cur, curw))
    return out


def greedy_prefix(inst):
    """逐权重类贪心分配（同 greedy_lw），返回 [(S_k, W_k, makespan_k, assign, seq)]。

    S_k 为权重不低于 W_k 的全部作业（权重前缀）。
    """
    classes = weight_classes(inst)
    load = [0] * inst.m
    assign = [[0] * inst.q[j] for j in range(inst.n)]
    seq = []
    res = []
    prefix = []
    for jobs, wv in classes:
        for j in jobs:
            for r in range(inst.q[j]):
                i = min(range(inst.m), key=lambda i: (load[i] + inst.op_times[j][r][i], i))
                assign[j][r] = i
                load[i] += inst.op_times[j][r][i]
            seq.append(j)
            prefix.append(j)
        res.append((list(prefix), wv, max(load), [list(a) for a in assign], list(seq)))
    return res


def opt_makespan_of_ops(inst, jobs):
    """S 的全部工序在 m 台同速机上的最小 makespan（精确枚举分配）。"""
    ops = [inst.op_times[j][r][0] for j in jobs for r in range(inst.q[j])]
    best = float("inf")
    for combo in itertools.product(range(inst.m), repeat=len(ops)):
        load = [0] * inst.m
        for p, i in zip(ops, combo):
            load[i] += p
        best = min(best, max(load))
    return best


def lb_pm(inst, jobs):
    """LB^Pm(S) = max{ max_{l in S} max_r p_{o_{l,r}}, (1/m) sum_{l in S} sum_r p }"""
    ps = [inst.op_times[j][r][0] for j in jobs for r in range(inst.q[j])]
    return max(max(ps), sum(ps) / inst.m)


def main():
    rng = random.Random(20261215)
    stats = {"cases": 0, "t1_fail": 0, "t2_fail": 0, "t3_fail": 0, "t4_fail": 0,
             "t5_fail": 0, "t6_fail": 0, "prefix_checked": 0,
             "worst_gamma": 0.0, "worst_alb_over_opt": 0.0, "worst_alb_over_lb": 0.0}
    examples = []
    for t in range(40):
        n = rng.choice([3, 4, 5])
        m = rng.choice([2, 3])
        q = rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                  p_max=rng.choice([6, 10, 20]), w_max=rng.choice([5, 20, 50]),
                                  op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        stats["cases"] += 1
        cap = 2.0 - 1.0 / m
        lb = M.lower_bound(inst)["LB"]
        assign, seq, alg = M.greedy_lw(inst)
        opt = M.brute_force_full(inst)
        stats["worst_alb_over_opt"] = max(stats["worst_alb_over_opt"], alg / max(opt, EPS))
        stats["worst_alb_over_lb"] = max(stats["worst_alb_over_lb"], alg / max(lb, EPS))
        if alg > cap * opt + 1e-6:
            stats["t4_fail"] += 1
            examples.append(["T4", n, m, q, alg, opt])
        # 相对下界族：ALG <= (4-1/m) * LB（Graham 加性形式与 LB^Pm 同源）
        if alg > (cap + 2.0) * lb + 1e-6:
            stats["t5_fail"] += 1
            examples.append(["T5", n, m, q, alg, lb])

        for jobs, wv, mk, asg, sq in greedy_prefix(inst):
            stats["prefix_checked"] += 1
            ps = [inst.op_times[j][r][0] for j in jobs for r in range(inst.q[j])]
            pmax = max(ps)
            P = sum(ps)
            optk = opt_makespan_of_ops(inst, jobs)
            if mk > cap * optk + 1e-6:
                stats["t1_fail"] += 1
                examples.append(["T1", n, m, q, mk, optk])
            if mk > P / m + (1.0 - 1.0 / m) * pmax + 1e-6:
                stats["t2_fail"] += 1
                examples.append(["T2", n, m, q, mk, P / m + (1.0 - 1.0 / m) * pmax])
            if lb_pm(inst, jobs) > optk + 1e-6:
                stats["t3_fail"] += 1
                examples.append(["T3", n, m, q])
            fd = M.forward_codification(inst, asg, sq)
            rmax = max(fd["R"][j] for j in jobs)
            if abs(rmax - mk) > 1e-6:
                stats["t6_fail"] += 1
                examples.append(["T6", n, m, q, rmax, mk])
            stats["worst_gamma"] = max(stats["worst_gamma"], mk / max(optk, EPS))
    stats["examples"] = examples[:8]
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    bad = any(stats[k] for k in ("t1_fail", "t2_fail", "t3_fail", "t4_fail", "t5_fail", "t6_fail"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())