# -*- coding: utf-8 -*-
"""
分支定界新引理的验证脚本（穷举，小规模）：
  L1 阶段一分配的严格 Pareto 支配：同位置下负载向量被严格分量支配的分支可剪，且不丢最优解
  L2 两阶段相邻交换的完全支配判据：交换相邻作业会同时改变预装配负载与释放时刻，
     故判据必须连预装配出口状态一起比较
  L3 块级状态压缩：同一权重块内 (gamma_k, tau_k) 相同的排列，对后续无影响
用法：python test_bb_lemmas.py
"""
from __future__ import annotations
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import milp_rm_f2_wcmax as M

INF = float("inf")


def two_stage_eval(order, jobs, assign, inst, loads, alpha, beta):
    """按给定顺序做一次两阶段局部评价：返回 (出口负载, alpha_end, beta_end, 加权贡献max)。"""
    nl = list(loads)
    Rs = {}
    for j in order:
        worst = 0.0
        for r, i in enumerate(assign[j]):
            nl[i] += inst.op_times[j][r][i]
            worst = max(worst, nl[i])
        Rs[j] = worst
    c1, c2 = alpha, beta
    contrib = {}
    for j in order:
        cc1 = max(c1, Rs[j]) + inst.a[j]
        cc2 = max(c2, cc1) + inst.b[j]
        c1, c2 = cc1, cc2
        contrib[j] = cc2
    phi = max(inst.w[j] * contrib[j] for j in order)
    return nl, c1, c2, phi


def dominates(ev2, ev1):
    """ev2 支配 ev1：出口负载逐分量 <=，alpha/beta <=，且加权贡献 <=。"""
    l2, a2, b2, p2 = ev2
    l1, a1, b1, p1 = ev1
    if any(l2[x] > l1[x] + 1e-12 for x in range(len(l2))):
        return False
    if a2 > a1 + 1e-12 or b2 > b1 + 1e-12:
        return False
    if p2 > p1 + 1e-12:
        return False
    # 必须严格更优：平局时两个分支都要保留
    strict = (any(l2[x] < l1[x] - 1e-12 for x in range(len(l2)))
              or a2 < a1 - 1e-12 or b2 < b1 - 1e-12 or p2 < p1 - 1e-12)
    return strict


def restricted_best(inst, use_pareto=True, use_pair=True):
    """受剪枝约束的搜索：Pareto 分配剪枝 + 两阶段相邻交换支配剪枝。"""
    n, m = inst.n, inst.m
    order_by_w = sorted(range(n), key=lambda j: (-inst.w[j], inst.a[j] + inst.b[j]))
    best = INF

    def dfs(idx, seq, loads, assign, alpha, beta, prev, base):
        nonlocal best
        if idx == n:
            obj = M.forward_codification(inst, assign, list(seq))["obj"]
            if obj < best:
                best = obj
            return
        for j in order_by_w:
            if j in seq:
                continue
            cands = []
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                nl = list(loads)
                for r, i in enumerate(combo):
                    nl[i] += inst.op_times[j][r][i]
                cands.append((combo, nl))
            if use_pareto:
                keep = []
                for combo, nl in cands:
                    dom = False
                    for combo2, nl2 in cands:
                        if combo2 == combo:
                            continue
                        ge = all(nl2[x] <= nl[x] for x in range(m))
                        gt = any(nl2[x] < nl[x] for x in range(m))
                        if ge and gt:
                            dom = True; break
                    if not dom:
                        keep.append((combo, nl))
                cands = keep
            for combo, nl in cands:
                if use_pair and prev is not None and inst.w[prev] == inst.w[j]:
                    b_loads, b_alpha, b_beta = base
                    assign[j] = list(combo)
                    ev_ij = two_stage_eval([prev, j], [prev, j], assign, inst, b_loads, b_alpha, b_beta)
                    ev_ji = two_stage_eval([j, prev], [prev, j], assign, inst, b_loads, b_alpha, b_beta)
                    if dominates(ev_ji, ev_ij):
                        continue
                assign[j] = list(combo)
                nl2, c1, c2, _ = two_stage_eval([j], [j], assign, inst, loads, alpha, beta)
                new_base = (loads, alpha, beta) if prev is not None else base
                dfs(idx + 1, seq + [j], nl, assign, c1, c2, j, new_base)

    dfs(0, [], [0.0] * m, [None] * n, 0.0, 0.0, None, ([0.0] * m, 0.0, 0.0))
    return best


def check_block_compression(inst):
    """L3：同一权重块内 (gamma_k, tau_k) 相同（且块权重相同）的两个排列，最终目标值应相同。"""
    n, m = inst.n, inst.m
    groups = {}
    for seq in itertools.permutations(range(n)):
        for assign in itertools.product(range(m), repeat=sum(inst.q)):
            amap = {}
            idx = 0
            for j in range(n):
                amap[j] = list(assign[idx:idx + inst.q[j]])
                idx += inst.q[j]
            fd = M.forward_codification(inst, amap, list(seq))
            prof = []
            cur_w = None; cur = []
            for k, j in enumerate(seq):
                if cur_w is not None and inst.w[j] != cur_w:
                    prof.append((cur_w, round(fd["C1"][seq[cur[-1]]], 9), round(fd["C"][seq[cur[-1]]], 9)))
                    cur = []
                cur_w = inst.w[j]; cur.append(k)
            if cur:
                prof.append((cur_w, round(fd["C1"][seq[cur[-1]]], 9), round(fd["C"][seq[cur[-1]]], 9)))
            key = tuple(prof)
            obj = fd["obj"]
            if key in groups:
                if abs(groups[key] - obj) > 1e-9:
                    return False, (seq, key, groups[key], obj)
            else:
                groups[key] = obj
    return True, None


def main():
    rng = random.Random(20261213)
    stats = {"cases": 0, "pareto_loss": 0, "pair_loss": 0, "block_fail": 0}
    worst = []
    for t in range(80):
        n = rng.choice([3, 4, 5])
        m = rng.choice([2, 3])
        q = rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                  p_max=rng.choice([6, 10]), w_max=rng.choice([5, 20]),
                                  op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        stats["cases"] += 1
        opt = M.brute_force_full(inst)
        rp = restricted_best(inst, use_pareto=True, use_pair=False)
        rr = restricted_best(inst, use_pareto=True, use_pair=True)
        if rp > opt + 1e-9:
            stats["pareto_loss"] += 1; worst.append(["pareto", n, m, q, opt, rp])
        if rr > opt + 1e-9:
            stats["pair_loss"] += 1; worst.append(["pair", n, m, q, opt, rr])
        if n <= 4 and q == 1:
            ok, info = check_block_compression(inst)
            if not ok:
                stats["block_fail"] += 1; worst.append(["block", n, m, q, str(info)])
    stats["worst"] = worst[:5]
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0 if (stats["pareto_loss"] == 0 and stats["pair_loss"] == 0 and stats["block_fail"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())