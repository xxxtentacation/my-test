# -*- coding: utf-8 -*-
"""
分支策略评价的核对脚本（穷举 / 小规模 / 固定随机种子，可复现）

与《分支定界方法.md》的条目一一对应：
  E1  D4（预装配机分配支配）反例：条件成立但最优解必须使用被"支配"的机器
  E2  D1（权重—期限支配）：(a) 固定释放时刻解释下是否蕴含 (BB19)；(b) P2' 下交换会翻转 R 的次序
  E3  P9 去掉"同块同权"限制后仍不丢最优
  E4  P8 平局代表元（负载向量相同的候选只保留一个）仍不丢最优
  E5  q=1 时 P8 空转（没有任何候选被严格支配）
  E6  P11 节点级 EDD 必要性：可行节点从不被剪；并与 P1/P2/P3 比较检出率
  E7  强化下界：节点级 (BB8) 强化、节点级槽位下界、(BB21) 第二项改用"剩余集前 j 重"
  E8  P10 被 P6 包含；B3 缺少"固定 sigma"假设时的反例
  E9  P7（对称性）在无关机实例上的适用面

用法：python test_bb_eval.py
"""
from __future__ import annotations
import itertools, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import milp_rm_f2_wcmax as M
import test_bb_lemmas as T

INF = float("inf")
EPS = 1e-9


# ---------------------------------------------------------------- 节点状态 ---
def node_state(inst, prefix, aprefix):
    loads = [0.0] * inst.m
    alpha = beta = 0.0
    for j in prefix:
        worst = 0.0
        for r, i in enumerate(aprefix[j]):
            loads[i] += inst.op_times[j][r][i]
            worst = max(worst, loads[i])
        alpha = max(alpha, worst) + inst.a[j]
        beta = max(beta, alpha) + inst.b[j]
    return loads, alpha, beta


def node_opt(inst, prefix, aprefix, remaining, forbid=None):
    """节点最优补全的目标值（穷举剩余序列 x 剩余分配）；forbid 为被禁用的机器集合。"""
    loads, alpha, beta = node_state(inst, prefix, aprefix)
    m = inst.m
    machines = [i for i in range(m) if not (forbid and i in forbid)]
    best = INF

    def rec(idx, perm, cur, assign):
        nonlocal best
        if idx == len(perm):
            v = M.forward_codification(inst, assign, list(prefix) + list(perm))["obj"]
            if v < best:
                best = v
            return
        j = perm[idx]
        for combo in itertools.product(machines, repeat=inst.q[j]):
            nl = list(cur)
            for r, i in enumerate(combo):
                nl[i] += inst.op_times[j][r][i]
            assign[j] = list(combo)
            rec(idx + 1, perm, nl, assign)

    for perm in itertools.permutations(remaining):
        rec(0, perm, loads, {j: list(aprefix[j]) for j in prefix})
    return best


# ------------------------------------------------------------------ 下界 -----
def rtilde(inst, j, loads):
    """(BB7) 的廉价松弛：max_r min_i (L_i + p_{o_{j,r},i})。"""
    return max(min(loads[i] + inst.op_times[j][r][i] for i in range(inst.m))
               for r in range(inst.q[j]))


def lb_job_weak(inst, j, loads):
    """(BB8) 原口径：R~_j + a_j + b_j。"""
    return rtilde(inst, j, loads) + inst.a[j] + inst.b[j]


def lb_job_strong(inst, j, loads, alpha, beta):
    """(BB8) 强化：计入两台装配机的可用时刻。"""
    rt = rtilde(inst, j, loads)
    return max(max(rt, alpha) + inst.a[j] + inst.b[j],
               max(rt + inst.a[j], beta) + inst.b[j])


def levels(inst, S):
    """按权重降序取前 j 个剩余作业：[(S_j, W_j)]。"""
    order = sorted(S, key=lambda j: -inst.w[j])
    out = []
    for t in range(1, len(order) + 1):
        sub = order[:t]
        out.append((sub, min(inst.w[j] for j in sub)))
    return out


def lb_family(inst, S, loads, alpha, beta, use_prefix):
    """(B1)-(B4) 权重层级下界族。use_prefix=False 为文档 §2.5 的根口径；
    use_prefix=True 为节点级口径（三个槽位都计入 alpha/beta/L）。"""
    m = inst.m
    best = 0.0
    for sub, W in levels(inst, S):
        A = sum(inst.a[j] for j in sub)
        B = sum(inst.b[j] for j in sub)
        bmin = min(inst.b[j] for j in sub)
        m0 = min(inst.a[j] + inst.b[j] for j in sub)
        if use_prefix:
            x1 = max(alpha + A, beta) + bmin
            x2 = beta + B
            term1 = max(max(min(loads[i] + inst.op_times[j][r][i] for i in range(m))
                            for r in range(inst.q[j])) for j in sub)
            base = sum(loads)
        else:
            x1 = A + bmin
            x2 = B
            term1 = max(max(min(inst.op_times[j][r]) for r in range(inst.q[j])) for j in sub)
            base = 0.0
        tot = sum(sum(min(inst.op_times[j][r]) for r in range(inst.q[j])) for j in sub)
        X = max(term1, (base + tot) / m)
        best = max(best, W * max(x1, x2, X + m0))
    for j in S:
        v = (lb_job_strong(inst, j, loads, alpha, beta) if use_prefix
             else lb_job_weak(inst, j, [0.0] * m))
        best = max(best, inst.w[j] * v)
    return best


def lb_bb21_blockterm_doc(inst, S):
    """(BB21) 第二项的文档口径：只对"权重恰为 W_k"的剩余作业取 X 与 m0，不含前缀状态。"""
    best = 0.0
    for wv in sorted(set(inst.w[j] for j in S), reverse=True):
        blk = [j for j in S if inst.w[j] == wv]
        X = max(max(min(inst.op_times[j][r]) for r in range(inst.q[j])) for j in blk)
        tot = sum(sum(min(inst.op_times[j][r]) for r in range(inst.q[j])) for j in blk)
        X = max(X, tot / inst.m)
        m0 = min(inst.a[j] + inst.b[j] for j in blk)
        best = max(best, wv * (X + m0))
    return best


# ------------------------------------------------------------ 判定式剪枝 -----
def edd_tests(inst, S, alpha, beta, Y):
    """节点级 EDD 必要性（A2 侧 / A1 侧）。返回 (A1 通过, A2 通过)。"""
    d = {j: Y / inst.w[j] for j in S}
    cum = 0.0
    ok2 = True
    for j in sorted(S, key=lambda x: d[x]):
        cum += inst.b[j]
        if beta + cum > d[j] + EPS:
            ok2 = False
            break
    d1 = {j: d[j] - inst.b[j] for j in S}
    cum = 0.0
    ok1 = True
    for j in sorted(S, key=lambda x: d1[x]):
        cum += inst.a[j]
        if alpha + cum > d1[j] + EPS:
            ok1 = False
            break
    return ok1, ok2


def p3_test(inst, S, beta, Y):
    d = {j: Y / inst.w[j] for j in S}
    return not (beta + sum(inst.b[j] for j in S) > max(d.values()) + EPS)


def p1_test(inst, S, loads, Y, strong=False, alpha=0.0, beta=0.0):
    for j in S:
        v = (lb_job_strong(inst, j, loads, alpha, beta) if strong
             else lb_job_weak(inst, j, loads))
        if inst.w[j] * v > Y + EPS:
            return True
    return False


# ------------------------------------------------------- 受限搜索（P8/P9）----
def restricted_best(inst, pair_rule="same_weight", pareto=True, tie_break=False):
    n, m = inst.n, inst.m
    best = INF

    def dfs(seq, loads, assign, alpha, beta, base):
        nonlocal best
        if len(seq) == n:
            v = M.forward_codification(inst, assign, list(seq))["obj"]
            if v < best:
                best = v
            return
        prev = seq[-1] if seq else None
        for j in range(n):
            if j in seq:
                continue
            cands = []
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                nl = list(loads)
                for r, i in enumerate(combo):
                    nl[i] += inst.op_times[j][r][i]
                cands.append((combo, nl))
            if pareto:
                keep = []
                for combo, nl in cands:
                    dom = any(c2 != combo
                              and all(nl2[x] <= nl[x] + EPS for x in range(m))
                              and any(nl2[x] < nl[x] - EPS for x in range(m))
                              for c2, nl2 in cands)
                    if not dom:
                        keep.append((combo, nl))
                cands = keep
            if tie_break:
                seen = {}
                keep = []
                for combo, nl in cands:
                    key = tuple(round(v, 9) for v in nl)
                    if key in seen:
                        continue
                    seen[key] = combo
                    keep.append((combo, nl))
                cands = keep
            for combo, nl in cands:
                if pair_rule != "none" and prev is not None:
                    if pair_rule == "all" or inst.w[prev] == inst.w[j]:
                        b_loads, b_alpha, b_beta = base
                        assign[j] = list(combo)
                        ev_ij = T.two_stage_eval([prev, j], [prev, j], assign, inst,
                                                 b_loads, b_alpha, b_beta)
                        ev_ji = T.two_stage_eval([j, prev], [prev, j], assign, inst,
                                                 b_loads, b_alpha, b_beta)
                        if T.dominates(ev_ji, ev_ij):
                            continue
                assign[j] = list(combo)
                worst = max(nl[i] for i in combo)
                nalpha = max(alpha, worst) + inst.a[j]
                nbeta = max(beta, nalpha) + inst.b[j]
                new_base = (loads, alpha, beta) if prev is not None else base
                dfs(seq + [j], nl, assign, nalpha, nbeta, new_base)

    dfs([], [0.0] * m, [None] * n, 0.0, 0.0, ([0.0] * m, 0.0, 0.0))
    return best


# ------------------------------------------------------------------- E1 ------
def d4_pairs(inst, loads):
    """满足 D4 条件的机器对 (i, i')：逐工序 p_{o,i} <= p_{o,i'} 且 L_i <= L_{i'}。"""
    ops = [(j, r) for j in range(inst.n) for r in range(inst.q[j])]
    out = []
    for i in range(inst.m):
        for ip in range(inst.m):
            if i == ip or loads[i] > loads[ip] + EPS:
                continue
            if all(inst.op_times[j][r][i] <= inst.op_times[j][r][ip] for j, r in ops):
                out.append((i, ip))
    return out


def e1_d4(rng):
    # 显式反例：n=1, m=2, q=2, p_{o1}=(1,1), p_{o2}=(1,100), a=b=1, w=1
    inst = M.Instance(n=1, m=2, op_times=[[[1, 1], [1, 100]]],
                      a=[1], b=[1], w=[1], name="d4_counterexample")
    rows = {}
    for combo in itertools.product(range(2), repeat=2):
        asg = [[combo[0], combo[1]]]
        rows[str(combo)] = M.forward_codification(inst, asg, [0])["obj"]
    opt = min(rows.values())
    opt_no_m2 = min(v for k, v in rows.items() if "1" not in k)
    explicit = {"all_obj": rows, "opt": opt, "opt_excluding_M2": opt_no_m2,
                "d4_pairs": d4_pairs(inst, [0.0, 0.0])}
    # 同速机下的显式反例：所有机对都满足 D4 前提（加工时间逐工序相等、负载相等），
    # 但排除其中一台机后最优值变差。
    inst_id = M.Instance(n=1, m=2, op_times=[[[1, 1], [1, 1]]],
                         a=[1], b=[1], w=[1], name="d4_counterexample_identical")
    rows_id = {}
    for combo in itertools.product(range(2), repeat=2):
        asg = [[combo[0], combo[1]]]
        rows_id[str(combo)] = M.forward_codification(inst_id, asg, [0])["obj"]
    opt_id = min(rows_id.values())
    opt_id_no_m2 = min(v for k, v in rows_id.items() if "1" not in k)
    identical_explicit = {"all_obj": rows_id, "opt": opt_id,
                          "opt_excluding_M2": opt_id_no_m2,
                          "d4_pairs": d4_pairs(inst_id, [0.0, 0.0])}
    # 随机搜索更多反例
    cases = 0
    applied = 0
    counter = 0
    examples = []
    for _ in range(60):
        n = rng.choice([2, 3])
        m = rng.choice([2, 3])
        q = rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=9, w_max=9,
                                   op_count="fixed" if q == 1 else "rand",
                                   machine_mode="identical" if rng.random() < 0.5 else "unrelated")
        loads = [0.0] * m
        pairs = d4_pairs(inst, loads)
        cases += 1
        if not pairs:
            continue
        applied += 1
        base_opt = node_opt(inst, [], {}, list(range(n)))
        for (i, ip) in pairs:
            v = node_opt(inst, [], {}, list(range(n)), forbid={ip})
            if v > base_opt + EPS:
                counter += 1
                if len(examples) < 3:
                    examples.append({"n": n, "m": m, "q": q, "dominating": i,
                                     "dominated": ip, "opt": base_opt, "opt_forbid": v})
                break
    return {"explicit": explicit, "identical_explicit": identical_explicit,
            "cases": cases, "d4_applicable": applied,
            "d4_counterexamples": counter, "examples": examples}


# ------------------------------------------------------------------- E2 ------
def e2_d1(rng):
    # (a) 固定释放时刻解释：D1 条件是否蕴含 (BB19)？
    trials = 0
    viol = 0
    example = None
    for _ in range(40000):
        alpha = rng.uniform(0, 20)
        beta = alpha + rng.uniform(0, 20)
        Ru, Rv = sorted([rng.uniform(0, 30), rng.uniform(0, 30)])
        au, av = sorted([rng.uniform(1, 10), rng.uniform(1, 10)])
        bu, bv = sorted([rng.uniform(1, 10), rng.uniform(1, 10)])
        wu = rng.uniform(1, 10)
        wv = rng.uniform(1, wu)
        trials += 1

        def ev(order):
            c1, c2 = alpha, beta
            contrib = []
            for (R, a, b, w) in order:
                c1 = max(c1, R) + a
                c2 = max(c2, c1) + b
                contrib.append(w * c2)
            return c1, c2, max(contrib)

        e_uv = ev([(Ru, au, bu, wu), (Rv, av, bv, wv)])
        e_vu = ev([(Rv, av, bv, wv), (Ru, au, bu, wu)])
        better = (e_vu[0] <= e_uv[0] + EPS and e_vu[1] <= e_uv[1] + EPS
                  and e_vu[2] <= e_uv[2] + EPS
                  and (e_vu[0] < e_uv[0] - EPS or e_vu[1] < e_uv[1] - EPS
                       or e_vu[2] < e_uv[2] - EPS))
        if better:
            viol += 1
            if example is None:
                example = {"alpha": round(alpha, 3), "beta": round(beta, 3),
                           "Ru": round(Ru, 3), "Rv": round(Rv, 3),
                           "au": round(au, 3), "av": round(av, 3),
                           "bu": round(bu, 3), "bv": round(bv, 3),
                           "wu": round(wu, 3), "wv": round(wv, 3),
                           "exit_uv": [round(x, 3) for x in e_uv],
                           "exit_vu": [round(x, 3) for x in e_vu]}
    # (a2) 整数化反例：w_u=w_v=3, R_u=7<R_v=13, a_u=5<a_v=7, b_u=2<b_v=4, (alpha,beta)=(15,19)
    def ev_clean(order):
        c1, c2 = 15.0, 19.0
        contrib = []
        for (R, a, b, w) in order:
            c1 = max(c1, R) + a
            c2 = max(c2, c1) + b
            contrib.append(w * c2)
        return [c1, c2, max(contrib)]
    clean_uv = ev_clean([(7.0, 5.0, 2.0, 3.0), (13.0, 7.0, 4.0, 3.0)])
    clean_vu = ev_clean([(13.0, 7.0, 4.0, 3.0), (7.0, 5.0, 2.0, 3.0)])
    clean = {"exit_uv": clean_uv, "exit_vu": clean_vu,
             "vu_dominates_uv": (clean_vu[0] <= clean_uv[0] + EPS and clean_vu[1] <= clean_uv[1] + EPS
                                 and clean_vu[2] <= clean_uv[2] + EPS
                                 and (clean_vu[0] < clean_uv[0] - EPS or clean_vu[1] < clean_uv[1] - EPS
                                      or clean_vu[2] < clean_uv[2] - EPS))}
    # (b) P2' 耦合：交换相邻作业会改变二者的组件完工 R，次序可能翻转
    flips = 0
    checked = 0
    flip_example = None
    for _ in range(4000):
        m = rng.choice([2, 3])
        q = 1
        inst = M.Instance(
            n=2, m=m,
            op_times=[[[rng.randint(1, 9) for _ in range(m)] for _ in range(q)]
                      for _ in range(2)],
            a=[rng.randint(1, 9) for _ in range(2)],
            b=[rng.randint(1, 9) for _ in range(2)],
            w=[rng.randint(1, 9) for _ in range(2)])
        loads = [0.0] * m
        for cu in itertools.product(range(m), repeat=1):
            for cv in itertools.product(range(m), repeat=1):
                asg = {0: [cu[0]], 1: [cv[0]]}
                f_uv = M.forward_codification(inst, asg, [0, 1])
                f_vu = M.forward_codification(inst, asg, [1, 0])
                checked += 1
                if (f_uv["R"][0] <= f_uv["R"][1] + EPS) and (f_vu["R"][1] < f_vu["R"][0] - EPS):
                    flips += 1
                    if flip_example is None:
                        flip_example = {"op_times": inst.op_times, "assign": asg,
                                        "R_uv": [f_uv["R"][0], f_uv["R"][1]],
                                        "R_vu": [f_vu["R"][0], f_vu["R"][1]]}
    return {"d1_fixed_release_trials": trials, "d1_violations": viol,
            "d1_example": example, "d1_clean_counterexample": clean, "coupling_checked": checked,
            "coupling_R_order_flips": flips, "flip_example": flip_example}


# ------------------------------------------------------------- E3/E4/E5 -----
def e3_e4_e5(rng):
    out = {"cases": 0, "p9_all_loss": 0, "p8_tie_loss": 0,
           "p8_tie_extra_pruned": 0, "p8_candidates": 0, "p8_kept": 0,
           "q1_dominated_pairs": 0, "q1_candidate_pairs": 0}
    for _ in range(40):
        n = rng.choice([3, 4])
        m = rng.choice([2, 3])
        q = rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=rng.choice([6, 10]), w_max=rng.choice([5, 20]),
                                   op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        out["cases"] += 1
        opt = M.brute_force_full(inst)
        if restricted_best(inst, pair_rule="all") > opt + EPS:
            out["p9_all_loss"] += 1
        if restricted_best(inst, pair_rule="same_weight", tie_break=True) > opt + EPS:
            out["p8_tie_loss"] += 1
        # E5：q=1 时候选之间是否出现严格支配
        if all(x == 1 for x in inst.q):
            loads = [0.0] * m
            for j in range(n):
                cands = []
                for i in range(m):
                    nl = list(loads)
                    nl[i] += inst.op_times[j][0][i]
                    cands.append((i, nl))
                for (i1, l1) in cands:
                    for (i2, l2) in cands:
                        if i1 == i2:
                            continue
                        out["q1_candidate_pairs"] += 1
                        if (all(l2[x] <= l1[x] + EPS for x in range(m))
                                and any(l2[x] < l1[x] - EPS for x in range(m))):
                            out["q1_dominated_pairs"] += 1
        # E4：平局代表元带来的额外削减
        for j in range(n):
            loads = [0.0] * m
            cands = []
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                nl = list(loads)
                for r, i in enumerate(combo):
                    nl[i] += inst.op_times[j][r][i]
                cands.append((combo, nl))
            out["p8_candidates"] += len(cands)
            keep = []
            for combo, nl in cands:
                dom = any(c2 != combo
                          and all(nl2[x] <= nl[x] + EPS for x in range(m))
                          and any(nl2[x] < nl[x] - EPS for x in range(m))
                          for c2, nl2 in cands)
                if not dom:
                    keep.append((combo, nl))
            out["p8_kept"] += len(keep)
            seen = set()
            for combo, nl in keep:
                key = tuple(round(v, 9) for v in nl)
                if key in seen:
                    out["p8_tie_extra_pruned"] += 1
                seen.add(key)
    return out


# ------------------------------------------------------------------- E6 ------
def e6_edd(rng):
    out = {"nodes": 0, "feasible_tests": 0, "unsound_prunes": 0,
           "infeasible_tests": 0, "detect_edd_a2": 0, "detect_edd_a1": 0,
           "detect_edd_any": 0, "detect_p3": 0, "detect_p1": 0,
           "detect_p1_strong": 0, "detect_p2_root": 0, "detect_p2_node": 0}
    for _ in range(30):
        n, m, q = 4, 2, rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=rng.choice([6, 10]), w_max=rng.choice([5, 20]),
                                   op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        k = rng.randrange(0, 3)
        prefix = rng.sample(range(n), k)
        remaining = [j for j in range(n) if j not in prefix]
        if not remaining:
            continue
        aprefix = {j: [rng.randrange(m) for _ in range(inst.q[j])] for j in prefix}
        loads, alpha, beta = node_state(inst, prefix, aprefix)
        opt = node_opt(inst, prefix, aprefix, remaining)
        if opt <= 0 or opt == INF:
            continue
        out["nodes"] += 1
        for f in (0.55, 0.7, 0.85, 0.95, 1.0, 1.1):
            Y = opt * f
            feasible = opt <= Y + EPS
            ok1, ok2 = edd_tests(inst, remaining, alpha, beta, Y)
            if feasible:
                out["feasible_tests"] += 1
                if not (ok1 and ok2):
                    out["unsound_prunes"] += 1
                continue
            out["infeasible_tests"] += 1
            if not ok2:
                out["detect_edd_a2"] += 1
            if not ok1:
                out["detect_edd_a1"] += 1
            if not (ok1 and ok2):
                out["detect_edd_any"] += 1
            if not p3_test(inst, remaining, beta, Y):
                out["detect_p3"] += 1
            if p1_test(inst, remaining, loads, Y):
                out["detect_p1"] += 1
            if p1_test(inst, remaining, loads, Y, strong=True, alpha=alpha, beta=beta):
                out["detect_p1_strong"] += 1
            if lb_family(inst, remaining, loads, alpha, beta, use_prefix=False) > Y + EPS:
                out["detect_p2_root"] += 1
            if lb_family(inst, remaining, loads, alpha, beta, use_prefix=True) > Y + EPS:
                out["detect_p2_node"] += 1
    return out


# ------------------------------------------------------------------- E7 ------
def e7_bounds(rng):
    out = {"nodes": 0, "viol_weak": 0, "viol_strong": 0, "viol_family_root": 0,
           "viol_family_node": 0, "viol_bb21_doc": 0, "viol_bb21_strong": 0,
           "gain_job_pct": [], "gain_family_pct": [], "gain_bb21_pct": []}
    for _ in range(40):
        n, m, q = 4, 2, rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=rng.choice([6, 10]), w_max=rng.choice([5, 20]),
                                   op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        k = rng.randrange(0, 3)
        prefix = rng.sample(range(n), k)
        remaining = [j for j in range(n) if j not in prefix]
        if not remaining:
            continue
        aprefix = {j: [rng.randrange(m) for _ in range(inst.q[j])] for j in prefix}
        loads, alpha, beta = node_state(inst, prefix, aprefix)
        opt = node_opt(inst, prefix, aprefix, remaining)
        if opt <= 0 or opt == INF:
            continue
        out["nodes"] += 1
        weak = max(inst.w[j] * lb_job_weak(inst, j, loads) for j in remaining)
        strong = max(inst.w[j] * lb_job_strong(inst, j, loads, alpha, beta) for j in remaining)
        fam_root = lb_family(inst, remaining, loads, alpha, beta, use_prefix=False)
        fam_node = lb_family(inst, remaining, loads, alpha, beta, use_prefix=True)
        bb21_doc = max(weak, lb_bb21_blockterm_doc(inst, remaining))
        bb21_strong = max(strong, fam_node)
        for key, val in (("viol_weak", weak), ("viol_strong", strong),
                         ("viol_family_root", fam_root), ("viol_family_node", fam_node),
                         ("viol_bb21_doc", bb21_doc), ("viol_bb21_strong", bb21_strong)):
            if val > opt + EPS:
                out[key] += 1
        out["gain_job_pct"].append(round((strong - weak) / max(weak, EPS) * 100, 2))
        out["gain_family_pct"].append(round((fam_node - fam_root) / max(fam_root, EPS) * 100, 2))
        out["gain_bb21_pct"].append(round((bb21_strong - bb21_doc) / max(bb21_doc, EPS) * 100, 2))
    for key in ("gain_job_pct", "gain_family_pct", "gain_bb21_pct"):
        vals = out[key]
        out[key] = {"avg": round(sum(vals) / len(vals), 2) if vals else 0,
                    "max": max(vals) if vals else 0}
    return out


# ------------------------------------------------------------------- E8 ------
def e8_block(rng):
    """E8a：固定 sigma 时，同 (gamma_k, tau_k) 的块内排列是否给出完全相同的节点状态（= P10 被 P6 包含）。
    E8b：若不固定 sigma，同 (gamma_k, tau_k) 是否仍等价（= 引理 B3 缺少假设时的反例）。"""
    out = {"groups_checked": 0, "state_mismatch": 0, "collapsed_permutations": 0,
           "b3_no_sigma_counterexamples": 0, "b3_trials": 0, "example": None}
    for _ in range(25):
        n, m = 4, 2
        inst = M.generate_instance(n=n, m=m, n_ops=1, seed=rng.randrange(10 ** 6),
                                   p_max=rng.choice([6, 10]), w_max=2,
                                   op_count="fixed", machine_mode="identical")
        w = [inst.w[j] for j in range(n)]
        blocks = {}
        for j in range(n):
            blocks.setdefault(w[j], []).append(j)
        blk = None
        for wv, js in blocks.items():
            if len(js) >= 2:
                blk = js[:2]
                break
        if blk is None:
            continue
        others = [j for j in range(n) if j not in blk]
        # E8a：按 (sigma, gamma, tau) 分组，检查组内节点状态是否唯一
        groups = {}
        for asg in itertools.product(range(m), repeat=n):
            amap = {j: [asg[j]] for j in range(n)}
            for perm in itertools.permutations(blk):
                seq = [others[0]] + list(perm) + others[1:]
                fd = M.forward_codification(inst, amap, seq)
                tail = perm[-1]
                loads = [0.0] * m
                alpha = beta = 0.0
                for j in seq[:3]:
                    worst = 0.0
                    for r, i in enumerate(amap[j]):
                        loads[i] += inst.op_times[j][r][i]
                        worst = max(worst, loads[i])
                    alpha = max(alpha, worst) + inst.a[j]
                    beta = max(beta, alpha) + inst.b[j]
                key = (asg, round(fd["C1"][tail], 9), round(fd["C"][tail], 9))
                state = (tuple(round(x, 9) for x in loads), round(alpha, 9), round(beta, 9))
                groups.setdefault(key, []).append(state)
        for key, states in groups.items():
            out["groups_checked"] += 1
            if len(set(states)) > 1:
                out["state_mismatch"] += 1
            out["collapsed_permutations"] += len(states) - 1
        # E8b：不固定 sigma 时同 (gamma, tau) 的目标值是否一致
        g2 = {}
        for asg in itertools.product(range(m), repeat=n):
            amap = {j: [asg[j]] for j in range(n)}
            for perm in itertools.permutations(blk):
                seq = [others[0]] + list(perm) + others[1:]
                fd = M.forward_codification(inst, amap, seq)
                tail = perm[-1]
                key = (round(fd["C1"][tail], 9), round(fd["C"][tail], 9))
                g2.setdefault(key, set()).add(round(fd["obj"], 9))
        for key, objs in g2.items():
            out["b3_trials"] += 1
            if len(objs) > 1:
                out["b3_no_sigma_counterexamples"] += 1
                if out["example"] is None:
                    out["example"] = {"gamma_tau": key, "objs": sorted(objs)}
    return out


# ------------------------------------------------------------------ E10 ------
def e10_rates(rng):
    """P8 候选保留率（按作业工序数分组）与 P9 相邻对剪枝率（同一前缀状态下的两步延伸）。"""
    out = {"cases": 0,
           "p8_q1": {"cands": 0, "kept": 0, "kept_tie": 0},
           "p8_q2plus": {"cands": 0, "kept": 0, "kept_tie": 0},
           "pairs_total": 0, "pairs_pruned": 0, "pair_rate_max": 0.0}
    for _ in range(40):
        n = rng.choice([3, 4])
        m = rng.choice([2, 3])
        q = rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=rng.choice([6, 10]), w_max=rng.choice([5, 20]),
                                   op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        out["cases"] += 1
        loads0 = [0.0] * m
        for j in range(n):
            cands = []
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                nl = list(loads0)
                for r, i in enumerate(combo):
                    nl[i] += inst.op_times[j][r][i]
                cands.append((combo, nl))
            keep = []
            for combo, nl in cands:
                dom = any(c2 != combo
                          and all(nl2[x] <= nl[x] + EPS for x in range(m))
                          and any(nl2[x] < nl[x] - EPS for x in range(m))
                          for c2, nl2 in cands)
                if not dom:
                    keep.append((combo, nl))
            seen = set()
            kept_tie = 0
            for combo, nl in keep:
                key = tuple(round(v, 9) for v in nl)
                if key not in seen:
                    seen.add(key)
                    kept_tie += 1
            bucket = out["p8_q1"] if inst.q[j] == 1 else out["p8_q2plus"]
            bucket["cands"] += len(cands)
            bucket["kept"] += len(keep)
            bucket["kept_tie"] += kept_tie
        k = rng.randrange(0, max(1, n - 1))
        prefix = rng.sample(range(n), k)
        remaining = [j for j in range(n) if j not in prefix]
        if len(remaining) >= 2:
            aprefix = {j: [rng.randrange(m) for _ in range(inst.q[j])] for j in prefix}
            loads, alpha, beta = node_state(inst, prefix, aprefix)
            amap = dict(aprefix)
            for j in remaining:
                amap[j] = [rng.randrange(m) for _ in range(inst.q[j])]
            pruned = 0
            total = 0
            for u, v in itertools.permutations(remaining, 2):
                total += 1
                ev_uv = T.two_stage_eval([u, v], [u, v], amap, inst, loads, alpha, beta)
                ev_vu = T.two_stage_eval([v, u], [u, v], amap, inst, loads, alpha, beta)
                if T.dominates(ev_vu, ev_uv) or T.dominates(ev_uv, ev_vu):
                    pruned += 1
            out["pairs_total"] += total
            out["pairs_pruned"] += pruned
            if total:
                out["pair_rate_max"] = max(out["pair_rate_max"], pruned / total)
    for key in ("p8_q1", "p8_q2plus"):
        b = out[key]
        b["retention_pct"] = round(b["kept"] / max(b["cands"], 1) * 100, 2)
        b["retention_tie_pct"] = round(b["kept_tie"] / max(b["cands"], 1) * 100, 2)
    out["pair_rate_pct"] = round(out["pairs_pruned"] / max(out["pairs_total"], 1) * 100, 2)
    out["pair_rate_max_pct"] = round(out["pair_rate_max"] * 100, 2)
    return out

# ------------------------------------------------------------------- E9 ------
def e9_symmetry(rng):
    out = {"identical_pairs_checked": 0, "identical_automorphic_pairs": 0,
           "unrelated_pairs_checked": 0, "unrelated_automorphic_pairs": 0,
           "identical_cases": 0, "identical_relabel_violations": 0}
    for _ in range(20):
        n, m, q = rng.choice([3, 4]), rng.choice([2, 3]), rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=10, w_max=10,
                                   op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        ops = [(j, r) for j in range(n) for r in range(inst.q[j])]
        for i in range(m):
            for ip in range(i + 1, m):
                out["identical_pairs_checked"] += 1
                if all(inst.op_times[j][r][i] == inst.op_times[j][r][ip] for j, r in ops):
                    out["identical_automorphic_pairs"] += 1
    for _ in range(20):
        n, m, q = rng.choice([3, 4]), rng.choice([2, 3]), rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10 ** 6),
                                   p_max=10, w_max=10,
                                   op_count="fixed" if q == 1 else "rand", machine_mode="unrelated")
        ops = [(j, r) for j in range(n) for r in range(inst.q[j])]
        for i in range(m):
            for ip in range(i + 1, m):
                out["unrelated_pairs_checked"] += 1
                if all(inst.op_times[j][r][i] == inst.op_times[j][r][ip] for j, r in ops):
                    out["unrelated_automorphic_pairs"] += 1
    for _ in range(10):
        n, m, q = 3, 3, 1
        base = [[rng.randint(1, 9) for _ in range(q)] for _ in range(n)]
        inst = M.Instance(n=n, m=m,
                          op_times=[[[base[j][r] for _ in range(m)] for r in range(q)]
                                    for j in range(n)],
                          a=[rng.randint(1, 9) for _ in range(n)],
                          b=[rng.randint(1, 9) for _ in range(n)],
                          w=[rng.randint(1, 9) for _ in range(n)])
        out["identical_cases"] += 1
        for seq in itertools.permutations(range(n)):
            for asg in itertools.product(range(m), repeat=n):
                amap = {j: [asg[j]] for j in range(n)}
                v0 = M.forward_codification(inst, amap, list(seq))["obj"]
                for perm in itertools.permutations(range(m)):
                    amap2 = {j: [perm[amap[j][0]]] for j in range(n)}
                    v1 = M.forward_codification(inst, amap2, list(seq))["obj"]
                    if abs(v0 - v1) > EPS:
                        out["identical_relabel_violations"] += 1
    return out


def main():
    rng = random.Random(20261213)
    res = {
        "E1_D4": e1_d4(rng),
        "E2_D1": e2_d1(rng),
        "E3_E4_E5": e3_e4_e5(rng),
        "E6_EDD": e6_edd(rng),
        "E7_bounds": e7_bounds(rng),
        "E8_block": e8_block(rng),
        "E10_rates": e10_rates(rng),
        "E9_symmetry": e9_symmetry(rng),
    }
    # 声称成立的性质（必须全部成立）
    claims_true = {
        "P9 去掉同权限制仍不丢最优": res["E3_E4_E5"]["p9_all_loss"] == 0,
        "P8 平局代表元仍不丢最优": res["E3_E4_E5"]["p8_tie_loss"] == 0,
        "q=1 时 P8 无任何支配对": res["E3_E4_E5"]["q1_dominated_pairs"] == 0,
        "节点级 EDD 从不剪可行节点": res["E6_EDD"]["unsound_prunes"] == 0,
        "六个下界变体全部合法": all(res["E7_bounds"][k] == 0 for k in
                                 ("viol_weak", "viol_strong", "viol_family_root",
                                  "viol_family_node", "viol_bb21_doc", "viol_bb21_strong")),
        "P10 的出口状态被 P6 状态键完全识别": res["E8_block"]["state_mismatch"] == 0,
        "同速机下目标对机器重标号不变": res["E9_symmetry"]["identical_relabel_violations"] == 0,
        "同速机下每一对机器自同构（P7 恒可用）":
            res["E9_symmetry"]["identical_pairs_checked"] > 0
            and res["E9_symmetry"]["identical_automorphic_pairs"] == res["E9_symmetry"]["identical_pairs_checked"],
    }
    # 声称为假的性质（必须确实找到反例，否则该否定结论无证据）
    claims_false = {
        "D4 存在反例": res["E1_D4"]["d4_counterexamples"] > 0
        and res["E1_D4"]["explicit"]["opt_excluding_M2"] > res["E1_D4"]["explicit"]["opt"] + EPS,
        "D1 在固定释放时刻下存在反例": res["E2_D1"]["d1_violations"] > 0
        and res["E2_D1"]["d1_clean_counterexample"]["vu_dominates_uv"],
        "P2' 下交换会翻转 R 的次序": res["E2_D1"]["coupling_R_order_flips"] > 0,
        "B3 缺少固定 sigma 假设时存在反例": res["E8_block"]["b3_no_sigma_counterexamples"] > 0,
        "无关机实例上 P7 几乎不适用（自同构机对占比 <= 5%）":
            res["E9_symmetry"]["unrelated_pairs_checked"] > 0
            and res["E9_symmetry"]["unrelated_automorphic_pairs"]
            <= 0.05 * res["E9_symmetry"]["unrelated_pairs_checked"],
        "同速机下 D4 的前提对任意机对成立但结论为假": res["E1_D4"]["identical_explicit"]["opt_excluding_M2"] > res["E1_D4"]["identical_explicit"]["opt"] + EPS,
    }
    res["_claims_true"] = claims_true
    res["_claims_false"] = claims_false
    bad = (not all(claims_true.values())) or (not all(claims_false.values()))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
