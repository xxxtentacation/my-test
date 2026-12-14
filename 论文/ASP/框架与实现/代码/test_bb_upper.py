# -*- coding: utf-8 -*-
"""上界剪枝相关定理的验证（修订版）：
  U1  块尾归约：max_j w_j C_j = max_k W_k C_{块尾}          （0 失败）
  U2  节点乐观值 L(node) ≤ 该节点所有补全的最小目标值        （0 失败）→ 可用 incumbent 上界剪枝
  U3a 负面结果：Pareto 分配的贪心补全**不是**目标局部最优（可被单点重分配改进）
  U3b 正面结果：按目标值直接评估的局部搜索终止后，确为邻域局部最优（可作上界证书）
用法：python test_bb_upper.py
"""
from __future__ import annotations
import itertools, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import milp_rm_f2_wcmax as M
import test_bb_lemmas as T
INF = float("inf")


def blocks_of(seq, w):
    out = []; cur = []; curw = None
    for k, j in enumerate(seq):
        if curw is not None and w[j] != curw:
            out.append((curw, cur)); cur = []
        curw = w[j]; cur.append(k)
    if cur:
        out.append((curw, cur))
    return out


def obj_of(inst, seq, assign):
    return M.forward_codification(inst, assign, list(seq))["obj"]


def check_U1(inst, trials=150):
    n, m = inst.n, inst.m
    for _ in range(trials):
        seq = random.sample(range(n), n)
        flat = [random.randrange(m) for _ in range(sum(inst.q))]
        amap = {}; idx = 0
        for j in range(n):
            amap[j] = list(flat[idx:idx+inst.q[j]]); idx += inst.q[j]
        fd = M.forward_codification(inst, amap, list(seq))
        direct = max(inst.w[j] * fd["C"][j] for j in range(n))
        via = max(inst.w[seq[b[-1]]] * fd["C"][seq[b[-1]]] for _, b in blocks_of(seq, inst.w))
        if abs(direct - via) > 1e-9:
            return False, (seq, direct, via)
    return True, None


def node_lb(inst, prefix, aprefix, remaining):
    n, m = inst.n, inst.m
    loads = [0.0]*m; alpha = beta = 0.0
    for j in prefix:
        worst = 0.0
        for r, i in enumerate(aprefix[j]):
            loads[i] += inst.op_times[j][r][i]; worst = max(worst, loads[i])
        c1 = max(alpha, worst) + inst.a[j]; c2 = max(beta, c1) + inst.b[j]; alpha, beta = c1, c2
    S = list(remaining)
    per_job = 0.0
    for j in S:
        rlb = max(min(loads[i] + inst.op_times[j][r][i] for i in range(m)) for r in range(inst.q[j]))
        per_job = max(per_job, inst.w[j] * (rlb + inst.a[j] + inst.b[j]))
    per_block = 0.0
    for wv in sorted(set(inst.w[j] for j in S), reverse=True):
        blk = [j for j in S if inst.w[j] == wv]
        X = max(max(min(inst.op_times[j][r]) for r in range(inst.q[j])) for j in blk)
        per_block = max(per_block, wv * (X + min(inst.a[j] + inst.b[j] for j in blk)))
    return max(per_job, per_block)


def best_completion(inst, prefix, aprefix, remaining):
    n, m = inst.n, inst.m
    loads = [0.0]*m; alpha = beta = 0.0
    amap = {j: list(v) for j, v in aprefix.items()}
    for j in prefix:
        worst = 0.0
        for r, i in enumerate(amap[j]):
            loads[i] += inst.op_times[j][r][i]; worst = max(worst, loads[i])
        c1 = max(alpha, worst) + inst.a[j]; c2 = max(beta, c1) + inst.b[j]; alpha, beta = c1, c2
    best = INF
    for perm in itertools.permutations(list(remaining)):
        def rec(idx, cur_loads, cur_assign):
            nonlocal best
            if idx == len(perm):
                v = obj_of(inst, list(prefix) + list(perm), cur_assign)
                if v < best: best = v
                return
            j = perm[idx]
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                nl = list(cur_loads)
                for r, i in enumerate(combo):
                    nl[i] += inst.op_times[j][r][i]
                cur_assign[j] = list(combo)
                rec(idx + 1, nl, cur_assign)
        rec(0, loads, {j: list(amap[j]) for j in prefix})
    return best


def check_U2(inst, trials=10):
    n, m = inst.n, inst.m
    for _ in range(trials):
        k = random.randrange(0, max(1, n - 1))
        prefix = random.sample(range(n), k)
        remaining = [j for j in range(n) if j not in prefix]
        if not remaining: continue
        amap = {j: [random.randrange(m) for _ in range(inst.q[j])] for j in range(n)}
        lb = node_lb(inst, prefix, amap, remaining)
        best = best_completion(inst, prefix, amap, remaining)
        if lb > best + 1e-9:
            return False, (prefix, lb, best)
    return True, None


def greedy_completion(inst, prefix, aprefix, remaining):
    n, m = inst.n, inst.m
    seq = list(prefix); amap = {j: list(v) for j, v in aprefix.items()}
    loads = [0.0]*m; alpha = beta = 0.0
    for j in seq:
        worst = 0.0
        for r, i in enumerate(amap[j]):
            loads[i] += inst.op_times[j][r][i]; worst = max(worst, loads[i])
        c1 = max(alpha, worst) + inst.a[j]; c2 = max(beta, c1) + inst.b[j]; alpha, beta = c1, c2
    for j in sorted(remaining, key=lambda x: (-inst.w[x], inst.a[x] + inst.b[x])):
        cands = []
        for combo in itertools.product(range(m), repeat=inst.q[j]):
            nl = list(loads)
            for r, i in enumerate(combo):
                nl[i] += inst.op_times[j][r][i]
            cands.append((combo, nl))
        keep = []
        for combo, nl in cands:
            dom = False
            for c2_, nl2_ in cands:
                if c2_ == combo: continue
                if all(nl2_[x] <= nl[x] for x in range(m)) and any(nl2_[x] < nl[x] for x in range(m)):
                    dom = True; break
            if not dom: keep.append((combo, nl))
        chosen = keep[0]
        for combo, nl in keep:
            if seq and inst.w[seq[-1]] == inst.w[j]:
                prev = seq[-1]; amap[j] = list(combo)
                ev_ij = T.two_stage_eval([prev, j], [prev, j], amap, inst, loads, alpha, beta)
                ev_ji = T.two_stage_eval([j, prev], [prev, j], amap, inst, loads, alpha, beta)
                if T.dominates(ev_ji, ev_ij): continue
            chosen = (combo, nl); break
        combo, nl = chosen
        amap[j] = list(combo)
        worst = max(nl[i] for i in combo)
        c1 = max(alpha, worst) + inst.a[j]; c2 = max(beta, c1) + inst.b[j]; alpha, beta = c1, c2
        loads = nl; seq.append(j)
    return seq, amap


def local_search(inst, seq, amap):
    """按目标值直接评估的邻域搜索：单点重分配 + 同块相邻交换。"""
    n, m = inst.n, inst.m
    seq = list(seq); amap = {j: list(v) for j, v in amap.items()}
    cur = obj_of(inst, seq, amap)
    improved = True
    while improved:
        improved = False
        for j in range(n):
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                if list(combo) == amap[j]: continue
                a2 = {x: list(v) for x, v in amap.items()}; a2[j] = list(combo)
                v = obj_of(inst, seq, a2)
                if v < cur - 1e-9:
                    amap, cur, improved = a2, v, True
                    break
            if improved: break
        if improved: continue
        for pos in range(len(seq) - 1):
            if inst.w[seq[pos]] != inst.w[seq[pos + 1]]: continue
            s2 = list(seq); s2[pos], s2[pos + 1] = s2[pos + 1], s2[pos]
            v = obj_of(inst, s2, amap)
            if v < cur - 1e-9:
                seq, cur, improved = s2, v, True
                break
    return seq, amap, cur


def check_U3(inst, trials=12):
    """U3a：Pareto 贪心补全常可被改进（负面结果）；U3b：局部搜索后确为局部最优。"""
    n, m = inst.n, inst.m
    greedy_improvable = 0; cert_fail = 0; gap = []
    for _ in range(trials):
        k = random.randrange(0, max(1, n - 1))
        prefix = random.sample(range(n), k)
        remaining = [j for j in range(n) if j not in prefix]
        if not remaining: continue
        amap = {j: [random.randrange(m) for _ in range(inst.q[j])] for j in range(n)}
        seq, amap = greedy_completion(inst, prefix, amap, remaining)
        base = obj_of(inst, seq, amap)
        s2, a2, v2 = local_search(inst, seq, amap)
        if v2 < base - 1e-9:
            greedy_improvable += 1
            gap.append(round((base - v2) / max(base, 1e-9) * 100, 2))
        # 证书校验：局部最优解无改进邻居
        for j in range(n):
            for combo in itertools.product(range(m), repeat=inst.q[j]):
                if list(combo) == a2[j]: continue
                a3 = {x: list(vv) for x, vv in a2.items()}; a3[j] = list(combo)
                if obj_of(inst, s2, a3) < v2 - 1e-9:
                    cert_fail += 1
        for pos in range(len(s2) - 1):
            if inst.w[s2[pos]] != inst.w[s2[pos + 1]]: continue
            s3 = list(s2); s3[pos], s3[pos + 1] = s3[pos + 1], s3[pos]
            if obj_of(inst, s3, a2) < v2 - 1e-9:
                cert_fail += 1
    return greedy_improvable, cert_fail, gap


def main():
    random.seed(20261220)   # 全局随机源也固定，保证验证可复现
    rng = random.Random(20261220)
    stats = {"cases": 0, "U1_fail": 0, "U2_fail": 0, "U3_cert_fail": 0,
             "local_vs_global_cases": 0, "local_worse_than_global": 0}
    gaps_local = []
    g_impr = 0; gaps = []
    for t in range(25):
        n = rng.choice([4, 5]); m = rng.choice([2, 3]); q = rng.choice([1, 2])
        inst = M.generate_instance(n=n, m=m, n_ops=q, seed=rng.randrange(10**6),
                                  p_max=rng.choice([6, 10, 20]), w_max=rng.choice([5, 20, 50]),
                                  op_count="fixed" if q == 1 else "rand", machine_mode="identical")
        stats["cases"] += 1
        ok1, _ = check_U1(inst)
        if not ok1: stats["U1_fail"] += 1
        ok2, _ = check_U2(inst, trials=8)
        if not ok2: stats["U2_fail"] += 1
        gi, cf, gp = check_U3(inst, trials=8)
        # 局部最优 vs 该节点的枚举最优
        k = rng.randrange(0, max(1, inst.n - 1))
        prefix = rng.sample(range(inst.n), k)
        remaining = [j for j in range(inst.n) if j not in prefix]
        if remaining:
            amap0 = {j: [rng.randrange(inst.m) for _ in range(inst.q[j])] for j in range(inst.n)}
            sq, ap_ = greedy_completion(inst, prefix, amap0, remaining)
            sq2, ap2, v2 = local_search(inst, sq, ap_)
            vg = best_completion(inst, prefix, amap0, remaining)
            if vg > 1e-9:
                gaps_local.append(round((v2 - vg) / vg * 100, 2))
                stats["local_vs_global_cases"] += 1
                if v2 > vg + 1e-9:
                    stats["local_worse_than_global"] += 1
        g_impr += gi; stats["U3_cert_fail"] += cf; gaps += gp
    stats["U3_greedy_improvable"] = g_impr
    stats["U3_avg_local_gain_pct"] = round(sum(gaps)/len(gaps), 2) if gaps else 0
    stats["local_opt_vs_global_avg_pct"] = round(sum(gaps_local)/len(gaps_local), 2) if gaps_local else 0
    stats["local_opt_vs_global_max_pct"] = max(gaps_local) if gaps_local else 0
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0 if (stats["U1_fail"] == 0 and stats["U2_fail"] == 0 and stats["U3_cert_fail"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())