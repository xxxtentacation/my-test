# -*- coding: utf-8 -*-
"""
多工序 MILP 模型的回归校验（Rm → F2 | prmu | C^w_max）
====================================================

校验项
  T1  前向编码 vs 模块内穷举       —— 两个独立实现必须给出同一最优值
  T2  MILP vs 完全穷举             —— 工序→机分配 × 装配序列 全枚举
  T3  MILP vs 固定分配后穷举       —— 固定工序→机分配，只穷举装配序列
  T4  big-M 形式 vs indicator 形式  —— 两种 (7)(8) 写法必须同解
  T5  置换 vs 非置换                —— 非置换是置换的放松，目标值必须 <= 置换
  T6  下界有效性                    —— 所有 LB 必须 <= MILP 最优值
  T7  模型规模                      —— 报告三种 (7)(8) 写法的变量/约束数对比

用法：python test_milp_multiop.py
"""
from __future__ import annotations

import itertools
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import milp_rm_f2_wcmax as M  # noqa: E402


def brute_force_fast(inst: M.Instance) -> float:
    """独立实现的完全穷举（与模块内 brute_force_full 语义一致、速度更快）。"""
    n, m = inst.n, inst.m
    q = inst.q
    op_id, _ = M._op_index(inst)
    flat_ops = [(j, r) for j in range(n) for r in range(q[j])]
    N = len(flat_ops)
    assign = [0] * N
    best = math.inf
    a, b, w, times = inst.a, inst.b, inst.w, inst.op_times

    def eval_seq(seq):
        load = [0] * m
        a1 = 0.0
        a2 = 0.0
        obj = 0.0
        for j in seq:
            rmax = 0
            for r in range(q[j]):
                i = assign[op_id[j][r]]
                load[i] += times[j][r][i]
                if load[i] > rmax:
                    rmax = load[i]
            a1 = (rmax if rmax > a1 else a1) + a[j]
            a2 = (a1 if a1 > a2 else a2) + b[j]
            v = w[j] * a2
            if v > obj:
                obj = v
        return obj

    def rec(idx):
        nonlocal best
        if idx == N:
            for seq in itertools.permutations(range(n)):
                v = eval_seq(seq)
                if v < best:
                    best = v
            return
        j, r = flat_ops[idx]
        for i in range(m):
            assign[idx] = i
            rec(idx + 1)

    rec(0)
    return best


def _mk(n, m, q, seed, op_count="fixed", p_max=12, w_max=20):
    return M.generate_instance(n, m, p_max, w_max, seed=seed,
                               weight_mode="levels", weight_levels=[1, 5, 20],
                               n_ops=q, op_count=op_count)


GRID = [
    (3, 2, 1),
    (3, 2, 2),
    (4, 2, 1),
    (4, 2, 2),
    (4, 2, 3),
    (4, 3, 2),
    (5, 2, 1),
    (5, 2, 2),
]


def t1_bf_crosscheck(trials=4):
    print("=== T1 前向编码 vs 模块内穷举（两个独立实现交叉） ===")
    bad = 0
    for t in range(trials):
        inst = _mk(4, 2, 2, seed=7000 + t)
        v1 = brute_force_fast(inst)
        v2 = M.brute_force_full(inst)
        ok = M._close(v1, v2)
        bad += 0 if ok else 1
        print(f"  n=4 m=2 q={inst.q}: fast={v1:.0f} module={v2:.0f} 一致={ok}")
    print(f"  小结：不一致 {bad} 个\n")
    return bad


def t2_milp_vs_full(trials=2):
    print("=== T2 MILP vs 完全穷举（分配 × 序列） ===")
    bad = 0
    total = 0
    for (n, m, q) in GRID:
        for op_count in ("fixed", "rand"):
            for t in range(trials):
                inst = _mk(n, m, q, seed=3000 + 17 * t + n * 7 + m,
                           op_count=op_count)
                res = M.solve_milp(inst, time_limit=60, warm_start=False, ub_cut=False)
                bf = brute_force_fast(inst)
                ok = res["obj"] is not None and M._close(res["obj"], bf)
                total += 1
                if not ok:
                    bad += 1
                    print(f"  [不一致] n={n} m={m} q={inst.q} {op_count}: "
                          f"MILP={res['obj']} 穷举={bf}")
                else:
                    print(f"  [一致] n={n} m={m} q={inst.q} {op_count} 目标={bf:.0f}")
    print(f"  小结：{total} 个实例，不一致 {bad} 个\n")
    return bad


def t3_fixed_assignment(trials=3):
    print("=== T3 MILP(fix_ops) vs 固定分配后穷举序列 ===")
    bad = 0
    total = 0
    for (n, m, q) in GRID:
        for t in range(trials):
            inst = _mk(n, m, q, seed=8000 + 31 * t + n * 5 + m)
            rng = random.Random(t * 977 + n)
            assign = [[rng.randrange(m) for _ in range(inst.q[j])] for j in range(n)]
            res = M.solve_milp(inst, time_limit=60, warm_start=False, ub_cut=False,
                             fix_ops=assign)
            bf = M.brute_force_fixed_ops(inst, assign)
            ok = res["obj"] is not None and M._close(res["obj"], bf)
            total += 1
            if not ok:
                bad += 1
                print(f"  [不一致] n={n} m={m} q={inst.q}: MILP={res['obj']} 穷举={bf}")
            else:
                print(f"  [一致] n={n} m={m} q={inst.q} 目标={bf:.0f}")
    print(f"  小结：{total} 个实例，不一致 {bad} 个\n")
    return bad


def t4_join_forms(trials=3):
    print("=== T4 (7)(8) 三种写法：agg / perop / ind 必须同解 ===")
    bad = 0
    for t in range(trials):
        inst = _mk(5, 3, 2, seed=11000 + t, op_count="rand")
        vals = {}
        for f in ("agg", "perop", "ind"):
            r = M.solve_milp(inst, time_limit=60, formulation=f, ub_cut=False)
            vals[f] = r["obj"]
        ok = (all(v is not None for v in vals.values())
              and M._close(vals["agg"], vals["perop"])
              and M._close(vals["agg"], vals["ind"]))
        bad += 0 if ok else 1
        print(f"  n=5 m=3 q={inst.q}: agg={vals['agg']} perop={vals['perop']} "
              f"ind={vals['ind']} 一致={ok}")
    print(f"  小结：不一致 {bad} 个\n")
    return bad


def t5_perm_vs_nonperm(trials=4):
    print("=== T5 置换 vs 非置换（非置换为放松，目标必须 <=） ===")
    bad = 0
    for t in range(trials):
        inst = _mk(5, 2, 2, seed=12000 + t, op_count="rand")
        rp = M.solve_milp(inst, time_limit=60)
        rn = M.solve_milp(inst, time_limit=60, nonpermutation=True)
        ok = (rn["obj"] is not None and rp["obj"] is not None
              and rn["obj"] <= rp["obj"] + 1e-6)
        bad += 0 if ok else 1
        print(f"  n=5 m=2 q={inst.q}: 置换={rp['obj']} 非置换={rn['obj']} "
              f"方向正确={ok}")
    print(f"  小结：方向错误 {bad} 个\n")
    return bad


def t6_lower_bounds(trials=5):
    print("=== T6 下界有效性（LB <= 最优值） ===")
    bad = 0
    for t in range(trials):
        inst = _mk(6, 3, 2, seed=13000 + t, op_count="rand")
        lb = M.lower_bound(inst)
        res = M.solve_milp(inst, time_limit=60, ub_cut=False)
        for k, v in lb.items():
            if v > res["obj"] + 1e-6:
                bad += 1
                print(f"  [越界] {k}={v} > opt={res['obj']}")
        print(f"  n=6 m=3 q={inst.q}: LB={lb['LB']:.0f} opt={res['obj']:.0f}")
    print(f"  小结：越界 {bad} 次\n")
    return bad


def t7_model_size():
    print("=== T7 模型规模（agg / perop / ind 三种写法的变量与约束数） ===")
    print(f"  {'n':>3} {'m':>2} {'q':>2} | {'agg 变量':>8} {'agg 约束':>8} | "
          f"{'perop 变量':>10} {'perop 约束':>10} | {'ind 约束':>9}")
    for (n, m, q) in [(8, 2, 1), (10, 2, 1), (12, 2, 1), (12, 2, 2), (12, 3, 2),
                      (16, 2, 2), (16, 3, 2), (20, 2, 2), (20, 3, 2)]:
        inst = _mk(n, m, q, seed=1)
        row = f"  {n:3d} {m:2d} {q:2d} |"
        for f in ("agg", "perop", "ind"):
            try:
                model, _ = M._build_permutation_model(inst, time_limit=5, formulation=f)
                nv, nc = model.NumVars, model.NumConstrs
                model.dispose()
            except Exception as exc:  # 建模失败（如求解器拒绝该规模）
                nv = nc = -1
            if f == "agg":
                row += f" {nv:8d} {nc:8d} |"
            elif f == "perop":
                row += f" {nv:10d} {nc:10d} |"
            else:
                row += f" {nc:9d}"
        print(row)
    print()


def main():
    t0 = time.perf_counter()
    bad = 0
    bad += t1_bf_crosscheck()
    bad += t2_milp_vs_full()
    bad += t3_fixed_assignment()
    bad += t4_join_forms()
    bad += t5_perm_vs_nonperm()
    bad += t6_lower_bounds()
    t7_model_size()
    print(f"=========== 总计不一致 {bad} 处，用时 {time.perf_counter() - t0:.1f}s ===========")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
