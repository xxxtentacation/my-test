# -*- coding: utf-8 -*-
"""
割平面 (I1)(I1')(I2) 的 A/B 对照（同速机 Pm -> F2 口径）：
同一实例、同一设置，唯一变量是是否加有效不等式。
  根 LP 界：以 NodeLimit = 1 取求解器在根节点给出的界
  节点数：以求解器实际访问的节点数为主指标，时间为辅
用法：python test_milp_cuts.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import milp_rm_f2_wcmax as M

SPECS = [
    (2, 12, 2), (2, 14, 2), (2, 16, 2),
    (2, 12, 3), (2, 14, 3), (2, 16, 3),
    (1, 12, 2), (1, 14, 2),
]


def run(inst, use_ineq, time_limit=100.0):
    model, _ = M._build_permutation_model(inst, time_limit=time_limit, threads=1,
                                         use_ineq=use_ineq, ub=None)
    model.Params.NodeLimit = 1
    model.optimize()
    root = model.ObjBound
    model.dispose()

    model, _ = M._build_permutation_model(inst, time_limit=time_limit, threads=1,
                                         use_ineq=use_ineq, ub=None)
    t0 = time.perf_counter()
    model.optimize()
    rt = time.perf_counter() - t0
    nodes = model.NodeCount
    obj = model.ObjVal if model.Status == M.GRB.OPTIMAL else None
    bound = model.ObjBound
    model.dispose()
    return root, nodes, rt, obj, bound


def main():
    print("q,n,m | 根界 加/不加 | 节点 加/不加 | 时间 加/不加 (s) | 目标 | 相对LB gap")
    for q, n, m in SPECS:
        inst = M.generate_instance(n, m, 40, 30, seed=0, weight_mode="uniform",
                                   n_ops=q, op_count="fixed")
        lb = M.lower_bound(inst)["LB"]
        r_on = run(inst, True)
        r_off = run(inst, False)
        gap = (r_on[3] - lb) / lb * 100 if r_on[3] else float("nan")
        print(f"{q},{n},{m} | {r_on[0]:.0f} / {r_off[0]:.0f} | {r_on[1]} / {r_off[1]} | "
              f"{r_on[2]:.2f} / {r_off[2]:.2f} | {r_on[3]} | {gap:.2f}%")


if __name__ == "__main__":
    main()
