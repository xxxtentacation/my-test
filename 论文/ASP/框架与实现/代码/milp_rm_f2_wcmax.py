# -*- coding: utf-8 -*-
"""
MILP 实现 —— Rm → F2 | prmu | C^w_max   （多工序版本）
=============================================================================

问题定义（对应框架文档《论文框架_Rm到F2_WCmax.md》§2，v2.1 多工序推广）：

    预装配阶段：m 台**无关平行机** M = {1..m}。
                每个工件 j 由 **q_j ≥ 1 道预装配工序**组成，工序集 O_j = {o_{j,1},..,o_{j,q_j}}；
                每道工序 o 只需在一台机上加工（分配决策），在机 i 上的加工时间 p_{o,i}。
    装配阶段  ：两机流水车间 A1 → A2，加工时间分别为 a_j、b_j；置换调度（A1/A2 同序，前提 P1）。
    结构前提  ：P2' —— 所有预装配机按装配序列 Π 的相对顺序加工各自承担的工序。
    目标      ：min C^w_max = max_j w_j C_j，C_j 为工件 j 在 A2 上的完工（交付）时刻。

    ⇒ 每个工件共 q_j + 2 道工序（q_j 道预装配 + A1、A2 两道装配）。

模型对应《MILP模型公式.md》§2（置换模型），编号沿用：
    (1) 目标                    (2) 工序—机—位置分配唯一   (3) 工件—位置（同工件同位）
    (4) 位置唯一                (5) 工件唯一               (6) 机器负载递推
    (7) 机器在位指示 w_{ik}     (8) 汇合（组件完工）
    (9)(10) A1 就绪 + 递推      (11)(12) A2 起始 + 递推      (13) 位置→工件完工
    (14) 加权目标                (15)(16) 变量域

另外实现：前向编码（§2.2）、命题 3 下界族（§5.1）、H1 启发式（§9.1）、
非置换变体（§7.4）、暴力枚举校验、CLI（solve / verify / compare / bench）。
回归校验脚本：同目录 test_milp_multiop.py（T1–T7 七组，全部实测通过）。

依赖：gurobipy（本机 13.0.1）
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:  # pragma: no cover
    gp = None
    GRB = None
else:  # pragma: no cover
    # 默认关闭 Gurobi 日志（含许可证横幅）；需要日志时由 solve_milp(verbose=True) 打开
    gp.setParam("OutputFlag", 0)


# =============================================================================
# 1. 实例
# =============================================================================

@dataclass
class Instance:
    """Rm → F2 | prmu | C^w_max 的一个多工序实例。

    op_times[j][r][i]：工件 j 的第 r 道预装配工序在机 i 上的加工时间（默认同速机，此时对一切 i 该值相同）
    a[j], b[j]        ：工件 j 在装配机 A1 / A2 上的加工时间
    w[j]              ：工件 j 的权重
    """

    n: int
    m: int
    op_times: List[List[List[int]]]
    a: List[int]
    b: List[int]
    w: List[int]
    name: str = "inst"

    def __post_init__(self) -> None:
        assert len(self.op_times) == self.n, "op_times 的行数必须等于 n"
        for ops in self.op_times:
            assert len(ops) >= 1, "每个工件至少一道预装配工序"
            for times in ops:
                assert len(times) == self.m, "每道工序必须有 m 个机器加工时间"
                assert all(t >= 0 for t in times)
        assert len(self.a) == self.n and len(self.b) == self.n and len(self.w) == self.n
        assert all(x >= 0 for x in self.a) and all(x >= 0 for x in self.b)
        assert all(x > 0 for x in self.w), "权重必须为正"

    # ---- 派生量 -------------------------------------------------------------
    @property
    def q(self) -> List[int]:
        """每个工件的预装配工序数。"""
        return [len(ops) for ops in self.op_times]

    @property
    def n_ops(self) -> int:
        """预装配工序总数。"""
        return sum(self.q)

    @property
    def min_op_p(self) -> List[List[int]]:
        """min_op_p[j][r] = min_i p_{j,r,i}（工序在最优机器上的最短时间）。"""
        return [[min(times) for times in ops] for ops in self.op_times]

    @property
    def min_p(self) -> List[int]:
        """工件的最短组件完工下界 max_r min_i p_{j,r,i}（单工序时即 min_i p_ij）。"""
        return [max(v) for v in self.min_op_p]

    @property
    def total_p(self) -> List[int]:
        """工件总加工量（各工序最短时间之和 + 装配），用于启发式平手规则。"""
        return [sum(self.min_op_p[j]) + self.a[j] + self.b[j] for j in range(self.n)]

    @property
    def M_big(self) -> float:
        """big-M 常数：M = Σ_j ( Σ_r max_i p_{j,r,i} + a_j + b_j )。"""
        return float(sum(
            sum(max(times) for times in self.op_times[j]) + self.a[j] + self.b[j]
            for j in range(self.n)
        ))

    def to_dict(self) -> dict:
        return {
            "name": self.name, "n": self.n, "m": self.m,
            "op_times": self.op_times, "a": self.a, "b": self.b, "w": self.w,
        }


def generate_instance(
    n: int,
    m: int,
    p_max: int = 40,
    w_max: int = 30,
    seed: int = 0,
    weight_mode: str = "uniform",
    weight_levels: Optional[Sequence[int]] = None,
    n_ops: int = 1,
    op_count: str = "fixed",
    machine_mode: str = "identical",
    name: Optional[str] = None,
) -> Instance:
    """实例生成器（对齐框架文档 §10.1）。

    n_ops / op_count:
        op_count="fixed" → 每个工件恰好 n_ops 道预装配工序
        op_count="rand"  → 每个工件的工序数在 1..n_ops 之间随机
    machine_mode:
        "identical" → **同速机**（本文主模型 Pm → F2）：每道工序只采一次时间 p_o，
                      各机相同，故 op_times[j][r] = [p_o] * m；
        "unrelated"  → **无关机**：每道工序在每台机上独立采样 ~ UD[1,p_max]。
    """
    rng = random.Random(seed)
    op_times: List[List[List[int]]] = []
    for _ in range(n):
        qj = rng.randint(1, n_ops) if op_count == "rand" else n_ops
        if machine_mode == "identical":
            op_times.append([[rng.randint(1, p_max)] * m for _ in range(qj)])
        elif machine_mode == "unrelated":
            op_times.append([[rng.randint(1, p_max) for _ in range(m)] for _ in range(qj)])
        else:
            raise ValueError(f"未知的 machine_mode: {machine_mode}")
    a = [rng.randint(1, p_max) for _ in range(n)]
    b = [rng.randint(1, p_max) for _ in range(n)]
    if weight_mode == "uniform":
        w = [rng.randint(1, w_max) for _ in range(n)]
    elif weight_mode == "levels":
        lv = list(weight_levels) if weight_levels else [1, 10, 100]
        w = [rng.choice(lv) for _ in range(n)]
    else:
        raise ValueError(f"未知的 weight_mode: {weight_mode}")
    return Instance(n=n, m=m, op_times=op_times, a=a, b=b, w=w,
                    name=name or f"n{n}m{m}q{n_ops}s{seed}")


# =============================================================================
# 2. 前向编码（框架文档 §2.2，多工序版）
# =============================================================================

def forward_codification(
    inst: Instance, assign_ops: Sequence[Sequence[int]], seq: Sequence[int]
) -> Dict[str, object]:
    """给定工序—机分配 assign_ops[j][r]（0-based 机器号）与装配序列 seq（工件 0-based 列表），
    按式 (1)-(4) 计算完工时刻与目标值。

    P2' 语义：所有预装配机按 seq 的相对顺序加工分配到它的工序；
    工件 j 的组件完工 = 其各道工序完工的最大值；
    同一工件在同一机上的多道工序连续加工（其完工时刻与内部顺序无关）。
    """
    n, m = inst.n, inst.m
    load = [0] * m                 # 各预装配机累计负载
    R = [0] * n                    # 各工件的组件完工
    C1 = [0] * n
    C = [0] * n
    a1_free, a2_free = 0.0, 0.0
    for j in seq:
        rmax = 0
        for r, i in enumerate(assign_ops[j]):
            load[i] += inst.op_times[j][r][i]
            rmax = max(rmax, load[i])
        R[j] = rmax
        a1_free = max(rmax, a1_free) + inst.a[j]     # (2)
        C1[j] = a1_free
        a2_free = max(a1_free, a2_free) + inst.b[j]  # (3)
        C[j] = a2_free
    obj = max(inst.w[j] * C[j] for j in range(n))    # (4)
    return {"R": R, "C1": C1, "C": C, "obj": float(obj)}


# =============================================================================
# 3. 下界族（框架文档 §5.1，命题 3，多工序版）
# =============================================================================

def lower_bound(inst: Instance) -> Dict[str, float]:
    """命题 3：权重层级下界族（多工序版）。

    LB_job = max_j w_j ( max_r min_i p_{j,r,i} + a_j + b_j )
        —— 工件须完成全部 q_j 道工序；各工序可分配到不同机并行，故取 max_r 而非 sum_r
    LB_A1  = max_j W_j ( Σ_{l∈S_j} a_l + min_{l∈S_j} b_l )
    LB_A2  = max_j W_j ( Σ_{l∈S_j} b_l )
    LB_S1  = max_j W_j ( LB^{Rm}(S_j) + min_{l∈S_j}(a_l+b_l) )
    LB^{Rm}(S) = max{ max_{j∈S} max_r min_i p_{j,r,i} ,
                      (1/m) Σ_{j∈S} Σ_r min_i p_{j,r,i} }
    """
    n, m = inst.n, inst.m
    idx = sorted(range(n), key=lambda j: (-inst.w[j], inst.a[j] + inst.b[j]))
    mop = inst.min_op_p

    lb_job = max(inst.w[j] * (inst.min_p[j] + inst.a[j] + inst.b[j]) for j in range(n))

    lb_a1 = lb_a2 = lb_s1 = 0.0
    for j in range(1, n + 1):
        S = idx[:j]
        Wj = float(inst.w[S[-1]])
        lb_a1 = max(lb_a1, Wj * (sum(inst.a[t] for t in S) + min(inst.b[t] for t in S)))
        lb_a2 = max(lb_a2, Wj * sum(inst.b[t] for t in S))
        lb_rm = max(max(max(mop[t]) for t in S),
                    sum(sum(mop[t]) for t in S) / m)
        lb_s1 = max(lb_s1, Wj * (lb_rm + min(inst.a[t] + inst.b[t] for t in S)))

    return {"LB_job": lb_job, "LB_A1": lb_a1, "LB_A2": lb_a2, "LB_S1": lb_s1,
            "LB": max(lb_job, lb_a1, lb_a2, lb_s1)}


# =============================================================================
# 4. 启发式 H1（框架文档 §9.1，多工序版）
# =============================================================================

def greedy_lw(inst: Instance) -> Tuple[List[List[int]], List[int], float]:
    """H1 = LW 列表启发式：工件按 w 降序（平手按总加工量降序）；
    每道工序分配到"最早完工"的预装配机；装配序列按处理顺序追加。"""
    order = sorted(range(inst.n), key=lambda j: (-inst.w[j], -inst.total_p[j]))
    load = [0] * inst.m
    assign_ops: List[List[int]] = [[0] * inst.q[j] for j in range(inst.n)]
    seq: List[int] = []
    for j in order:
        for r in range(inst.q[j]):
            i = min(range(inst.m), key=lambda i: (load[i] + inst.op_times[j][r][i], i))
            assign_ops[j][r] = i
            load[i] += inst.op_times[j][r][i]
        seq.append(j)
    obj = forward_codification(inst, assign_ops, seq)["obj"]
    return assign_ops, seq, obj


# =============================================================================
# 5. MILP 模型
# =============================================================================

def _op_index(inst: Instance) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    """全局工序编号：op_id[j][r] 与 op_of[o]=(j,r)。"""
    op_id: List[List[int]] = []
    op_of: List[Tuple[int, int]] = []
    for j in range(inst.n):
        row = []
        for r in range(inst.q[j]):
            row.append(len(op_of))
            op_of.append((j, r))
        op_id.append(row)
    return op_id, op_of


def _build_permutation_model(
    inst: Instance,
    time_limit: float = 300.0,
    threads: int = 1,
    use_ineq: bool = True,
    ub: Optional[float] = None,
    fix_ops: Optional[Sequence[Sequence[int]]] = None,
    formulation: str = "agg",
):
    """构造多工序置换模型（《MILP模型公式.md》§2）。

    formulation —— (7)(8) 汇合约束的三种等价写法：
        "agg"   —— 聚合式（默认）：引入 0-1 变量 w[i,k] 表示"机 i 在位置 k 有活"，
                    约束数 m·n 而非 N_op·m·n，规模最小；
        "perop" —— 逐工序大 M：Rc[k] >= E[i,k] - M(1 - z[o,i,k])，共 N_op·m·n 条，LP 更紧但规模大；
        "ind"   —— 逐工序 indicator：Rc[k] >= E[i,k] ⟸ z[o,i,k]=1，数值上更稳。
    """
    if gp is None:
        raise RuntimeError("未安装 gurobipy")
    n, m = inst.n, inst.m
    M = inst.M_big
    M_i = [float(sum(inst.op_times[j][r][i] for j in range(n) for r in range(inst.q[j])))
           for i in range(m)]      # 机 i 的负载上界（比全局 M 紧得多）
    op_id, op_of = _op_index(inst)
    N_op = len(op_of)

    model = gp.Model(f"RmF2_multiop_{inst.n}x{inst.m}_q{inst.q[0]}")
    model.Params.OutputFlag = 0          # 先关日志，避免参数设置被打印
    model.Params.TimeLimit = time_limit
    model.Params.Threads = threads
    model.Params.MIPGap = 0.0

    # ---- 变量 ---------------------------------------------------------------
    z = model.addVars(N_op, m, n, vtype=GRB.BINARY, name="z")   # z[o,i,k]
    x = model.addVars(n, n, vtype=GRB.BINARY, name="x")         # x[j,k]
    E = model.addVars(m, n, lb=0.0, name="E")                    # 机器累计负载
    Rc = model.addVars(n, lb=0.0, name="Rc")                     # 汇合（组件完工）
    C1_k = model.addVars(n, lb=0.0, name="C1_k")
    C_k = model.addVars(n, lb=0.0, name="C_k")
    C_j = model.addVars(n, lb=0.0, name="C_j")
    Cw = model.addVar(lb=0.0, name="Cw")

    # ---- (2) 每道工序只出现在一个（机, 位置）------------------------------
    for o in range(N_op):
        model.addConstr(gp.quicksum(z[o, i, k] for i in range(m) for k in range(n)) == 1,
                        name=f"opassign_{o}")

    # ---- (3) 工件—位置：工件 j 的 q_j 道工序必须同处位置 k -----------------
    for j in range(n):
        for k in range(n):
            model.addConstr(
                gp.quicksum(z[op_id[j][r], i, k] for r in range(inst.q[j]) for i in range(m))
                == inst.q[j] * x[j, k], name=f"jobpos_{j}_{k}")

    # ---- (4)(5) 位置唯一与工件唯一 --------------------------------------------------
    for j in range(n):
        model.addConstr(gp.quicksum(x[j, k] for k in range(n)) == 1, name=f"jobone_{j}")
    for k in range(n):
        model.addConstr(gp.quicksum(x[j, k] for j in range(n)) == 1, name=f"posone_{k}")

    # ---- 固定分配（校验用）--------------------------------------------------
    if fix_ops is not None:
        for j in range(n):
            for r in range(inst.q[j]):
                o = op_id[j][r]
                for i in range(m):
                    if i != fix_ops[j][r]:
                        for k in range(n):
                            model.addConstr(z[o, i, k] == 0, name=f"fix_{o}_{i}_{k}")

    # ---- (6) 机器负载递推 --------------------------------------------------
    for i in range(m):
        for k in range(n):
            prev = 0.0 if k == 0 else E[i, k - 1]
            model.addConstr(
                E[i, k] == prev + gp.quicksum(
                    inst.op_times[op_of[o][0]][op_of[o][1]][i] * z[o, i, k] for o in range(N_op)),
                name=f"load_{i}_{k}")

    # ---- (7)(8) 汇合：组件完工 = 各工序完工的最大值 ----------------------------
    # 三种写法语义完全等价，区别只在规模与 LP 紧性。
    w = None
    if formulation == "ind":
        for o in range(N_op):
            for i in range(m):
                for k in range(n):
                    model.addGenConstrIndicator(z[o, i, k], 1, Rc[k] - E[i, k],
                                              GRB.GREATER_EQUAL, 0)
    elif formulation == "perop":
        for o in range(N_op):
            for i in range(m):
                for k in range(n):
                    model.addConstr(Rc[k] >= E[i, k] - M * (1 - z[o, i, k]),
                                    name=f"join_{o}_{i}_{k}")
    else:  # "agg"：w[i,k] = 1 ⟺ 位置 k 有活落在机 i 上
        Q = max(inst.q)
        w = model.addVars(m, n, vtype=GRB.BINARY, name="w")
        for i in range(m):
            for k in range(n):
                g = gp.quicksum(z[o, i, k] for o in range(N_op))
                model.addConstr(g >= w[i, k], name=f"joinge_{i}_{k}")
                model.addConstr(g <= Q * w[i, k], name=f"joinle_{i}_{k}")
                model.addConstr(Rc[k] >= E[i, k] - M_i[i] * (1 - w[i, k]),
                                name=f"join_{i}_{k}")

    # ---- (9)(10) A1 递推 ---------------------------------------------------
    for k in range(n):
        prev = 0.0 if k == 0 else C1_k[k - 1]
        model.addConstr(C1_k[k] >= Rc[k] + gp.quicksum(inst.a[j] * x[j, k] for j in range(n)),
                        name=f"a1a_{k}")
        model.addConstr(C1_k[k] >= prev + gp.quicksum(inst.a[j] * x[j, k] for j in range(n)),
                        name=f"a1b_{k}")
    # ---- (11)(12) A2 递推 ---------------------------------------------------
    for k in range(n):
        prev = 0.0 if k == 0 else C_k[k - 1]
        model.addConstr(C_k[k] >= C1_k[k] + gp.quicksum(inst.b[j] * x[j, k] for j in range(n)),
                        name=f"a2a_{k}")
        model.addConstr(C_k[k] >= prev + gp.quicksum(inst.b[j] * x[j, k] for j in range(n)),
                        name=f"a2b_{k}")
    # ---- (13) 位置 → 工件完工 -----------------------------------------------
    for j in range(n):
        for k in range(n):
            model.addConstr(C_j[j] >= C_k[k] - M * (1 - x[j, k]), name=f"jobfin_{j}_{k}")
    # ---- (14) 加权目标 ------------------------------------------------------
    for j in range(n):
        model.addConstr(Cw >= inst.w[j] * C_j[j], name=f"wobj_{j}")

    # ---- 有效不等式 ---------------------------------------------------------
    if use_ineq:
        for j in range(n):
            model.addConstr(Cw >= inst.w[j] * (inst.min_p[j] + inst.a[j] + inst.b[j]),
                            name=f"ineqI1_{j}")
            model.addConstr(C_j[j] >= inst.min_p[j] + inst.a[j] + inst.b[j],
                            name=f"ineqI1p_{j}")
        model.addConstr(Cw >= lower_bound(inst)["LB"], name="ineqI2")

    if ub is not None:
        model.addConstr(Cw <= ub, name="ubcut")

    model.setObjective(Cw, GRB.MINIMIZE)
    model.update()
    return model, dict(z=z, x=x, E=E, Rc=Rc, C1_k=C1_k, C_k=C_k, C_j=C_j, Cw=Cw,
                       op_id=op_id, op_of=op_of)


def _build_nonpermutation_model(inst: Instance, time_limit: float = 300.0,
                                threads: int = 1):
    """非置换变体（框架文档 §7.4）：保留 P2'，放开 A1/A2 同序。

      z[o,i,k]：工序 o 在机 i、预装配位置 k
      x[j,k]  ：工件 j 的预装配位置
      u[j,k]  ：工件 j 在 A1 的第 k 位
      v[j,k]  ：工件 j 在 A2 的第 k 位
    该模型是置换模型的**放松**，故最优值 ≤ 置换模型最优值。
    """
    if gp is None:
        raise RuntimeError("未安装 gurobipy")
    n, m = inst.n, inst.m
    M = inst.M_big
    M_i = [float(sum(inst.op_times[j][r][i] for j in range(n) for r in range(inst.q[j])))
           for i in range(m)]      # 机 i 的负载上界
    op_id, op_of = _op_index(inst)
    N_op = len(op_of)

    model = gp.Model(f"RmF2_multiop_nonperm_{inst.n}x{inst.m}")
    model.Params.OutputFlag = 0          # 先关日志，避免参数设置被打印
    model.Params.TimeLimit = time_limit
    model.Params.Threads = threads
    model.Params.MIPGap = 0.0

    z = model.addVars(N_op, m, n, vtype=GRB.BINARY, name="z")
    x = model.addVars(n, n, vtype=GRB.BINARY, name="x")
    u = model.addVars(n, n, vtype=GRB.BINARY, name="u")
    v = model.addVars(n, n, vtype=GRB.BINARY, name="v")
    E = model.addVars(m, n, lb=0.0, name="E")
    Rc = model.addVars(n, lb=0.0, name="Rc")
    Rcomp_j = model.addVars(n, lb=0.0, name="Rcomp_j")
    AC_j = model.addVars(n, lb=0.0, name="AC_j")
    C1_k = model.addVars(n, lb=0.0, name="C1_k")
    C2_k = model.addVars(n, lb=0.0, name="C2_k")
    C_j = model.addVars(n, lb=0.0, name="C_j")
    Cw = model.addVar(lb=0.0, name="Cw")

    for o in range(N_op):
        model.addConstr(gp.quicksum(z[o, i, k] for i in range(m) for k in range(n)) == 1)
    for j in range(n):
        for k in range(n):
            model.addConstr(gp.quicksum(z[op_id[j][r], i, k]
                                        for r in range(inst.q[j]) for i in range(m))
                            == inst.q[j] * x[j, k])
        model.addConstr(gp.quicksum(x[j, k] for k in range(n)) == 1)
        model.addConstr(gp.quicksum(u[j, k] for k in range(n)) == 1)
        model.addConstr(gp.quicksum(v[j, k] for k in range(n)) == 1)
    for k in range(n):
        model.addConstr(gp.quicksum(x[j, k] for j in range(n)) == 1)
        model.addConstr(gp.quicksum(u[j, k] for j in range(n)) == 1)
        model.addConstr(gp.quicksum(v[j, k] for j in range(n)) == 1)

    for i in range(m):
        for k in range(n):
            prev = 0.0 if k == 0 else E[i, k - 1]
            model.addConstr(E[i, k] == prev + gp.quicksum(
                inst.op_times[op_of[o][0]][op_of[o][1]][i] * z[o, i, k] for o in range(N_op)))
    # (7)(8) 汇合：与置换模型同构，采用聚合式 w[i,k]
    Q = max(inst.q)
    w = model.addVars(m, n, vtype=GRB.BINARY, name="w")
    for i in range(m):
        for k in range(n):
            g = gp.quicksum(z[o, i, k] for o in range(N_op))
            model.addConstr(g >= w[i, k])
            model.addConstr(g <= Q * w[i, k])
            model.addConstr(Rc[k] >= E[i, k] - M_i[i] * (1 - w[i, k]))
    for j in range(n):
        for k in range(n):
            model.addConstr(Rcomp_j[j] >= Rc[k] - M * (1 - x[j, k]))
            model.addConstr(AC_j[j] >= C1_k[k] - M * (1 - u[j, k]))
            model.addConstr(C1_k[k] >= Rcomp_j[j] + inst.a[j] * u[j, k] - M * (1 - u[j, k]))
    for k in range(n):
        prev = 0.0 if k == 0 else C1_k[k - 1]
        model.addConstr(C1_k[k] >= prev + gp.quicksum(inst.a[j] * u[j, k] for j in range(n)))
    for j in range(n):
        for k in range(n):
            model.addConstr(C2_k[k] >= AC_j[j] + inst.b[j] * v[j, k] - M * (1 - v[j, k]))
    for k in range(n):
        prev = 0.0 if k == 0 else C2_k[k - 1]
        model.addConstr(C2_k[k] >= prev + gp.quicksum(inst.b[j] * v[j, k] for j in range(n)))
    for j in range(n):
        for k in range(n):
            model.addConstr(C_j[j] >= C2_k[k] - M * (1 - v[j, k]))
        model.addConstr(Cw >= inst.w[j] * C_j[j])
        model.addConstr(Cw >= inst.w[j] * (inst.min_p[j] + inst.a[j] + inst.b[j]))
    model.addConstr(Cw >= lower_bound(inst)["LB"])
    model.setObjective(Cw, GRB.MINIMIZE)
    model.update()
    return model, dict(z=z, Cw=Cw)


# =============================================================================
# 6. 求解与解提取
# =============================================================================

def _extract_permutation(model, vars_, inst: Instance):
    """从求解结果提取 (assign_ops, seq) 并用前向编码复核目标值。"""
    n, m = inst.n, inst.m
    z = vars_["z"]
    op_of = vars_["op_of"]
    assign_ops: List[List[int]] = [[-1] * inst.q[j] for j in range(n)]
    pos_of: Dict[int, int] = {}
    for o in range(len(op_of)):
        j, r = op_of[o]
        for i in range(m):
            for k in range(n):
                if z[o, i, k].X > 0.5:
                    assign_ops[j][r] = i
                    pos_of[j] = k
                    break
    if any(v < 0 for ops in assign_ops for v in ops) or len(pos_of) != n:
        return None, None, None
    seq = sorted(range(n), key=lambda j: pos_of[j])
    res = forward_codification(inst, assign_ops, seq)
    return assign_ops, seq, res["obj"]


def solve_milp(
    inst: Instance,
    time_limit: float = 300.0,
    threads: int = 1,
    use_ineq: bool = True,
    warm_start: bool = True,
    ub_cut: bool = True,
    formulation: str = "agg",
    nonpermutation: bool = False,
    fix_ops: Optional[Sequence[Sequence[int]]] = None,
    verbose: bool = False,
) -> Dict[str, object]:
    """求解单个实例，返回 dict（目标值、解、界、运行时间等）。"""
    if nonpermutation:
        model, vars_ = _build_nonpermutation_model(inst, time_limit, threads)
        model.Params.OutputFlag = 1 if verbose else 0
        t0 = time.perf_counter()
        model.optimize()
        rt = time.perf_counter() - t0
        status = model.Status
        obj = model.ObjVal if status == GRB.OPTIMAL else None
        bound = model.ObjBound
        model.dispose()
        return {"status": int(status), "obj": obj, "bound": bound, "runtime": rt,
                "nonpermutation": True}

    assign0, seq0, obj0 = greedy_lw(inst)
    ub = obj0 if ub_cut else None

    model, vars_ = _build_permutation_model(
        inst, time_limit=time_limit, threads=threads, use_ineq=use_ineq,
        ub=ub, fix_ops=fix_ops, formulation=formulation,
    )
    model.Params.OutputFlag = 1 if verbose else 0

    if warm_start:
        z = vars_["z"]
        op_of = vars_["op_of"]
        pos_of = {j: k for k, j in enumerate(seq0)}
        for o in range(len(op_of)):
            j, r = op_of[o]
            k = pos_of[j]
            for i in range(inst.m):
                z[o, i, k].Start = 1 if assign0[j][r] == i else 0

    t0 = time.perf_counter()
    model.optimize()
    rt = time.perf_counter() - t0
    status = model.Status
    milp_obj = model.ObjVal if status in (GRB.OPTIMAL, GRB.SUBOPTIMAL) else None
    bound = model.ObjBound

    assign, seq, check_obj = (None, None, None)
    if milp_obj is not None:
        assign, seq, check_obj = _extract_permutation(model, vars_, inst)
    model.dispose()

    return {
        "status": int(status), "obj": milp_obj, "bound": bound, "runtime": rt,
        "assign_ops": assign, "seq": seq, "recheck_obj": check_obj,
        "heur_obj": obj0, "lb": lower_bound(inst)["LB"],
        "nonpermutation": False,
        "consistent": (check_obj is not None and milp_obj is not None
                       and abs(check_obj - milp_obj) < 1e-6),
    }


# =============================================================================
# 7. 暴力枚举校验
# =============================================================================

def brute_force_full(inst: Instance) -> float:
    """穷举（工序→机 的分配 × 装配序列），仅适用于极小 n。"""
    best = math.inf
    q = inst.q
    op_ranges = [range(inst.m) for _ in range(sum(q))]
    for seq in itertools.permutations(range(inst.n)):
        for flat in itertools.product(*op_ranges):
            assign_ops, idx = [], 0
            for j in range(inst.n):
                row = []
                for _ in range(q[j]):
                    row.append(flat[idx]); idx += 1
                assign_ops.append(row)
            v = forward_codification(inst, assign_ops, list(seq))["obj"]
            if v < best:
                best = v
    return best


def brute_force_fixed_ops(inst: Instance, assign_ops: Sequence[Sequence[int]]) -> float:
    """固定工序→机分配，穷举装配序列。"""
    best = math.inf
    for seq in itertools.permutations(range(inst.n)):
        v = forward_codification(inst, assign_ops, list(seq))["obj"]
        if v < best:
            best = v
    return best


# =============================================================================
# 8. 命令行
# =============================================================================

def _close(x: float, y: float, rel: float = 1e-7) -> bool:
    """数值比较容差（Gurobi 默认可行性容差为 1e-6）。"""
    return abs(x - y) <= rel * max(1.0, abs(y))


def cmd_solve(args) -> None:
    inst = generate_instance(args.n, args.m, args.p_max, args.w_max, args.seed,
                             args.weight_mode, args.weight_levels,
                             n_ops=args.n_ops, op_count=args.op_count)
    lb = lower_bound(inst)
    print(f"[实例] {inst.name}  n={inst.n} m={inst.m} 工序数 q={inst.q} "
          f"总工序={inst.n_ops} p_max={args.p_max} w_max={args.w_max}")
    print(f"       权重类数 K = {len(set(inst.w))}；下界 LB = {lb['LB']:.1f} "
          f"(job {lb['LB_job']:.1f} / A1 {lb['LB_A1']:.1f} / A2 {lb['LB_A2']:.1f} / S1 {lb['LB_S1']:.1f})")
    res = solve_milp(inst, time_limit=args.time_limit, threads=args.threads,
                     use_ineq=not args.no_ineq, warm_start=not args.no_warm,
                     ub_cut=not args.no_ub, formulation=args.formulation,
                     verbose=args.verbose)
    st = {GRB.OPTIMAL: "OPTIMAL", GRB.SUBOPTIMAL: "SUBOPTIMAL",
          GRB.TIME_LIMIT: "TIME_LIMIT", GRB.INFEASIBLE: "INFEASIBLE"}.get(
        res["status"], f"STATUS_{res['status']}")
    print(f"[求解] 状态={st}  目标={res['obj']}  下界={res['bound']:.2f}  "
          f"运行时间={res['runtime']:.2f}s  启发式={res['heur_obj']:.1f}")
    if res["obj"] is not None:
        gap = (res["obj"] - lb["LB"]) / max(lb["LB"], 1e-9) * 100
        print(f"       相对下界 gap = {gap:.2f}%   前向编码复核 = {res['recheck_obj']:.1f} "
              f"（一致={res['consistent']}）")
        print(f"       工序分配 assign_ops = {res['assign_ops']}")
        print(f"       装配序列 seq        = {res['seq']}")
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump({"instance": inst.to_dict(),
                       "result": {k: v for k, v in res.items() if k not in ("assign_ops", "seq")},
                       "assign_ops": res.get("assign_ops"), "seq": res.get("seq")},
                      f, ensure_ascii=False, indent=2)
        print(f"       已写出 {args.dump}")


def cmd_verify(args) -> None:
    """MILP vs 暴力枚举（全枚举 + 固定分配枚举）。"""
    print("=== 校验 1：全枚举（工序分配 × 装配序列）===")
    bad = 0
    for t in range(args.trials):
        n = random.randint(3, args.max_n)
        m = random.randint(2, args.max_m)
        inst = generate_instance(n, m, args.p_max, args.w_max, seed=1000 + t,
                                 weight_mode="levels", weight_levels=[1, 5, 20],
                                 n_ops=args.n_ops, op_count=args.op_count)
        res = solve_milp(inst, time_limit=60, warm_start=False, ub_cut=False)
        bf = brute_force_full(inst)
        ok = res["obj"] is not None and _close(res["obj"], bf)
        if not ok:
            bad += 1
            print(f"  [不一致] n={n} m={m} q={inst.q} MILP={res['obj']} 暴力={bf}  {inst.name}")
        elif t < args.show:
            print(f"  [一致] n={n} m={m} q={inst.q} 目标={bf:.0f}  {inst.name}")
    print(f"  小结：{args.trials} 个实例，不一致 {bad} 个")

    print("=== 校验 2：固定工序分配，序列穷举 ===")
    bad2 = 0
    for t in range(args.trials):
        n = random.randint(3, args.max_n)
        m = random.randint(2, args.max_m)
        inst = generate_instance(n, m, args.p_max, args.w_max, seed=5000 + t,
                                 weight_mode="levels", weight_levels=[1, 5, 20],
                                 n_ops=args.n_ops, op_count=args.op_count)
        rng = random.Random(t)
        assign_ops = [[rng.randrange(m) for _ in range(inst.q[j])] for j in range(n)]
        res = solve_milp(inst, time_limit=60, warm_start=False, ub_cut=False,
                         fix_ops=assign_ops)
        bf = brute_force_fixed_ops(inst, assign_ops)
        ok = res["obj"] is not None and _close(res["obj"], bf)
        if not ok:
            bad2 += 1
            print(f"  [不一致] n={n} m={m} q={inst.q} MILP={res['obj']} 暴力={bf}")
        elif t < args.show:
            print(f"  [一致] n={n} m={m} q={inst.q} 目标={bf:.0f}")
    print(f"  小结：{args.trials} 个实例，不一致 {bad2} 个")


def cmd_compare(args) -> None:
    """置换模型 vs 非置换模型 —— 前提 P1 的数值检验。"""
    print("=== P1 数值检验：置换最优值 vs 非置换最优值 ===")
    diff = 0
    for t in range(args.trials):
        n = random.randint(4, args.max_n)
        m = random.randint(2, args.max_m)
        inst = generate_instance(n, m, args.p_max, args.w_max, seed=9000 + t,
                                 weight_mode="levels", weight_levels=[1, 5, 20],
                                 n_ops=args.n_ops, op_count=args.op_count)
        rp = solve_milp(inst, time_limit=120)
        rn = solve_milp(inst, time_limit=120, nonpermutation=True)
        if rp["obj"] is None or rn["obj"] is None:
            print(f"  [未解出] n={n} m={m} q={inst.q}")
            continue
        gap = rp["obj"] - rn["obj"]
        same = _close(rp["obj"], rn["obj"])
        tag = "相等（P1 成立）" if same else f"非置换更优 {gap:.0f}（P1 被否证）"
        if not same:
            diff += 1
        print(f"  n={n} m={m} q={inst.q}  置换={rp['obj']:.0f}  非置换={rn['obj']:.0f}  {tag}")
    print(f"  小结：{args.trials} 个实例中，非置换严格更优的有 {diff} 个")


def cmd_bench(args) -> None:
    """规模扫描：求解时间与 gap。"""
    print("=== 规模扫描（多工序置换模型）===")
    for n in [int(x) for x in args.n_list.split(",")]:
        for m in [int(x) for x in args.m_list.split(",")]:
            inst = generate_instance(n, m, args.p_max, args.w_max, seed=args.seed,
                                     weight_mode=args.weight_mode, weight_levels=args.weight_levels,
                                     n_ops=args.n_ops, op_count=args.op_count)
            lb = lower_bound(inst)["LB"]
            t0 = time.perf_counter()
            res = solve_milp(inst, time_limit=args.time_limit)
            rt = time.perf_counter() - t0
            obj = res["obj"]
            gap = (obj - lb) / lb * 100 if obj else float("nan")
            print(f"  n={n:3d} m={m} q={args.n_ops}: 状态={res['status']} 目标={obj} "
                  f"LB={lb:.0f} gap={gap:.2f}% 时间={rt:.2f}s")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pm → F2 | prmu | C^w_max（多工序版）的 MILP 实现（同速机为默认；无关机用 machine_mode=unrelated）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--n", type=int, default=12)
        sp.add_argument("--m", type=int, default=2)
        sp.add_argument("--p-max", dest="p_max", type=int, default=40)
        sp.add_argument("--w-max", dest="w_max", type=int, default=30)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--weight-mode", dest="weight_mode", default="uniform",
                        choices=["uniform", "levels"])
        sp.add_argument("--weight-levels", dest="weight_levels", type=int, nargs="*",
                        default=None)
        sp.add_argument("--n-ops", dest="n_ops", type=int, default=2,
                        help="每个工件的预装配工序数")
        sp.add_argument("--op-count", dest="op_count", default="fixed",
                        choices=["fixed", "rand"], help="fixed=每个工件同工序数；rand=1..n_ops 随机")
        sp.add_argument("--time-limit", dest="time_limit", type=float, default=300.0)
        sp.add_argument("--threads", type=int, default=1)
        sp.add_argument("--no-ineq", action="store_true", help="不加有效不等式")
        sp.add_argument("--no-warm", action="store_true", help="不加热启动")
        sp.add_argument("--no-ub", action="store_true", help="不加目标上界割")
        sp.add_argument("--formulation", choices=["agg", "perop", "ind"], default="agg",
                        help="(7)(8) 汇合约束写法：agg=聚合(默认)/perop=逐工序大M/ind=逐工序指示变量")
        sp.add_argument("--verbose", action="store_true")
        return sp

    sp = common(sub.add_parser("solve", help="求解单个实例"))
    sp.add_argument("--dump", type=str, default=None)
    sp.set_defaults(func=cmd_solve)

    sp = common(sub.add_parser("verify", help="与暴力枚举交叉校验"))
    sp.add_argument("--trials", type=int, default=5)
    sp.add_argument("--max-n", dest="max_n", type=int, default=5)
    sp.add_argument("--max-m", dest="max_m", type=int, default=2)
    sp.add_argument("--show", type=int, default=3)
    sp.set_defaults(func=cmd_verify)

    sp = common(sub.add_parser("compare", help="置换 vs 非置换（P1 数值检验）"))
    sp.add_argument("--trials", type=int, default=5)
    sp.add_argument("--max-n", dest="max_n", type=int, default=6)
    sp.add_argument("--max-m", dest="max_m", type=int, default=2)
    sp.set_defaults(func=cmd_compare)

    sp = common(sub.add_parser("bench", help="规模扫描"))
    sp.add_argument("--n-list", dest="n_list", default="8,12,16")
    sp.add_argument("--m-list", dest="m_list", default="2")
    sp.set_defaults(func=cmd_bench)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except gp.GurobiError as e:
        print(f"[GurobiError] {e}", file=sys.stderr)
        print("提示：可减小 n/m/q，或检查模型是否超出求解器可用资源。", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
