# TFWM → ASP 可迁移性分析

> 基准文献：TFWM = Chen, Liu, Li, Li, Yuan, *Minimizing the weighted makespan in a two-machine flow shop*（工作区 `TFWM.pdf`，38 页）。
> 目标场景：ASP = 装配流水车间（Assembly flowshop），对照文献为工作区 `多阶段FS.pdf`（Fernandez-Viagas, Talens & Framinan, EJOR 2022, DP`m→Fm`，下称 MASP）与 `分布式.pdf`（Pourhejazy et al., AOR 2023, (DP`m→1`)→0, mixed-STsd, 下称 DTSAFSP-MS）。
> 分析目标：识别 TFWM 中**可以迁移**到 ASP 的机制、迁移代价与失效边界，给出可直接落地的研究路线。

---

## 0. 结论速览：迁移矩阵

| # | TFWM 组件 | ASP 对应物 | 迁移度 | 主要风险 / 代价 |
|---|---|---|---|---|
| A | 目标函数 `C^w_max = max_j w_j C_j` | 同形，`C_j` 取装配链末机完工时间 | ★★★★★ | 几乎无（ASP 文献尚无此目标） |
| B | 存在最优置换调度 | Potts et al. (1995) 单序列解 | ★★★★★ | 无（ASP 已自带） |
| C | 权重块划分 + 恒等式 (14) | 原样保留 | ★★★★★ | 无 |
| D | 正则调度引理 3.1 / 3.2 | 需 ASP 版"块内重排规则" | ★★☆☆☆ | **最高风险**：`m1≥2` 时块内 makespan 本身强 NP-hard，正则性很可能失效 |
| E | 伪多项式精确 DP（Alg. 2） | 状态维由 4 扩为 `m1+2`/块 | ★★★☆☆ | `P^{K(m1+2)}`，只能 `m1∈{1,2}, K=2` 级别 |
| F | 几何舍入 FPTAS / 权重比 PTAS | 依附于 DP 的元技术 | ★★☆☆☆ | 无 DP 则无从挂载 |
| G | MILP 位置指派模型 (37)–(48) | 加装配阶段递推 | ★★★★★ | 变量量 `O(n²)` |
| H | LW / NEH / LW-NEH / WSPT | 直接改写评估函数 | ★★★★☆ | 插入评估由 `O(n)`→`O(n)`，整体 `O(n³)` |
| I | LW、LW-NEH 的 2-近似界 | 需重推 ASP 下界 | ★★☆☆☆ | 常数可能变差 |
| J | WSPT 无界比率（负面结论） | 迁移为"加权 max 型目标禁用 WSPT" | ★★★★☆ | ASP 中需重新构造反例 |
| K | NP-hard 归约（Partition / 3-Partition） | `m1=1` 时 ASP 退化为两机流水车间 | ★★★★★ | `m1≥2` 需新归约 |
| L | 实验协议（gap%、MILP/LB 双基准、UD 分布） | 直接复用 | ★★★★☆ | 需 ASP 侧下界与实例生成器 |

**一句话结论**：TFWM 的**目标函数层（B、C、A）、建模层（G）、算法层（H）、复杂性层（K）、实验层（L）**几乎可整体平移；**结构层（D）是全部价值与全部风险所在**——它恰好只在 ASP 退化为两机流水车间（`m1=1`）时成立，而这正是 ASP 最不"装配"的情形。多阶段装配（`m1≥2` 或 `m2≥2`）是这块石头真正能啃出论文的地方。

---

## 1. 两篇 ASP 基准文献的模型记号（迁移时对齐用）

**MASP（多阶段装配流水车间，DP`m→Fm`）**

- 第一阶段：`m1` 台**专用平行机**，作业 `j` 在每台机上各做一个组件；作业顺序在所有 `m1` 台机上相同（由单一序列 `Π` 决定）。
- 第二阶段（装配相）：`m2` 台机器构成流水车间，顺序在 `m2` 台间**必须相同**（permutation 假设）。
- 完工时间递推（MASP 论文 Eq. (1)–(4)）：
  ```
  C_{i,π_k} = Σ_{l=1}^{k} p_{i,π_l},                       i ≤ m1
  C_{m1+1,π_k} = max{ max_{i≤m1} C_{i,π_k}, C_{m1+1,π_{k-1}} } + p_{m1+1,π_k}
  C_{m1+i,π_k} = max{ C_{m1+i-1,π_k}, C_{m1+i,π_{k-1}} } + p_{m1+i,π_k},   i ≥ 2
  ```
- 关键：**目标只有 `Cmax`**；加速过程（关键路径 DAG）把插入式局部搜索从 `O(n²m)` 降到 `O(nm)`；四个构造启发式 `JbH_CB`、`DCA`、`NEHS`、`FTF`（前两者基于 Johnson 归约）。

**DTSAFSP-MS（分布式两阶段装配 + 混合设置时间）**

- 结构：`F` 个工厂，工厂内 `m` 台多用途生产机（第一阶段，序列相关设置时间 SDST）+ 1 台装配机（第二阶段，无设置时间）；作业一旦分配到工厂不得再移动。
- 记号：`X_{i,j}`（工厂内作业 `i` 的后继为 `j`）、`AP_j`（作业 `j` 在生产阶段完工）、`AC_j`（装配完工）、`Cmax = max_j AC_j`。
- 同样**只有 `Cmax`**，用 MIG（Meta-Lamarckian Iterated Greedy）求解。

**共同缺口（这就是切入点）**：ASP 族的目标函数谱系为 `Cmax` → `ΣC_j`（总完工时间）→ `Lmax` → `Cmax` 与 `Lmax` 加权和（Al-Anzi & Allahverdi, COR 2009）→ `Cmax` 与平均 `C_j` 加权和 → 总加权流时间（Tozkapan et al., 2003）→ 多目标 max/mean 完工时间（Xiong & Xing, 2014, 分布式）。**没有任何一篇做 `max_j w_j C_j`（加权 makespan）**。TFWM 的目标函数层是纯增量。

---

## 2. 逐项迁移分析

### A. 目标函数：加权 makespan 进入 ASP —— 直接可用，且是空白点

**机制**。TFWM 定义 `C^w_max = max_j w_j C_j`，取"最差被服务订单"的加权完工时间而非加权和，避免高权重订单被大量低权重订单稀释。

**ASP 对应**。把 `C_j` 定义为**装配链末机（第二阶段最后一台机）的完工时间**，即 MASP 的 `C_{m1+m2,π_k}`、DTSAFSP-MS 的 `AC_j`。物理含义：装配车间里"整机交付时刻"的加权最差值。定制化/高精度装配车间（医疗器械、航空支架）场景与 TFWM 的动机叙事（外科器械 vs 标准螺钉）完全同构。

**可直接复用的数学事实**：
1. 装配链完工时间沿序列位置**单调不减**（作业在装配机/装配流水线上依次完工）→ TFWM 恒等式 (14) 的前提在 ASP 中自动成立。
2. 若目标含"最差订单"语义，加权 makespan 比加权完工时间之和更契合"优先保障高价值订单准时交付"的场景。

**研究价值**。ASP 至今无人做这个目标，且 ASP 的多级汇合结构（并行组件机 → 汇合 → 装配流水）使"权重块"结构可能比两机流水车间更脆弱，属于有理论含量、又有工程意义的选题。

---

### B. 置换调度 / 单序列解 —— 已由 ASP 自身提供

TFWM 第 1.1 节靠 Johnson 的经典论证证明 `F2||C^w_max` 存在最优置换调度。ASP 中这一步**不需要迁移**：Potts et al. (1995) 已证明两阶段装配问题只需考虑序列解；MASP 明确假设装配阶段各机同序。决策变量本质上只剩**一个序列 `Π`**（分布式情形再加工厂分配）。

**含义**：TFWM 第 1 节的"置换化归约"整节可删，直接从序列模型起步，节省一节篇幅。

---

### C. 权重块划分与恒等式 (14) —— 逐字可迁移

**TFWM 机制**。按权重降序把序列切成 `K` 个连续块：第 `k` 块以权重 `W_k` 的作业结尾，块内所有作业权重 `≤ W_k`。由此

```
C^w_max(π) = max_k { W_k · C_{π(ℓ_k)} }        (TFWM 式 14)
```

**为什么与机器无关**：该恒等式只用两件事——(i) 块内权重上界 `W_k`；(ii) 完工时间沿序列单调不减。ASP 两者皆满足。

**ASP 版照抄**（记号建议 `Π = (π_1,...,π_n)`，块尾位置 `ℓ_k`）：

```
C^w_max(Π) = max_{k=1..K} { W_k · C_{m1+m2, π_{ℓ_k}} }
```

**研究价值**。这条恒等式把 `max` 型目标从"逐作业求 max"压缩成"逐权重类求 max"，是后续 DP 状态设计（只跟踪块尾完工时间）与下界构造（TFWM 式 (50) 的 ASP 版）的地基。**迁移成本 ≈ 0，收益立刻兑现**。

---

### D. 正则调度引理（Lemma 3.1 / 3.2）—— 全部价值与全部风险所在

**TFWM 机制**。块内按 Johnson 规则重排：
1. 不改变块内作业占据的位置区间（式 15）；
2. 不改变块尾在 M1 上的完工时间（块的 `A_k` 不变）；
3. 由此归纳出块尾完工时间不增、块内 `max w_j C_j` 不增 → 存在**正则调度**（每块内部即 Johnson 序）。

**ASP 侧的困难**。ASP 的"Johnson 对应物"不是 Johnson 规则，而是下面这一族：

| 场景 | 可用排序规则 | 来源 |
|---|---|---|
| `m1=1`（退化为两机流水车间） | **Johnson 规则，逐字可用** | Johnson (1954) |
| `DPm→1`, `m1≥2` | `LCL_1,LCL_2,LCL_3` / `SMN_1..SMN_14` / 机器支配归约到单机或两机流水车间 | Lee et al. (1993); Sun et al. (2003); Fernandez-Viagas & Framinan (2017) |
| `DPm→Fm`（MASP） | `JbH_CB`（把装配相归约为最饱和机 + Johnson）、`DCA`（分治成 `C(m2+1,2)` 个两机子问题） | Fernandez-Viagas et al. (2022) |

**关键判断**：`m1 ≥ 2` 时，"在给定块内使块尾完工最小"本身就是 `DPm→1||Cmax` 的一个子问题，而 `DPm→1||Cmax` 在 `m1=2` 时已被 Lee et al. (1993) 证明**强 NP-hard**。因此**不存在**类似 Johnson 的多项式可算规则能保证块内最优，正则调度引理在 `m1≥2` 时几乎必然失效。

这与 TFWM 自己的结论一致且互相印证：TFWM 在第 6 节明确指出"关键块结构性质在 `m≥3` 流水车间甚至对置换调度都不成立"。ASP 的 `m1=2, m2=1` 在结构上就是"两台并行组件机 + 一台汇合机"，比 `m≥3` 流水车间更不规则。

**迁移的可行替代路线**（三选一，按工作量递增）：
1. **退化路线**：只研究 `m1=1`（= 两机流水车间），TFWM 全部结论逐字成立，但学术增量几乎为零，只能作为"ASP 上的特例验证"。
2. **弱化正则性**：把"块内最优重排"放宽为"块内按 ASP 版支配规则重排不劣"，允许 `O(ε)` 或支配型（dominance）结论。ASP 文献本身有丰富的支配关系工具箱（Hariri & Potts 1997 的 TAFP 支配性质、机器支配归约），这是**最可能做成定理**的一条。
3. **放弃块结构，走序列级 DP**：用 ASP 的关键路径 DAG 直接做序列 DP（见下条 E 的替代方案）。

**额外实现细节**：TFWM 引理 3.1 的证明用零加工时间虚作业 `J_0` 把 M2 的可用时刻对齐到块起点。ASP 版需要等价的"虚装配"处理——组件机侧与装配机侧的可用时刻不同源（组件机 `A_k^{(i)}` vs 装配机 `S_k`），这一处必须重新推导，是最容易出错的地方。

---

### E. 伪多项式精确 DP（Algorithm 2）—— 状态需扩维，但结构可平移

**TFWM 机制**。每块一个 4 元组 `X_k = (A_k, B_k, C_k, L_k)`：`A_k/B_k` = 块内 M1/M2 累计加工时间，`C_k` = 块独立排程的 makespan，`L_k` = 块尾作业权重。追加作业 `j` 到块 `k`：

```
A'_k = A_k + a_j,   B'_k = B_k + b_j,   C'_k = max{C_k, A_k + a_j} + b_j,   L'_k = w_j
```

**ASP 版状态（两阶段装配 `DPm→1`，含 `m1` 台组件机 + 1 台装配机）**：

```
X_k = ( A_k^{(1)}, A_k^{(2)}, ..., A_k^{(m1)},  S_k,  C_k,  L_k )
      各组件机累计加工     装配累计   块尾装配完工  块尾权重

追加 j ∈ 块 k:
  A_k^{(i)}' = A_k^{(i)} + p_{i,j},      i = 1..m1
  S_k'       = S_k + p_{A,j}
  C_k'       = max{ C_k, max_{i≤m1} ( A_k^{(i)} + p_{i,j} ) } + p_{A,j}
  L_k'       = w_j
```

形式上与 TFWM 的 `C'_k = max{C_k, A_k + a_j} + b_j` 同构（把单一 `A_k` 换成逐机 `A_k^{(i)}` 的 max）。

**复杂度代价**：TFWM 为 `O(nK(K+1)! 2^{K-1} P^{3K-3})`；ASP 版状态维由每块 4 → `m1+3`，约为 `O(n K (K+1)! 2^{K-1} P^{K(m1+2)})`。结论：**只在 `m1=1`（原样）、`m1=2, K=2`（勉强）可行**；`m1≥3` 或 `K≥3` 直接爆炸。

**转移合法性**。TFWM 中作业 `j`（权重秩 `g_j`）只能放进块 `k ≤ g_j`；ASP 逐字沿用。

**枚举序**。TFWM Step 1 按 Johnson 规则给作业重编号，使每块内的作业子序列自动是 Johnson 序。ASP 版需要先定义一个**全局排序规则**（可取 `JbH_CB` 或 `DCA` 的归约序列），再按子序列枚举——这一步是块结构能否立住的前提（见 D）。

**DP 的替代方案（更推荐）**：若 D 路线（正则性）走不通，改用 **序列 DP + 关键路径 DAG**。MASP 的 `G(Π)` 已经是 DAG，最长路径即 makespan；把"权重 + max"引入需要维护每个作业的装配完工 `C_j`（DAG 上 `c_{i',π_k}` 已是递推量），状态可直接取"已定前缀 + 剩余权重统计"，绕开块结构。

---

### F. FPTAS（几何舍入）与 PTAS（权重比有界）—— 元技术，随 E 走

- **FPTAS（Alg. 3）**：`δ = 1+ε/(2n)`，`Δ(z)=⌊log_δ z⌋`，标签 `Y_k=(Δ(A_k),Δ(B_k),C_k,L_k)`，同标签元组互相淘汰。任何**伪多项式 DP** 都能这样挂 FPTAS，故属通用元技术；ASP 版只需把标签换成 `(Δ(A^{(1)}),...,Δ(A^{(m1)}),Δ(S),C,L)`。
- **PTAS（Alg. 4）**：权重舍入 `w'_j = w_min(1+ε/2)^{θ_j}` 使不同权重数 `K = O(1/ε)`，再套 FPTAS。**该方法与调度结构完全无关**，只要问题有 FPTAS 即可，ASP 可直接继承。
- **代价**：两者都要求先有 E（DP），因此若 E 因状态爆炸不可行，F 也就落空。这再次说明 **D（正则性/块结构）是整个技术链的瓶颈**。

---

### G. MILP 位置指派模型 (37)–(48) —— 直接可用，作为基线

**TFWM 模型**：`x_{j,k}`（作业 `j` 位于第 `k` 位）、位置完工 `C_{i,k}`、作业完工 `C_j`、big-M 挂接 (45)、加权目标 (46)。

**ASP 版改写**（`DPm→1`，位置指派 + 装配汇合）：

```
变量：x_{j,k} ∈ {0,1}（作业 j 在第 k 位）；C_{i,k}（组件机 i 在第 k 位的完工）；
      AC_k（装配机在第 k 位的完工）；C_j（作业 j 的交付完工）；Cw_max

指派：  Σ_k x_{j,k} = 1 ∀j；  Σ_j x_{j,k} = 1 ∀k
组件机：C_{i,k} = Σ_{l≤k} p_{i,π_l}  （展开为 Σ_j p_{i,j} x_{j,l} 之和）
装配机：AC_k ≥ C_{i,k} ∀i≤m1 ；  AC_k ≥ AC_{k-1} + Σ_j p_{A,j} x_{j,k}
挂接：  C_j ≥ AC_k − M(1−x_{j,k})  ∀j,k
目标：  Cw_max ≥ w_j C_j ∀j ；  min Cw_max
```

**优点**：装配阶段的"多组件汇合"用 `AC_k ≥ C_{i,k}` 直接表达；`C_j` 取 `AC_k` 即可保证加权对象是交付时刻。模型规模 `O(n²)` 变量，`m1` 增大只增约束不增变量。

**用途定位**：作为论文的**精确基线**（TFWM 论文中 MILP 与 DP 互为验证），并用于小规模实例的最优值标定。

---

### H. 四个启发式 —— 平移成本最低、见效最快的一层

| 启发式 | TFWM 规则 | ASP 版改写 | 评估复杂度 |
|---|---|---|---|
| LW | 按 `w_j` 降序，平手按 `a_j+b_j` 降序 | 按 `w_j` 降序，平手按**全机加工时间之和**降序 | `O(n log n)` |
| NEH | 按 `a+b` 降序插入，位置使 `C^w_max` 最小；平手按 `w` 降序 | 插入评估目标换成 `C^w_max`，其余不变 | `O(n³)` |
| **LW-NEH** | 按 `w_j` 降序插入，位置使 `C^w_max` 最小 | 逐字迁移 | `O(n³)` |
| WSPT | 按 `w_j/(a_j+b_j)` 降序 | 按 `w_j / (Σ_i p_{i,j})` 降序 | `O(n log n)` |

**两点增值**：

1. **与 ASP 加速过程的耦合点（值得做成一个独立贡献）**。MASP 的 speed-up 基于关键路径 DAG，把"评估插入后 makespan"从 `O(n²m)` 降到 `O(nm)`；但 `C^w_max = max_j w_j C_j` 需要**每个作业**的装配完工时间，makespan-only 的加速无法直接给出 max 里的那一项。可尝试：插入只改变后继作业的 `C_j`，DAG 上只需重算受影响的后继段，`max_j w_j C_j` 的增量更新有望做到 `O(nm)`。**加权版 speed-up** 是本工作区三篇论文的自然交汇点，也是最容易形成"新工具"的切口。
2. **负面结论的迁移价值**。TFWM 证明 WSPT 在 max 型加权目标下**最坏比无界**（Theorem 4.3，给出长作业 + 大量短作业的反例）。在 ASP 中需要重新构造反例（组件机汇合会进一步放大长作业的拖累），但结论方向大概率成立，可作为论文的一个"规则选择指南"。

---

### I. 2-近似界（Theorem 4.1 / 4.2）—— 需重推下界

TFWM 的 LW 与 LW-NEH 的 2-近似证明依赖下界 (50)：

```
LB = max{ max_j w_j Σ_{i≤j} a_i ,  max_j w_j Σ_{i≤j} b_i ,  max_j w_j (a_j+b_j) }
```

**ASP 版下界候选**：

```
LB1 = max_j w_j · ( 组件侧最早完工下界 + 装配时间 )
LB2 = max_j w_j · ( 装配机该位置最早可开工时刻下界 )
LB3 = max_j w_j · min_i { 该作业在该组件机上的完工 }
```

注意 ASP 的下界比两机流水车间"更松"（并行汇合意味着同时开工、较早完工），因此**近似比常数很可能劣于 2**，需诚实预期。TFWM 的证明框架（把 `C^w_max(π)` 拆成"机器侧累计 + 作业侧自身"两项，分别被 LB 的对应项控制）**框架可迁移，具体不等式必须重推**。

---

### J. 复杂性证明方法（Theorem 2.1 / 2.2）—— 高杠杆的一处迁移

**关键观察**：当第一阶段只有 `m1 = 1` 台组件机时，`DPm→1` **精确退化为两机流水车间**（TFWM 的 `F2||C^w_max`）。因此：

- TFWM 的 `binary NP-hard（K=2）` 与 `strongly NP-hard（K 任意）` 结论**自动继承**到 `m1=1` 的 ASP；
- 更强的一点：**`m1≥2` 时 ASP 结构更丰富，很可能给出更强的归约**（例如把 Partition 的"分隔作业"用组件机的并行性编码），这是可写进论文的独立定理；
- 反向也为分布式情形提供线索：DTSAFSP-MS 中"工厂分配"是额外的决策维度，把 TFWM 的块结构与权重跨工厂分配的交互（例如同一权重类作业被拆到不同工厂后，块尾定义被破坏）是一个清晰的研究问题。

---

### L. 实验协议 —— 直接复用

TFWM 的实验设计骨架完整可搬：

- 实例生成：`a_j,b_j ~ UD[1,p_max]`，`w_j ~ UD[1,w_max]`；精确算法组固定权重档（如 `{1,10}`、`{1,10,100}`）以控制 `K`；启发式组大规模，基准取下界；
- 指标：相对 gap（式 51）`(z_A − z_base)/z_base × 100%`；
- 双基准：小规模以 MILP 最优为基准、大规模以 LB 为基准；
- 实现：Python + Gurobi 单线程、单实例时限 600 s、每配置 20 个独立实例。

**ASP 侧需要新增**：ASP 实例生成器（含 `m1, m2` 维度参数）、ASP 版下界、ASP 版 speed-up 版本的插入评估实现。

---

## 3. 明确**不可**迁移 / 需另起炉灶的部分

TFWM 第 6 节已经自己指出两条边界，且都与 ASP 高度相关：

1. **释放时间（release times）**：TFWM 明确"释放时间会破坏连续块结构并引入机器空闲，静态优先级规则失效"。ASP 现有文献里 `Komaki & Kayvanfar (2015)` 正是"带释放时间的两阶段 ASP"。**结论：带释放时间的加权 ASP 属于全新战场，不能指望 TFWM 的结构性质。**
2. **机器数 `m≥3`**：TFWM 明确块结构在 `m≥3` 失效。ASP 的 `m1≥2` 或 `m2≥2` 都落在这个警告区间——**这正是 D 项风险的独立佐证**。
3. **序列相关设置时间（DTSAFSP-MS 的 SDST）**：块内重排会改变设置时间总量，TFWM 的引理 3.1 完全失效；分布式分配还额外引入"作业换厂"维度。这条线要么绕开（不研究 SDST），要么单独设计论证。
4. **单机器 `P||C^w_max` 的 LW 规则**（TFWM 用来做下界与证明）：ASP 中不存在单一"总加工时间"意义上的单机归约，需要用组件机 + 装配机的联合下界替代。

---

## 4. 建议的研究路线（三选一，按性价比排序）

### 路线 1（推荐）：`DPm→1||C^w_max` 的结构 + 精确算法 + 加速启发式

- **目标**：两阶段装配车间，加权 makespan，`m1≥2`，单一装配机。
- **理论**：先拿下"存在最优正则调度"的**弱化版**（块内按 ASP 版支配规则重排不劣），或明确证明该性质在 `m1≥2` 失效并给出反例（否证本身也是贡献）；然后做 `m1=2, K=2` 的小规模 DP + MILP 互验。
- **算法**：LW / LW-NEH / WSPT 平移 + **加权版 speed-up 过程**（把 MASP 的 DAG 加速扩展到 `max_j w_j C_j`）。
- **实验**：沿用 TFWM 的 gap 协议 + MASP 的实例生成器与基线算法（DCA、NEHS、FTF）。
- **增量**：目标函数在 ASP 中首次引入（空白），结构定理 + 工具 + 完整实验闭环。

### 路线 2：MASP（`DPm→Fm||C^w_max`）的多级扩展

- 难点：`m2≥2` 时块结构几乎肯定失效，路线 1 的理论内核不可直接复用。
- 定位：**放弃精确 DP，转向"结构洞察 + 元启发式 + MILP 基线"**，把 TFWM 的启发式族与 MASP 的 `JbH_CB/DCA/NEHS/FTF` 组合（加权优先级 + 关键路径评估），并把 TFWM 的 WSPT 无界比率、LW/LW-NEH 近似界作为规则选择的理论依据。
- 风险：理论厚度不足，论文更偏算法工程。

### 路线 3：分布式加权 ASP（`(DPm→1)→0` + `C^w_max`）

- 难点：工厂分配 + 权重块结构两重交互；目标 `max` 的归属要跨工厂定义（全局最差订单 vs 厂内最差订单）。
- 亮点：与 DTSAFSP-MS 的 MIG 算法直接对接，且"跨工厂块边界"的矛盾本身就是有意思的理论点。
- 风险：工程量大，理论点可能散。

---

## 5. 可直接复用的清单（写作时的落点）

| TFWM 位置 | 在 ASP 论文中的落点 |
|---|---|
| §1.1 置换化归约 | **删除**（ASP 已自带单序列结构） |
| §1.1 式 (1) | 替换为 MASP Eq. (1)–(4)（组件机并行 + 装配流水递推） |
| §1.1 式 (2) | 替换为 `C^w_max = max_j w_j C_{m1+m2,π(j)}` |
| Def. 3.1 块划分 | **逐字保留**（换 `π`→`Π`、`C`→装配链末机完工） |
| Def. 3.2 正则调度 | 需 ASP 版替换规则（研究核心，见 D） |
| Lemma 3.1 / 3.2 | 需重新证明；`m1=1` 时逐字成立 |
| 式 (14) | **逐字保留**，改为装配链完工 |
| 式 (18)(19) 递归 | 需 ASP 版（块级递推 + 装配汇合） |
| Alg. 2（DP） | 状态扩为 `m1+3` 维/块（见 E），可行性受限 |
| Lemma 3.3 支配淘汰 | 需按 ASP 状态重推 |
| Alg. 3（FPTAS 几何舍入） | 标签改为 `m1+3` 维，元技术复用 |
| Alg. 4（PTAS 权重比） | **逐字复用**（结构无关） |
| 式 (37)–(48)（MILP） | 加装配汇合约束（见 G） |
| Alg. 5–8（LW/NEH/LW-NEH/WSPT） | 改写评估函数（见 H） |
| 式 (50)（下界） | 需 ASP 版重构（见 I） |
| Thm 4.1 / 4.2（2-近似） | 框架迁移、不等式重推，常数可能劣于 2 |
| Thm 4.3（WSPT 无界） | 需在 ASP 重新构造反例 |
| Thm 2.1 / 2.2（NP-hard） | `m1=1` 自动继承；`m1≥2` 需新归约（见 J） |
| 式 (51)（gap 指标）+ §5 实验协议 | **逐字复用**（见 L） |
| §6 未来方向 | 直接作为本工作的"研究动机"引用 |

---

## 6. 参考文献（工作区 + 本次检索）

- Chen, R.-X., Liu, B., Li, S.-S., Li, X.-H., Yuan, J.-L. — *Minimizing the weighted makespan in a two-machine flow shop*（工作区 `TFWM.pdf`）
- Fernandez-Viagas, V., Talens, C., Framinan, J. M. (2022) — Assembly flowshop scheduling problem: speed-up procedure and computational evaluation. EJOR 299:869–882（工作区 `多阶段FS.pdf`，DP`m→Fm`）
- Pourhejazy, P., Cheng, C.-Y., Ying, K.-C., Nam, N. H. (2023) — Meta-Lamarckian-based iterated greedy for optimizing distributed two-stage assembly flowshops with mixed setups. AOR 322:125–146（工作区 `分布式.pdf`）
- Potts, C. N., Sevast'janov, V. A., Strusevich, V. S., Van Wassenhove, S. M., Zwaneveld, C. D. (1995) — A branch and bound algorithm for the two-stage assembly flowshop scheduling problem. COR 20(2):205–221
- Lee, K.-M., Lim, T., Park, S. (1993) — A branch and bound algorithm for two-stage assembly flowshop scheduling. JORS 44(3):271–280
- Sun, K., Morizawa, K., Nagasawa, K. (2003) — A heuristic for the two-stage assembly flowshop scheduling problems. JORS 44(4):359–367
- Hariri, R., Potts, C. N. (1997) — A branch and bound algorithm for the two-stage assembly flowshop scheduling problem. ORQ 18(4):631–645
- Fernandez-Viagas, V., Framinan, J. M. (2017) — Reduction of permutation flowshop problems to single machine problems using machine dominance relations. COR 77:96–110
- Al-Anzi, F. S., Allahverdi, A. (2009) — Heuristics for a two-stage assembly flowshop with bicriteria of maximum lateness and makespan. COR 36(9):2682–2689
- Xiong, F., Xing, J. (2014) — Multi-objective assembly scheduling problem with weighted objectives. IJPR 24(9)（分布式装配，max/mean 完工时间）
- Tozkapan, N., Özgür, E. L., Korkmaz, M. (2003) — Assembly scheduling problem with total weighted flowtime. IJPR 15(3)（两阶段装配）
