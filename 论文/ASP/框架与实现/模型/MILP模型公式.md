# MILP 模型公式：DPm → F2 | prmu | C^w_max

> **问题**：预装配阶段为 $m$ 台**专用机**（dedicated parallel machines，$DPm$），装配阶段为两机流水车间（A1 → A2，置换），
> 目标 $\max_j w_j C_j$。

## 1. 问题设定与记号

### 1.1 集合与参数

| 符号 | 含义 |
|---|---|
| $J = \{1,\dots,n\}$ | 作业集合，作业 $j$ |
| $M = \{1,\dots,m\}$ | 专用机集合，机器 $r$ |
| $K = \{1,\dots,n\}$ | 装配序列的位置集合，位置 $k$ |
| $p_{jr} \ge 0$ | 作业 $j$ 的第 $r$ 道组件在专用机 $M_r$ 上的加工时间 |
| $a_j,\ b_j \ge 0$ | 作业 $j$ 在装配机 A1、A2 上的加工时间 |
| $w_j > 0$ | 作业 $j$ 的权重 |
| $S_j$ | 权重最大的 $j$ 个作业组成的集合 |

每个作业恰有 $m$ 道组件（一道一台机），第 $r$ 道组件**固定在专用机 $M_r$ 上加工**，不存在分配决策；$p_{jr}$ 随 $j,r$ 变化。

于是 $S_j=\{1,\dots,j\}$，且 $S_j$ 中的最小权重就是 $w_j$。
**约定**：作业按权重降序重新编号，使 $w_1 \ge w_2 \ge \dots \ge w_n$（权重相同的作业任意排序）。

### 1.2 决策与派生量

| 符号 | 含义 |
|---|---|
| $\Pi = (\pi_1,\dots,\pi_n)$ | 装配序列（$\pi$ 为 $J$ 的一个排列），**本模型唯一的决策变量** |
| $E_{r,k}$ | 专用机 $M_r$ 加工到位置 $k$ 时的**累计负载**（$E_{r,0} = 0$） |
| $R_j$ | 作业 $j$ 的**组件完工时刻**（进入 A1 的释放时刻），$R_j = \max_{r\in M} E_{r,k(j)}$ |
| $C^{A1}_j$、$C_j$ | 作业 $j$ 在 A1、A2 上的完工时刻；$C_j$ 即**交付时刻** |
| $C^{w}_{max}$ | 目标函数 $\max_j w_j C_j$ |

### 1.3 结构性前提

**P1（置换）**：存在最优解使 A1 与 A2 采用同一顺序 $\Pi$。

**P2′（预装配同序 + 同工件同位）**：存在最优解使 (a) 所有预装配机按 $\Pi$ 的相对顺序加工各自承担的工序；
(b) 同一作业的全部组件在 $\Pi$ 中位于**同一位置**。
$DPm$ 下 (b) 自动成立：每个作业对每台机恰有一道组件，位置由 $\Pi$ 唯一确定；
给定 $\Pi$，机 $M_r$ 在第 $k$ 位加工作业 $\pi_k$ 的第 $r$ 道组件。

---

## 2. MILP 模型

### 2.1 决策变量与常量

决策变量只有一组：$x_{jk} = 1$ 表示作业 $j$ 位于装配序列第 $k$ 位，否则为 0。
再引入连续量 $E_{r,k}$（$M_r$ 加工到位置 $k$ 的累计负载）、$R_k$（位置 $k$ 上作业的组件汇合完工时刻）、
$C^{A1}_k$ 与 $C_k$（A1、A2 加工到位置 $k$ 的完工时刻）、$C_j$（作业 $j$ 的交付完工时刻）、$C^{w}_{max}$（目标函数值）。

大 M 常量：

$$
M = \sum_{j \in J}\Big( \sum_{r=1}^{m} p_{jr} + a_j + b_j \Big) \tag{1}
$$

### 2.2 模型

$$
\begin{align}
& \text{min}\quad C^{w}_{max} && (2)\\[10pt]
& \text{s.t.}\quad \sum_{j \in J} x_{jk} = 1, \qquad k = 1,\dots,n && (3)\\[10pt]
& \qquad \sum_{k=1}^{n} x_{jk} = 1, \qquad j \in J && (4)\\[10pt]
& \qquad E_{r,k} = E_{r,k-1} + \sum_{j \in J} p_{jr}\, x_{jk}, \qquad r \in M,\ k = 1,\dots,n && (5)\\[10pt]
& \qquad R_k \ge E_{r,k}, \qquad r \in M,\ k = 1,\dots,n && (6)\\[10pt]
& \qquad C^{A1}_k \ge R_k + \sum_{j \in J} a_j\, x_{jk}, \qquad k = 1,\dots,n && (7)\\[10pt]
& \qquad C^{A1}_k \ge C^{A1}_{k-1} + \sum_{j \in J} a_j\, x_{jk}, \qquad k = 2,\dots,n && (8)\\[10pt]
& \qquad C_k \ge C^{A1}_k + \sum_{j \in J} b_j\, x_{jk}, \qquad k = 1,\dots,n && (9)\\[10pt]
& \qquad C_k \ge C_{k-1} + \sum_{j \in J} b_j\, x_{jk}, \qquad k = 2,\dots,n && (10)\\[10pt]
& \qquad C_j \ge C_k - M\big(1 - x_{jk}\big), \qquad j \in J,\ k = 1,\dots,n && (11)\\[10pt]
& \qquad C^{w}_{max} \ge w_j\, C_j, \qquad j \in J && (12)\\[10pt]
& \qquad x_{jk} \in \{0,1\},\quad E_{r,k},\; R_k,\; C^{A1}_k,\; C_k,\; C_j,\; C^{w}_{max} \ge 0 && (13)
\end{align}
$$

$X_j$ 是**精确**的：机器 $M_r$ 必须加工 $S_j$ 中每个作业的第 $r$ 道组件，总负载 $\sum_{l\in S_j}p_{lr}$，与装配顺序无关。

### 2.3 约束说明

**排列层 (3)–(4)。** 每个位置恰放一个作业、每个作业恰占一个位置，即 $\Pi$ 的完整写法。

**预装配层 (5)–(6)。** (5) 给出专用机 $M_r$ 加工到位置 $k$ 的累计负载：位置 $k$ 上恰有一个作业（由 (3)），
加到 $M_r$ 上的正是该作业的第 $r$ 道组件 $p_{jr}$。由 P2′(a)，所有专用机与装配序列同序，累计量可按位置累加。
(6) 把位置 $k$ 上作业的组件完工挂到每一台专用机上；最小化驱动下取等，于是 $R_k = \max_{r\in M} E_{r,k}$，
即"组件齐套"时刻（汇合语义）。每台机在每个位置恰有一道组件，故 (6) 无条件成立，不需要指示变量或大 M。

**装配层 (7)–(10)。** (7) 表示位置 $k$ 上的作业在全部组件齐套后才能进入 A1；(8) 表示 A1 上的加工须等待前一位置的作业加工完毕。
二者取大者再加本作业在 A1 上的加工时间 $a_j$，即该作业在 A1 上的完工；(9) 与 (10) 同理给出 A2 上的递推。
这四条中的 $+a_j$、$+b_j$ 不可省略：加工时间加在 $\max$ 之外，遗漏会使 MILP 求出小于真实最优值的目标。

**挂接与目标 (11)–(12)。** (11) 用大 M 把位置完工 $C_k$ 传递给作业完工 $C_j$：$x_{jk}=1$ 时要求 $C_j\ge C_k$，
$x_{jk}=0$ 时该约束不起作用，因为 $C_k-M\le0$ 而 $C_j\ge0$。
(12) 对每个作业施加 $C^{w}_{max}\ge w_jC_j$，故最小化 $C^{w}_{max}$ 即得目标 $\max_j w_jC_j$ 的最优值。

**变量域 (13)。** $x$ 取二元值，全部完工时刻非负。

### 2.4 大 M 的取值与紧性

**紧性证明**：A2 顺序处理全部作业，故末件 A2 完工不超过 $\sum_j b_j$ 加 A1 末件完工；
A1 顺序处理，故 A1 末件完工不超过 $\sum_j a_j$ 加首个作业的组件完工；首个组件完工不超过 $\sum_j\sum_r p_{jr}$。
三式相加得 $C_{max}\le M$，故 (11) 在 $x_{jk}=0$ 时以 $M$ 即可松弛到位。

---

## 3. 有效不等式（割平面）

$$
\begin{align}
& C^{w}_{max} \ge w_j\big( m_j + a_j + b_j \big) && \forall j \in J && (14)\\[6pt]
& C_j \ge m_j + a_j + b_j && \forall j \in J && (15)\\[6pt]
& C^{w}_{max} \ge LB && (16)
\end{align}
$$

其中 $m_j = \max_{r=1}^{m} p_{jr}$ 是作业 $j$ 的组件完工下界：$m$ 道组件由 $m$ 台专用机**并行**加工，
组件齐套不早于最慢的那一道，故取各组件时间之**最大**者而非求和。

$LB$ 取权重层级下界的最大值。记 $S_j$ 为权重最大的 $j$ 个作业组成的集合（见 §1.1 的降序编号约定），其最小权重即 $w_j$；记 $X_j:=\max_{r\in M}\sum_{l\in S_j}p_{l,r}$ 为 $S_j$ 的组件在专用机上的 makespan（精确值）。则

$$
\begin{align}
LB_{\mathrm{job}} &= \max_{j} w_j\big( \max_r p_{jr} + a_j + b_j \big) && (17)\\[6pt]
LB_{A1} &= \max_j w_j\Big( \sum_{l\in S_j} a_l + \min_{l\in S_j} b_l \Big) && (18)\\[6pt]
LB_{A2} &= \max_j w_j \sum_{l\in S_j} b_l && (19)\\[6pt]
LB_{S1} &= \max_j w_j\Big( X_j + \min_{l\in S_j}(a_l+b_l) \Big) && (20)
\end{align}
$$

$X_j$ 是**精确**的：机器 $M_r$ 必须加工 $S_j$ 中每个作业的第 $r$ 道组件，总负载 $\sum_{l\in S_j}p_{lr}$，与装配顺序无关。

**(14)** 把同一信息挂到目标变量上；**(15)** 直接压低作业完工变量 $C_j$；**(16)** 是常数割，把目标变量下界抬到 $LB$。

下界族的四个分量 (17)–(20) 分别对应下界分析的四个槽位：逐作业界、(A1 负载 + A2 汇合)、(A2 负载)、(组件完工 + 装配汇合)；各分量的推导与合法性证明见《下界分析.md》。

### (21) 冗余说明

$$
C^{w}_{max} \ge w_j\big( C_k - M(1 - x_{jk}) \big), \qquad \forall j \in J,\ k \in K \tag{21}
$$

该式可由 (11) 直接推出，在 MILP 中冗余；不随之加入模型。

---

## 4. 非置换变体（放松 P1）

保留 P2′，仅放开 A1 与 A2 的同序要求。该模型是 §2 模型的**放松**，最优值 $\le$ 置换模型最优值。

### 4.1 变量

| 符号 | 域 | 含义 |
|---|---|---|
| $x_{jk},\ u_{jk},\ v_{jk}$ | $\{0,1\}$ | 作业 $j$ 在预装配 / A1 / A2 的第 $k$ 位（三者的位次可不同） |
| $E_{r,k}$ | $\ge 0$ | 专用机 $M_r$ 到预装配位置 $k$ 的累计负载 |
| $R_k,\ R_j$ | $\ge 0$ | 预装配位置 $k$ / 作业 $j$ 的组件完工 |
| $C^{A1}_k,\ C^{A1}_j$ | $\ge 0$ | A1 位置 $k$ / 作业 $j$ 的完工 |
| $C_k,\ C_j$ | $\ge 0$ | A2 位置 $k$ / 作业 $j$ 的完工（$C_j$ 即交付） |
| $C^{w}_{max}$ | $\ge 0$ | 目标 |

### 4.2 约束

$$
\begin{align}
& \sum_{k \in K} x_{jk} = 1,\quad \sum_{j \in J} x_{jk} = 1, \qquad j \in J,\ k \in K && (22)\\[6pt]
& \sum_{k \in K} u_{jk} = 1,\quad \sum_{j \in J} u_{jk} = 1, \qquad j \in J,\ k \in K && (23)\\[6pt]
& \sum_{k \in K} v_{jk} = 1,\quad \sum_{j \in J} v_{jk} = 1, \qquad j \in J,\ k \in K && (24)\\[6pt]
& E_{r,k} = E_{r,k-1} + \sum_{j \in J} p_{jr}\, x_{jk}, \qquad r \in M,\ k \in K && (25)\\[6pt]
& R_k \ge E_{r,k}, \qquad r \in M,\ k \in K && (26)\\[6pt]
& R_j \ge R_k - M\big(1 - x_{jk}\big), \qquad j \in J,\ k \in K && (27)\\[6pt]
& C^{A1}_j \ge C^{A1}_k - M\big(1 - u_{jk}\big), \qquad j \in J,\ k \in K && (28)\\[6pt]
& C^{A1}_k \ge R_j + a_j - M\big(1 - u_{jk}\big), \qquad j \in J,\ k \in K && (29)\\[6pt]
& C^{A1}_k \ge C^{A1}_{k-1} + \sum_{j \in J} a_j u_{jk}, \qquad k \in K && (30)\\[6pt]
& C_k \ge C^{A1}_j + b_j - M\big(1 - v_{jk}\big), \qquad j \in J,\ k \in K && (31)\\[6pt]
& C_k \ge C_{k-1} + \sum_{j \in J} b_j v_{jk}, \qquad k \in K && (32)\\[6pt]
& C_j \ge C_k - M\big(1 - v_{jk}\big), \qquad j \in J,\ k \in K && (33)\\[6pt]
& C^{w}_{max} \ge w_j C_j, \qquad j \in J && (34)
\end{align}
$$

**变量语义的注意事项**：$C^{A1}_j$ 表示**作业** $j$ 在 A1 上的完工（只保留 (24) 的单向约束，取最小值时等于其所在位置的 $C^{A1}$）；
"位置 $k$ 的 A1 完工"由 (25) 表达。**不可同时写 $C^{A1}_j\ge C^{A1}_k$ 与 $C^{A1}_k\ge C^{A1}_j+a_j$**，
否则 $u_{jk}=1$ 时形成 $0\ge a_j$ 的矛盾，模型不可行。