import os
import time
import multiprocessing
from fractions import Fraction

import fptas1
from dp1 import gen_instance, solve_dp1


#   n ∈ {40, 60, 80, 100, 120}
#   p_j ~ U{1, p_max}, p_max ∈ {100, 200}
#   w_j ~ U{1, 50}
#   r_j ~ U{1, r_max}, r_max = n * w_max * p_max / 10
#   eps ∈ {0.2, 0.5, 1.0}
N_LIST = [40, 60, 80, 100, 120]
P_MAX_LIST = [100, 200]
W_MAX = 150
EPS_LIST = [0.2, 0.5, 1.0]

# 每组（eps, n, p_max）重复运行次数；每组使用由该组设置决定的 20 个不同随机种子。
RUNS = 20
DP1_TIME_LIMIT = 120.0

def make_log_path():
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "试验记录")
    os.makedirs(log_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join(log_dir, f"ex1_log_{stamp}.txt")


def group_seed(n, p_max, w_max, eps, run):
    # 种子与组设置 (n, p_max, w_max, eps) 绑定，run=0..RUNS-1 保证每次不同
    eps_code = int(round(eps * 10))
    base = ((n * 1000 + p_max) * 100 + w_max) * 100 + eps_code
    return base * 100 + run


def _dp1_worker(jobs, m, q):
    t0 = time.time()
    z, _ = solve_dp1(jobs, m)
    q.put((z, time.time() - t0))


def run_dp1_limited(jobs, m, limit):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_dp1_worker, args=(jobs, m, q))
    p.start()
    p.join(limit)
    if p.is_alive():
        p.terminate()
        p.join()
        return None, None
    z, elapsed = q.get()
    return z, elapsed


def avg(values):
    return sum(values) / len(values) if values else None


def fmt(value, digits=4):
    return "-" if value is None else f"{value:.{digits}f}"


def main():
    base = dict(fptas1.CONFIG)
    base["m"] = 2

    log_path = make_log_path()
    logf = open(log_path, "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    try:
        log(f"日志文件: {log_path}")
        log(f"DP1 vs FPTAS1, JOCO Group2: w_max={W_MAX}, "
            f"n={N_LIST}, p_max={P_MAX_LIST}, eps={EPS_LIST}, "
            f"runs={RUNS}, DP1 limit={DP1_TIME_LIMIT}s")

        for eps in EPS_LIST:
            log(f"\n==================== eps = {eps} ====================")
            for n in N_LIST:
                for p_max in P_MAX_LIST:
                    log(f"\n----- group: eps={eps}, n={n}, p_max={p_max}, "
                        f"w_max={W_MAX}, runs={RUNS} -----")
                    records = []

                    for run in range(RUNS):
                        seed = group_seed(n, p_max, W_MAX, eps, run)
                        cfg = dict(base)
                        cfg.update(n=n, p_max=p_max, w_max=W_MAX, seed=seed)
                        cfg["e_max"] = int(n * W_MAX * p_max / 10)
                        jobs, m = gen_instance(cfg)

                        # ---- FPTAS 记录：Zbar1, 总耗时 ----
                        t0 = time.time()
                        ZH1 = fptas1.solve_H1(jobs, m)
                        ZLB = Fraction(ZH1, n)
                        ZUB = Fraction(ZH1)
                        ZLB2, ZUB2 = fptas1.shrink_bounds(jobs, m, ZLB, ZUB)
                        z_fp, _, _ = fptas1.solve_dp_eps(jobs, m, ZLB2, ZUB2, eps)
                        t_fp = time.time() - t0
                        fptas_rec = {"Zbar1": z_fp, "time": t_fp}

                        # ---- DP1 记录：Z1*, 耗时，或 TIMEOUT ----
                        z_dp, t_dp = run_dp1_limited(jobs, m, DP1_TIME_LIMIT)
                        if z_dp is None:
                            dp_rec = {"Z1": None, "time": None, "timeout": True}
                        else:
                            dp_rec = {"Z1": z_dp, "time": t_dp, "timeout": False}

                        record = {
                            "eps": eps,
                            "n": n,
                            "p_max": p_max,
                            "seed": seed,
                            "FPTAS": fptas_rec,
                            "DP1": dp_rec,
                        }

                        # ---- 用记录中的 Zbar1 和 Z1* 计算比值 ----
                        if dp_rec["Z1"]:
                            record["ratio"] = fptas_rec["Zbar1"] / dp_rec["Z1"]
                            ratio_str = f"{record['ratio']:.6f}"
                        else:
                            record["ratio"] = None
                            ratio_str = "-"
                        records.append(record)

                        # 一行为一个实例
                        if z_dp is None:
                            dp_str = f"DP1=TIMEOUT(>{DP1_TIME_LIMIT:.0f}s)"
                        else:
                            dp_str = f"DP1_Z1*={z_dp} DP1_t={t_dp:.6f}s"
                        log(f"[run {run + 1:>2}/{RUNS}] seed={seed:>12} | "
                            f"FPTAS_Zbar1={z_fp} FPTAS_t={t_fp:.6f}s | "
                            f"{dp_str} | ratio={ratio_str}")

                    dp_times = [r["DP1"]["time"] for r in records
                                if r["DP1"]["time"] is not None]
                    fp_times = [r["FPTAS"]["time"] for r in records]
                    ratios = [r["ratio"] for r in records
                              if r["ratio"] is not None]

                    log(f"[avg/max] eps={eps} n={n} p_max={p_max} "
                        f"DP1_ok={len(dp_times)}/{RUNS} "
                        f"DP1_avg_t={fmt(avg(dp_times), 6)} "
                        f"DP1_max_t={fmt(max(dp_times) if dp_times else None, 6)} "
                        f"FPTAS_avg_t={fmt(avg(fp_times), 6)} "
                        f"FPTAS_max_t={fmt(max(fp_times) if fp_times else None, 6)} "
                        f"ratio_avg={fmt(avg(ratios), 6)} "
                        f"ratio_max={fmt(max(ratios) if ratios else None, 6)}")
    finally:
        logf.close()


if __name__ == "__main__":
    main()
