import time
import multiprocessing
from fractions import Fraction

import 代码.实验2.fptas2 as fptas2
from 代码.实验2.dp2 import gen_instance, solve_dp2


# 与实验1一致的实验网格：
#   n ∈ {40, 60, 80, 100, 120}
#   p_j ~ U{1, p_max}, p_max ∈ {100, 200}
#   w_j ~ U{1, 50}
#   e_j ~ U{1, e_max}, e_max = n * w_max * p_max / 10
#   U = w_max * p_max * (n + m) / 10（P2 的最大加权完工时间上界）
#   eps ∈ {0.2, 0.5, 1.0}
N_LIST = [40, 60, 80, 100, 120]
P_MAX_LIST = [100, 200]
W_MAX = 50
EPS_LIST = [0.2, 0.5, 1.0]
SEEDS = [1111]
DP2_TIME_LIMIT = 120.0


def _dp2_worker(jobs, m, U, q):
    t0 = time.time()
    z, _ = solve_dp2(jobs, m, U)
    q.put((z, time.time() - t0))


def run_dp2_limited(jobs, m, U, limit):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_dp2_worker, args=(jobs, m, U, q))
    p.start()
    p.join(limit)
    if p.is_alive():
        p.terminate()
        p.join()
        return None, None
    z, elapsed = q.get()
    return z, elapsed


def main():
    base = dict(fptas2.CONFIG)
    base["m"] = 2

    print(f"DP2 vs FPTAS2: w_max={W_MAX}, n={N_LIST}, p_max={P_MAX_LIST}, "
          f"eps={EPS_LIST}, seed={SEEDS}, DP2 limit={DP2_TIME_LIMIT}s")
    header = f"{'n':>4} {'pmax':>5} {'U':>10} {'DP2_Z':>10} {'DP2_t(s)':>10}"
    for eps in EPS_LIST:
        header += f" {'FP_e'+str(eps)+'_Z':>12} {'ratio':>8} {'FP_t(s)':>10}"
    print(header)

    for n in N_LIST:
        for p_max in P_MAX_LIST:
            for seed in SEEDS:
                cfg = dict(base)
                cfg.update(n=n, p_max=p_max, w_max=W_MAX, seed=seed)
                cfg["e_max"] = int(n * W_MAX * p_max / 10)
                cfg["U"] = int(W_MAX * p_max * (n + cfg["m"]) / 10)
                jobs, m = gen_instance(cfg)
                U = cfg["U"]

                t0 = time.time()
                Z_AUX = fptas2.solve_aux(jobs, m, U)
                if Z_AUX == 0:
                    fp_results = [(0, time.time() - t0) for _ in EPS_LIST]
                else:
                    ZLB = Fraction(Z_AUX)
                    ZUB = Fraction(n * Z_AUX)
                    ZLB2, ZUB2 = fptas2.shrink_bounds(jobs, m, U, ZLB, ZUB)
                    t_pre = time.time() - t0
                    fp_results = []
                    for eps in EPS_LIST:
                        t0 = time.time()
                        z_fp, _, _ = fptas2.solve_dp_eps2(jobs, m, U, ZLB2, ZUB2, eps)
                        fp_results.append((z_fp, time.time() - t0 + t_pre))

                z_dp, t_dp = run_dp2_limited(jobs, m, U, DP2_TIME_LIMIT)
                dp_z_str = str(z_dp) if z_dp is not None else "-"
                dp_t_str = f"{t_dp:.3f}" if t_dp is not None else "-"
                line = f"{n:>4} {p_max:>5} {U:>10} {dp_z_str:>10} {dp_t_str:>10}"
                for z_fp, t_fp in fp_results:
                    if z_dp is not None and z_dp:
                        ratio = f"{z_fp / z_dp:.4f}"
                    else:
                        ratio = "-"
                    line += f" {z_fp:>12} {ratio:>8} {t_fp:>10.4f}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
