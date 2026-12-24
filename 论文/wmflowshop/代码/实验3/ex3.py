import time
import multiprocessing

import 代码.实验3.fptas3 as fptas3
from 代码.实验3.dp3 import gen_instance, solve_dp3


# 与实验1一致的实验网格：
#   n ∈ {40, 60, 80, 100, 120}
#   p_j ~ U{1, p_max}, p_max ∈ {100, 200}
#   w_j ~ U{1, 50}
#   e_j ~ U{1, e_max}, e_max = n * w_max * p_max / 10
#   V = n * w_max * p_max / 10（P3 的总拒绝成本预算）
#   eps ∈ {0.2, 0.5, 1.0}
N_LIST = [40, 60, 80, 100, 120]
P_MAX_LIST = [100, 200]
W_MAX = 50
EPS_LIST = [0.2, 0.5, 1.0]
SEEDS = [1111]
DP3_TIME_LIMIT = 120.0


def _dp3_worker(jobs, m, V, q):
    t0 = time.time()
    z, _ = solve_dp3(jobs, m, V)
    q.put((z, time.time() - t0))


def run_dp3_limited(jobs, m, V, limit):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_dp3_worker, args=(jobs, m, V, q))
    p.start()
    p.join(limit)
    if p.is_alive():
        p.terminate()
        p.join()
        return None, None
    z, elapsed = q.get()
    return z, elapsed


def main():
    base = dict(fptas3.CONFIG)
    base["m"] = 2

    print(f"DP3 vs FPTAS3: w_max={W_MAX}, n={N_LIST}, p_max={P_MAX_LIST}, "
          f"eps={EPS_LIST}, seed={SEEDS}, DP3 limit={DP3_TIME_LIMIT}s")
    header = f"{'n':>4} {'pmax':>5} {'V':>12} {'DP3_Z':>10} {'DP3_t(s)':>10}"
    for eps in EPS_LIST:
        header += f" {'FP_e'+str(eps)+'_Z':>12} {'ratio':>8} {'FP_t(s)':>10}"
    print(header)

    for n in N_LIST:
        for p_max in P_MAX_LIST:
            for seed in SEEDS:
                cfg = dict(base)
                cfg.update(n=n, p_max=p_max, w_max=W_MAX, seed=seed)
                cfg["e_max"] = int(n * W_MAX * p_max / 10)
                cfg["V"] = int(n * W_MAX * p_max / 10)
                jobs, m = gen_instance(cfg)
                V = cfg["V"]

                fp_results = []
                t_pre = 0.0
                for eps in EPS_LIST:
                    t0 = time.time()
                    z_fp, _, _ = fptas3.solve_dp_eps3(jobs, m, V, eps)
                    fp_results.append((z_fp, time.time() - t0))

                z_dp, t_dp = run_dp3_limited(jobs, m, V, DP3_TIME_LIMIT)
                dp_z_str = str(z_dp) if z_dp is not None else "-"
                dp_t_str = f"{t_dp:.3f}" if t_dp is not None else "-"
                line = f"{n:>4} {p_max:>5} {V:>12} {dp_z_str:>10} {dp_t_str:>10}"
                for z_fp, t_fp in fp_results:
                    if z_dp is not None and z_dp:
                        ratio = f"{z_fp / z_dp:.4f}"
                    else:
                        ratio = "-"
                    line += f" {z_fp:>12} {ratio:>8} {t_fp:>10.4f}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
