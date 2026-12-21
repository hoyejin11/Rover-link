"""
단일 로버 기준선 — "왜 두 대를 묶는가"에 숫자로 답하기 위한 비교.

쌍과 똑같은 로버 한 대(몸통 12×10×4 cm, 바퀴 4개, 같은 기어·지령·마찰·대당 Π)를 똑같은 지형(seed·RMS 경사·λ0 동일)에서
같은 시간 T 만큼 전진시킨다.  링크도, 바꿀 C 도 없다.  바퀴 지령은 쌍과 같은 상시 최대 토크라 학습할 것이 없다.
출발점은 쌍의 앞 로버(A) 자리 -C0/2 → 앞 로버가 보는 지형 구간과 같다.  쌍 쪽은 eval CSV 의 rl_front(앞 로버 기준)와 비교.
(best_fixed/oracle 은 COM 기준이지만 C 가 고정이면 COM 거리 = 각 로버 거리라 그대로 비교해도 된다.)

    python single_rover.py --terrain fbm   --seeds 7000:7050 --C0 32
    python single_rover.py --terrain fbm2d --seeds 3000:3050 --C0 32
    python single_rover.py --terrain fbm2d --seeds 3000:3050 --C0 32 --steer 3        # 방향 유지 제어를 붙인 공정한 판
    python single_rover.py --terrain fbm2d --seeds 3000:3050 --C0 32 --T 60 --steer 3
    (--compare 를 생략해도 results/eval_ppo_stall4_best_<terrain>_<lo>-<hi>_C0<C0>.csv 가 있으면 자동으로 짝 비교)

끝나는 조건 (single_sim.py): flipped 기울기>60° / off_course |y|>0.5 m (좌우 요철에서 요가 틀어져 코스 이탈; 지형 폭 ±0.6 m) /
    edge 지형 끝 / time.  '걸린 채 끝남' = time 으로 끝났는데 마지막 3 s 이상 전진 없음 (한 대는 빠져나올 수단이 없다).

--steer K : 요각을 0 으로(중심선 복귀 포함) 되돌리는 P 제어를 좌우 바퀴 토크 차로 건다.  쌍은 조향 없이도 직진하므로
    K=0 (조향 없음) 이 '같은 지령' 비교이고, K>0 이 '현실적인 한 대' 비교다.  둘 다 보고하는 것을 권한다.

출력  results/single_<terrain>_rms<..>_<lo>-<hi>_C0<..>[_steer<K>][_T<T>].csv
      seed, dist_cm, outcome(time/flipped/off_course/edge), stuck_end, t_last_prog_s, ymax_m
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--terrain", type=str,   default="fbm", choices=["fbm", "fbm2d"])
p.add_argument("--seeds",   type=str,   default="7000:7050", help="lo:hi")
p.add_argument("--rms",     type=float, default=22.0)
p.add_argument("--lam0",    type=float, default=0.25)
p.add_argument("--T",       type=float, default=15.0)
p.add_argument("--C0",      type=float, default=32.0, help="[cm] 쌍의 초기 C. 단일 로버 출발점 = -C0/2 (앞 로버 A 와 같은 자리)")
p.add_argument("--x0",      type=float, default=None, help="[m] 출발점을 직접 지정 (생략 시 -C0/2)")
p.add_argument("--mu",      type=float, default=1.2)
p.add_argument("--g",       type=float, default=9.81)
p.add_argument("--steer",   type=float, default=0.0,  help="방향 유지 P 이득. 0 = 조향 없음(쌍과 같은 지령). 3 권장")
p.add_argument("--y_edge",  type=float, default=0.5,  help="[m] 이보다 옆으로 벗어나면 코스 이탈로 종료 (지형 폭 ±0.6)")
p.add_argument("--jobs",    type=int,   default=None)
p.add_argument("--compare", type=str,   default=None, help="eval_policy.py 가 남긴 CSV (rl_front, best_fixed, oracle 열)")
a = p.parse_args()
LO, HI = (int(s) for s in a.seeds.split(":"))
SEEDS = list(range(LO, HI))


def run_one(seed):
    from single_sim import SingleSim
    sim = SingleSim(terrain=a.terrain, seed=seed, rms=a.rms, lam0=a.lam0, mu=a.mu, g=a.g,
                    C0_cm=a.C0, x0=a.x0, steer=a.steer, y_edge=a.y_edge, T=a.T)
    info = sim.run()
    return dict(seed=seed, dist_cm=info["episode_dist_cm"], outcome=info["outcome"], stuck_end=info["stuck_end"],
                t_last_prog_s=round(info["t_last_prog_s"], 2), ymax_m=round(info["ymax"], 3))


def _ci(diff, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, dtype=float)
    boots = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(n_boot)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


if __name__ == "__main__":
    import multiprocessing as mp
    t_start = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.jobs or max(1, mp.cpu_count())) as pool:
        rows = pool.map(run_one, SEEDS)
    rows.sort(key=lambda r: r["seed"])
    dist = np.array([r["dist_cm"] for r in rows])
    n = len(rows)
    cnt = {k: sum(r["outcome"] == k for r in rows) for k in ("time", "flipped", "off_course", "edge")}
    n_stuck = sum(r["stuck_end"] for r in rows)
    n_alive = cnt["time"] - n_stuck + cnt["edge"]
    print(f"단일 로버  {a.terrain}  rms {a.rms:.0f}°  seeds {LO}-{HI}  T {a.T:.0f}s  조향 {'없음' if a.steer == 0 else f'P {a.steer:g}'}  μ {a.mu}")
    print(f"  주행 거리 평균 {dist.mean():.1f} cm  (중앙값 {np.median(dist):.1f}, 최소 {dist.min():.1f}, 최대 {dist.max():.1f})")
    print(f"  끝날 때 상태: 주행 중 {n_alive}/{n}  (지형 끝 도달 {cnt['edge']})   걸린 채 끝남 {n_stuck}/{n}   "
          f"코스 이탈(|y|>{a.y_edge:g} m) {cnt['off_course']}/{n}   전복 {cnt['flipped']}/{n}")
    print(f"  100 cm 이상 {int((dist >= 100).sum())}/{n}   40 cm 미만 {int((dist < 40).sum())}/{n}")

    os.makedirs("results", exist_ok=True)
    fn = f"results/single_{a.terrain}_rms{a.rms:.0f}_{LO}-{HI}_C0{a.C0:.0f}" + \
         ("" if abs(a.lam0 - 0.25) < 1e-9 else f"_lam{a.lam0*100:.0f}") + \
         ("" if abs(a.mu - 1.2) < 1e-9 else f"_mu{a.mu:.2f}") + \
         ("" if a.steer == 0 else f"_steer{a.steer:g}") + \
         ("" if abs(a.T - 15.0) < 1e-9 else f"_T{a.T:.0f}") + ".csv"
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"저장: {fn}   ({time.time()-t_start:.0f}s)")

    cmp_fn = a.compare or f"results/eval_ppo_stall4_best_{a.terrain}_{LO}-{HI}_C0{a.C0:.0f}.csv"
    if os.path.exists(cmp_fn):
        with open(cmp_fn) as f:
            ev = {int(r["seed"]): r for r in csv.DictReader(f)}
        common = [s for s in SEEDS if s in ev]
        if len(common) < len(SEEDS):
            print(f"  (비교 CSV 에 없는 seed {len(SEEDS)-len(common)}개는 제외)")
        single = np.array([next(r["dist_cm"] for r in rows if r["seed"] == s) for s in common])
        print(f"\n쌍 − 단일 로버 (짝 비교, {len(common)}개 지형, {os.path.basename(cmp_fn)})")
        for col, label in [("rl_front", "적응 C (앞 로버 기준)"), ("rl", "적응 C (COM 기준)"),
                           ("best_fixed", "최선 고정 C"), ("oracle", "오라클 고정 C"), ("random", "무작위 고정 C")]:
            if col not in ev[common[0]]:
                continue
            pair = np.array([float(ev[s][col]) for s in common])
            mu_, lo_, hi_ = _ci(pair - single)
            win = float(np.mean(pair > single)) * 100
            print(f"  {label:<22} 평균 {pair.mean():6.1f} cm   차이 {mu_:+6.1f} [{lo_:+.1f}, {hi_:+.1f}]   쌍이 앞선 지형 {win:.0f}%")
        print(f"  {'단일 로버':<22} 평균 {single.mean():6.1f} cm")
    else:
        print(f"  (비교 CSV 없음: {cmp_fn}. --compare 로 지정하면 짝 비교를 출력합니다)")
