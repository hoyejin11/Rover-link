"""
응답 곡선 C_policy(λ) — §14-5. 논문의 핵심 그림.

학습된 정책에 단일 파장 λ 의 사인 지형을 주고, 정책이 수렴하는 C 를 기록한다.
시각 뉴런에 사인 격자를 보여주고 튜닝 곡선을 재는 것과 같은 구조다.

세 가지를 채점한다 (§14-5).
  1. 귀무가설: C_policy(λ) 가 평평하면 정책은 λ 를 안 본다. 기울기와 R² 로 판단.
  2. 기울기: 이론은 C* ∝ λ. 고정 C 전수 탐색으로 얻은 C*(λ) 와 비교.
  3. 편차: |C_policy − C*| 를 λ 별로. λ > 30 cm 에서 작고 λ < 20 cm 에서 크면
     §13-2 의 전달함수 경계와 같은 자리.

    python response_curve.py models/ppo_fbm1d_best.zip
    python response_curve.py models/ppo_fbm1d_best.zip --lams 0.10,0.14,0.18,0.22,0.26,0.30,0.34,0.40

고정 C 전수 탐색(C*)은 모델과 무관하므로 results/cstar_amp<..>.csv 에 캐시된다.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--lams",  type=str,   default="0.12,0.16,0.20,0.24,0.28,0.34")
p.add_argument("--amp",   type=float, default=0.05, help="사인 진폭 peak-to-peak [m] (_v3 와 동일)")
p.add_argument("--n_c0",  type=int,   default=5,    help="λ 마다 무작위 초기 C 개수")
p.add_argument("--T",     type=float, default=15.0)
p.add_argument("--hist",  type=int,   default=40)
p.add_argument("--fixed", type=str,   default="18,20,22,24,26,28,30,32,34,36,38,40,42,44")
p.add_argument("--jobs",  type=int,   default=None)
p.add_argument("--rebuild", action="store_true")
p.add_argument("--no_plot", action="store_true")
p.add_argument("--spec",    action="store_true", help="--spec 으로 학습한 모델이면 켜야 함")
a = p.parse_args()

LAMS  = [float(x) for x in a.lams.split(",")]
FIXED = [float(x) / 100 for x in a.fixed.split(",")]



_FL = None
def _flags():
    """모델 관측 크기에서 spec/stall_obs/cstar_obs 를 자동 복원 (--spec 을 틀려도 안전)"""
    global _FL
    if _FL is None:
        import lunar_env as L
        _FL = L.flags_from_model(a.model, a.hist) if a.model else dict(spec=a.spec, stall_obs=False, cstar_obs=False)
    return _FL


def _env(lam, C0=None, seed=0):
    import lunar_env as L
    env = L.LunarLinkEnv(terrain="sine", fixed_lam=lam, fixed_amp=a.amp,
                         T=a.T, hist=a.hist, C0=C0, **_flags())
    env.reset(seed=seed)
    return env


def cstar_job(args):
    lam, C = args
    env = _env(lam, C0=C)
    return lam, C, env.rollout_fixed(C)


_model = None
def policy_job(args):
    global _model
    lam, k = args
    if _model is None:
        from stable_baselines3 import PPO
        _model = PPO.load(a.model, device="cpu")
    env = _env(lam, seed=1000 + k)          # C0 는 env 가 무작위로 뽑는다
    obs, _ = env.reset()
    C_log, done, info = [], False, {}
    while not done:
        act, _ = _model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        C_log.append(info["C_cm"]); done = term or trunc
    n = len(C_log); tail = C_log[n // 3:]   # 앞 1/3 은 과도 응답으로 버림
    return dict(lam=lam, k=k, C0=C_log[0], C_tail_mean=float(np.mean(tail)),
                C_tail_std=float(np.std(tail)), dist=info["episode_dist_cm"], flags=str(_flags()))


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = a.jobs or max(1, mp.cpu_count())
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    t0 = time.time()

    # ---- C*(λ): 고정 C 전수 탐색 (캐시) ----
    cfn = f"results/cstar_amp{a.amp*100:.0f}_T{a.T:.0f}.csv"
    table = {}
    if os.path.exists(cfn) and not a.rebuild:
        with open(cfn, newline="") as f:
            for r in csv.DictReader(f):
                table[(float(r["lam"]), float(r["C"]))] = float(r["dist"])
    need = [(l, C) for l in LAMS for C in FIXED if (l, C) not in table]
    if need:
        print(f"C* 전수 탐색: {len(need)} 회 ...", flush=True)
        with mp.Pool(jobs) as pool:
            for lam, C, dist in pool.imap_unordered(cstar_job, need):
                table[(lam, C)] = dist
        with open(cfn, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["lam", "C", "dist"])
            for (l, C), dd in sorted(table.items()):
                w.writerow([l, C, dd])
        print(f"저장: {cfn}  ({time.time()-t0:.0f}s)")
    cstar = {l: max(FIXED, key=lambda C: table[(l, C)]) for l in LAMS}
    dstar = {l: table[(l, cstar[l])] for l in LAMS}

    # ---- 정책 ----
    print(f"정책 응답: {len(LAMS)} λ × {a.n_c0} 초기 C ...", flush=True)
    with mp.Pool(jobs) as pool:
        rows = pool.map(policy_job, [(l, k) for l in LAMS for k in range(a.n_c0)])

    # ---- 집계 ----
    print(f"모델 관측 플래그: {rows[0]['flags']}")
    print(f"\n{'λ[cm]':>6} | {'C*[cm]':>7} {'주행*':>6} | {'C_policy[cm]':>13} {'±':>5} "
          f"{'주행':>6} | {'편차[cm]':>8} {'C*/λ':>5} {'Cp/λ':>5}")
    print("-" * 82)
    Cp, Cs, dev = [], [], []
    for l in LAMS:
        rs = [r for r in rows if r["lam"] == l]
        cm = np.mean([r["C_tail_mean"] for r in rs]); csd = np.std([r["C_tail_mean"] for r in rs])
        dm = np.mean([r["dist"] for r in rs])
        Cp.append(cm); Cs.append(cstar[l] * 100); dev.append(abs(cm - cstar[l] * 100))
        print(f"{l*100:6.0f} | {cstar[l]*100:7.0f} {dstar[l]:6.0f} | {cm:13.1f} {csd:5.1f} "
              f"{dm:6.0f} | {dev[-1]:8.1f} {cstar[l]/l:5.2f} {cm/100/l:5.2f}")
    print("-" * 82)

    lam_cm = np.array(LAMS) * 100
    Cp, Cs, dev = np.array(Cp), np.array(Cs), np.array(dev)

    # 1. 귀무가설 (평평한가) — 일원분산분석: λ 사이 분산이 λ 안(출발 C0 간) 분산보다 큰가
    from scipy import stats
    groups = [[r["C_tail_mean"] for r in rows if r["lam"] == l] for l in LAMS]
    F, pval = stats.f_oneway(*groups)
    c0s = np.array([r["C0"] for r in rows]); cts = np.array([r["C_tail_mean"] for r in rows])
    rho_c0, p_c0 = stats.spearmanr(c0s, cts)
    slope, icpt = np.polyfit(lam_cm, Cp, 1)
    span = Cp.max() - Cp.min()
    print(f"\n1. 귀무가설  분산분석 F = {F:.2f}, p = {pval:.3f}   (평균 범위 {span:.1f} cm, 기울기 {slope:.2f})")
    print(f"             최종 C ~ 출발 C0 순위상관 ρ = {rho_c0:+.2f} (p = {p_c0:.3f})")
    if pval >= 0.05:
        print("   → λ 효과가 유의하지 않음. 정책이 λ 를 안 읽습니다."
              + (" 출발점이 결과를 정합니다 (히스테리시스)." if p_c0 < 0.05 else ""))
    else:
        print("   → λ 에 따라 움직입니다. 귀무가설 기각.")

    # 2. 기울기 (이론 C* ∝ λ 와 비교)
    s_star, _ = np.polyfit(lam_cm, Cs, 1)
    print(f"2. 기울기    정책 {slope:.2f}  vs  C* 전수탐색 {s_star:.2f}  (이론: 양수, C ∝ λ)")

    # 3. 편차의 λ 의존
    rho = np.corrcoef(lam_cm, dev)[0, 1]
    print(f"3. 편차      평균 {dev.mean():.1f} cm, λ 와의 상관 {rho:+.2f}  "
          f"({'긴 파장에서 더 잘 맞음' if rho < -0.3 else ('짧은 파장에서 더 잘 맞음' if rho > 0.3 else '뚜렷한 경향 없음')})")

    fn = f"results/response_{os.path.basename(a.model).replace('.zip','')}.csv"
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\n저장: {fn}   ({time.time()-t0:.0f}s)")

    if not a.no_plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(lam_cm, Cs, "s--", color="0.4", label="C* (fixed-C search)")
        ax[0].errorbar(lam_cm, Cp, yerr=[np.std([r["C_tail_mean"] for r in rows if r["lam"] == l])
                                         for l in LAMS],
                       fmt="o-", color="C0", capsize=3, label="C_policy (RL)")
        for r in rows:
            ax[0].plot(r["lam"] * 100, r["C_tail_mean"], ".", color="C0", alpha=0.3, ms=4)
        ax[0].set_xlabel("terrain wavelength λ [cm]"); ax[0].set_ylabel("link length C [cm]")
        ax[0].set_title("Policy response curve"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].bar(lam_cm, dev, width=2.5, color="C3", alpha=0.8)
        ax[1].set_xlabel("λ [cm]"); ax[1].set_ylabel("|C_policy − C*| [cm]")
        ax[1].set_title("Deviation from fixed-C optimum"); ax[1].grid(alpha=0.3, axis="y")
        plt.tight_layout()
        pfn = f"figures/response_{os.path.basename(a.model).replace('.zip','')}.png"
        plt.savefig(pfn, dpi=200); print(f"그림: {pfn}")
