"""
정책 평가 — §14-4 의 성능 표를 만든다.

같은 평가 지형(seed 고정)에서 네 가지를 비교한다.
    무작위 C          하한
    최선의 고정 C     합격선  ← RL 이 이걸 못 넘으면 "C 조절이 필요하다"는 주장이 무너진다
    oracle            상한   (seed 마다 최적 고정 C, 지형을 미리 안 것과 같음)
    RL                측정 대상

    python eval_policy.py models/ppo_fbm1d_best.zip
    python eval_policy.py models/ppo_fbm1d_best.zip --terrain fbm2d --seeds 3000:3050
    python eval_policy.py models/ppo_fbm1d_best.zip --seeds 2000:2100 --jobs 8

고정 C 베이스라인은 모델과 무관하므로 results/baseline_<terrain>_rms<..>_<seed범위>.csv 에
캐시되고, 두 번째부터는 다시 안 돈다. 다시 돌리려면 --rebuild.
"""
import argparse, os, csv, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--terrain", type=str,   default="fbm", choices=["fbm", "fbm2d", "sine_switch"])
p.add_argument("--seeds",   type=str,   default="2000:2050", help="lo:hi")
p.add_argument("--rms",     type=float, default=22.0)
p.add_argument("--lam0",    type=float, default=0.25)
p.add_argument("--T",       type=float, default=15.0)
p.add_argument("--hist",    type=int,   default=40)
p.add_argument("--fixed",   type=str,   default="18,20,22,24,26,28,30,32,34,36,38,40,42,44")
p.add_argument("--jobs",    type=int,   default=None)
p.add_argument("--rebuild", action="store_true")
p.add_argument("--C0",      type=float, default=None,
               help="RL 의 출발 C [cm]. 생략 시 무작위. 32 를 주면 합격선 값에서 출발해 적응")
p.add_argument("--stochastic", action="store_true",
               help="결정론 대신 정책 분포에서 샘플 (경계 고착을 깨는지 확인용)")
p.add_argument("--mu",      type=float, default=None, help="바퀴-지형 마찰. 생략 시 1.2")
p.add_argument("--spec",    action="store_true", help="--spec 으로 학습한 모델이면 켜야 함")
p.add_argument("--unstick", action="store_true", help="정지 탈출 규칙(unstick.py)을 RL 위에 얹는다. 결과는 'RL + 탈출 규칙'으로 보고")
a = p.parse_args()

LO, HI = (int(x) for x in a.seeds.split(":"))
SEEDS = list(range(LO, HI))
FIXED = [float(x) / 100 for x in a.fixed.split(",")]



_FL = None
def _flags():
    """모델 관측 크기에서 spec/stall_obs/cstar_obs 를 자동 복원 (--spec 을 틀려도 안전)"""
    global _FL
    if _FL is None:
        import lunar_env as L
        _FL = L.flags_from_model(a.model, a.hist) if a.model else dict(spec=a.spec, stall_obs=False, cstar_obs=False)
    return _FL


def _env(seed, C0=None):
    import lunar_env as L
    env = L.LunarLinkEnv(terrain=a.terrain, seeds=[seed], rms_range=(a.rms, a.rms),
                         lam0=a.lam0, T=a.T, hist=a.hist, C0=C0,
                         mu=a.mu if a.mu is not None else 1.2, **_flags())
    env.reset(seed=seed)
    return env


def baseline_job(seed):
    """한 seed 에서 고정 C 전부 + 무작위 C 한 번"""
    out = {}
    for C in FIXED:
        env = _env(seed, C0=C)
        out[f"C{C*100:.0f}"] = env.rollout_fixed(C)
    rng = np.random.default_rng(seed)
    Cr = float(rng.uniform(FIXED[0], FIXED[-1]))
    env = _env(seed, C0=Cr)
    out["random"] = env.rollout_fixed(Cr)
    out["seed"] = seed
    return out


def power_job(seed):
    """고정 C=32 의 에너지 회계 (RL 과 같은 출발 C 에서 비교용)"""
    env = _env(seed, C0=0.32)
    env.rollout_fixed(0.32)
    # rollout_fixed 는 거리만 돌려주므로 마지막 info 를 다시 읽는다
    return dict(seed=seed, link_W=env._link_work / max(env.d.time - env.t0, 1e-6),
                drive_W=env._drive_work / max(env.d.time - env.t0, 1e-6))


_model = None
def policy_job(seed):
    global _model
    if _model is None:
        from stable_baselines3 import PPO
        _model = PPO.load(a.model, device="cpu")
    env = _env(seed, C0=(a.C0 / 100 if a.C0 is not None else None))
    obs, _ = env.reset()
    done, info = False, {}
    u = None
    if a.unstick:
        from unstick import Unstick
        u = Unstick(env)
    while not done:
        act, _ = _model.predict(obs, deterministic=not a.stochastic)
        if u is not None:
            act = u.act(act, info, env.d.time - env.t0)
        obs, _, term, trunc, info = env.step(act)
        done = term or trunc
    return dict(seed=seed, rl=info["episode_dist_cm"], C_mean=info["C_mean_cm"],
                rl_front=info.get("dist_front_cm", np.nan), C_end=info.get("C_end_cm", np.nan),
                C_std=info["C_std_cm"], n_unstick=(u.n_events if u else 0),
                unstick_frac=(u.steps_active / max(len(env._C_log), 1) if u else 0.0),
                link_W=info["link_W"], drive_W=info["drive_W"], flags=str(_flags()))


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = a.jobs or max(1, mp.cpu_count())
    os.makedirs("results", exist_ok=True)
    t0 = time.time()

    # ---- 베이스라인 (캐시) ----
    bfn = f"results/baseline_{a.terrain}_rms{a.rms:.0f}_{LO}-{HI}" + \
          ("" if abs(a.lam0 - 0.25) < 1e-9 else f"_lam{a.lam0*100:.0f}") + \
          ("" if a.mu is None else f"_mu{a.mu:.2f}") + ".csv"
    if os.path.exists(bfn) and not a.rebuild:
        with open(bfn, newline="") as f:
            base = {int(r["seed"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
        print(f"베이스라인 캐시 사용: {bfn}")
    else:
        print(f"베이스라인 계산: {len(SEEDS)} seed × {len(FIXED)+1} 회 ...", flush=True)
        with mp.Pool(jobs) as pool:
            rows = pool.map(baseline_job, SEEDS)
        base = {r["seed"]: r for r in rows}
        with open(bfn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"저장: {bfn}  ({time.time()-t0:.0f}s)")

    # ---- 정책 ----
    print(f"정책 평가: {a.model} ...", flush=True)      # 주의: 부모 프로세스에서 torch 를 건드리면 fork 뒤 교착 → 플래그는 워커에서 읽는다
    with mp.Pool(jobs) as pool:
        prow = pool.map(policy_job, SEEDS)
        pwr = pool.map(power_job, SEEDS)
    pol = {r["seed"]: r for r in prow}
    print(f"모델 관측 플래그: {prow[0]['flags']}")

    # ---- 집계 ----
    keys = [f"C{C*100:.0f}" for C in FIXED if f"C{C*100:.0f}" in base[SEEDS[0]]]   # 캐시에 있는 C 만
    mean_by_C = {k: np.mean([base[s][k] for s in SEEDS]) for k in keys}
    best_key = max(keys, key=lambda k: mean_by_C[k])
    rand = np.array([base[s]["random"] for s in SEEDS])
    fixd = np.array([base[s][best_key] for s in SEEDS])
    orac = np.array([max(base[s][k] for k in keys) for s in SEEDS])
    rl   = np.array([pol[s]["rl"] for s in SEEDS])
    cm   = np.array([pol[s]["C_mean"] for s in SEEDS])
    cs   = np.array([pol[s]["C_std"] for s in SEEDS])

    print(f"\n지형 {a.terrain}, RMS {a.rms}°, seed {LO}~{HI-1} ({len(SEEDS)}개), T={a.T}s, "
          f"RL 출발 C={'무작위' if a.C0 is None else f'{a.C0:.0f}cm'}, "
          f"{'확률적' if a.stochastic else '결정론'}"
          f"{'' if a.mu is None else f', mu={a.mu}'}")
    print(f"고정 C 별 평균 주행 [cm]: " +
          "  ".join(f"{k[1:]}:{mean_by_C[k]:.0f}" for k in keys))
    print(f"\n{'정책':>18} | {'평균[cm]':>9} {'표준편차':>8} | {'중앙값':>7}")
    print("-" * 52)
    for name, arr in [("무작위 C", rand), (f"최선 고정 C={best_key[1:]}", fixd),
                      ("oracle", orac), ("RL", rl)]:
        print(f"{name:>18} | {arr.mean():9.1f} {arr.std():8.1f} | {np.median(arr):7.1f}")
    print("-" * 52)
    gain = (rl - fixd)
    win = np.mean(rl > fixd) * 100
    gap = orac - fixd
    frac = np.mean(gain) / np.mean(gap) * 100 if np.mean(gap) > 0 else float("nan")
    print(f"RL − 합격선        : {gain.mean():+.1f} cm (seed 별 승률 {win:.0f}%)")
    print(f"oracle 여유폭 회수율: {frac:.0f}%   (RL 이득 / oracle 이득)")
    print(f"RL 의 C: 평균 {cm.mean():.1f} cm, 에피소드 내 표준편차 평균 {cs.mean():.1f} cm")
    lw = np.array([pol[s]["link_W"] for s in SEEDS]); dw = np.array([pol[s]["drive_W"] for s in SEEDS])
    # 앞 로버 기준 거리와 끝 C: COM 거리에는 (C_end − C0)/2 의 기하 치우침이 있다. 고정 C 는 0.
    rf = np.array([pol[s].get("rl_front", np.nan) for s in SEEDS]); ce = np.array([pol[s].get("C_end", np.nan) for s in SEEDS])
    if np.isfinite(rf).all():
        print(f"앞 로버 기준 거리: RL {rf.mean():.1f} cm (COM 기준 {rl.mean():.1f} cm, 차이 {rl.mean()-rf.mean():+.1f} cm)   "
              f"끝 C 평균 {ce.mean():.1f} cm → 기하 치우침 (C_end−C0)/2 = {(ce.mean()-(a.C0 if a.C0 else 32))/2:+.1f} cm")
        print(f"   앞 로버 기준 RL − 합격선 = {(rf - fixd).mean():+.1f} cm")
    fw = {r["seed"]: r for r in pwr}
    lw0 = np.array([fw[s]["link_W"] for s in SEEDS]); dw0 = np.array([fw[s]["drive_W"] for s in SEEDS])
    print(f"에너지 회계 (평균 일률): RL  링크 {lw.mean():.3f} W / 구동 {dw.mean():.2f} W (링크/구동 {lw.mean()/max(dw.mean(),1e-9)*100:.1f}%)   "
          f"고정 32  링크 {lw0.mean():.3f} W / 구동 {dw0.mean():.2f} W")
    print(f"   → RL 의 추가 입력은 링크 {lw.mean()-lw0.mean():+.3f} W. 구동계 대비 {abs(lw.mean()-lw0.mean())/max(dw.mean(),1e-9)*100:.1f}%  "
          f"(초당 4 cm 속도 제한으로 진동 추진 꼼수는 막혀 있음)")
    if a.unstick:
        ne = np.array([pol[s]["n_unstick"] for s in SEEDS]); uf = np.array([pol[s]["unstick_frac"] for s in SEEDS])
        print(f"탈출 규칙: 발동 seed {np.sum(ne > 0)}/{len(SEEDS)}, 평균 {ne.mean():.1f} 회, 규칙이 운전한 시간 비율 {uf.mean()*100:.0f}%")

    # 부트스트랩 신뢰구간
    rng = np.random.default_rng(0)
    bs = [np.mean(rng.choice(gain, len(gain))) for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    verdict = "통과" if lo > 0 else ("불확실" if hi > 0 else "실패")
    print(f"\n판정: RL − 합격선 95% CI = [{lo:+.1f}, {hi:+.1f}] cm  →  {verdict}")
    if verdict != "통과":
        print("      CI 가 0 을 포함하면 합격선을 넘었다고 쓸 수 없습니다. seed 를 늘리거나 더 학습하십시오.")

    tag = ("" if a.C0 is None else f"_C0{a.C0:.0f}") + ("_stoch" if a.stochastic else "") \
          + ("" if abs(a.lam0 - 0.25) < 1e-9 else f"_lam{a.lam0*100:.0f}") \
          + ("" if a.mu is None else f"_mu{a.mu:.2f}") + ("_unstick" if a.unstick else "")
    fn = f"results/eval_{os.path.basename(a.model).replace('.zip','')}_{a.terrain}_{LO}-{HI}{tag}.csv"
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "random", "best_fixed", "oracle", "rl", "rl_front", "rl_C_mean", "rl_C_std", "rl_C_end", "rl_link_W", "rl_drive_W", "fix32_link_W", "fix32_drive_W"])
        for i, s in enumerate(SEEDS):
            w.writerow([s, rand[i], fixd[i], orac[i], rl[i], rf[i], cm[i], cs[i], ce[i], lw[i], dw[i], lw0[i], dw0[i]])
    print(f"저장: {fn}   ({time.time()-t0:.0f}s)")
