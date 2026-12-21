r"""하중을 받는 바퀴 수 n 을 매 순간 재서, 정지 중과 주행 중의 분포를 비교한다.
식 sin θ ≤ (n/8)Π 의 n 이 "걸린 순간에만 4 쯤으로 떨어진다"는 것을 시험 지형 전체에서 확인하는 용도.

    python wheel_load.py --model models\ppo_stall4_best.zip --terrain fbm   --seeds 7000:7050 --T 60 --out results\wheel_load
    python wheel_load.py --model models\ppo_stall4_best.zip --terrain fbm2d --seeds 3000:3050 --T 60 --out results\wheel_load
    python wheel_load.py --fixed-C 42 --terrain fbm --seeds 7000:7050 --T 60 --out results\wheel_load      # 고정 C 비교군

출력
  wheel_load_<1d|2d>[_fixed].csv : seed, t, stall_time, dist_cm, n_loaded, Fn_A0..Fn_B3 (바퀴별 수직 접촉력 [N]), Fn_sum
  요약(터미널·summary csv)        : 정지 중 / 주행 중 n 의 평균, n ≤ 4 비율, n = 8 비율
  fig_wheel_load_<1d|2d>.png     : (a) n 분포 정지 vs 주행  (b) 정지 직전 3초간 n 의 평균 궤적

바퀴 하나가 "하중을 받는다" = 수직 접촉력 > --thr (기본 0.3 N, 쌍 무게 11.1 N 의 약 3%).
저장소 루트에서 실행.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, csv, os
import numpy as np
import pandas as pd
import mujoco
import lunar_env as L
import rover_dyn as D

WHEELS = [f"w_{t}{i}" for t in ("A", "B") for i in range(4)]


def wheel_normal_forces(m, d, wheel_bids):
    """바퀴 몸체별 수직 접촉력 합 [N] (지면과의 접촉만)."""
    Fn = {b: 0.0 for b in wheel_bids}
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        hit = [b for b in (b1, b2) if b in Fn]
        if len(hit) != 1:          # 바퀴-바퀴, 바퀴-몸통 접촉은 제외
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        Fn[hit[0]] += abs(f6[0])  # 접촉 좌표계의 첫 성분 = 법선력
    return Fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--fixed-C", type=float, default=None, help="cm. 주면 모델 대신 고정 길이")
    ap.add_argument("--terrain", default="fbm", choices=["fbm", "fbm2d"])
    ap.add_argument("--seeds", default="7000:7050")
    ap.add_argument("--rms", type=float, default=22.0)
    ap.add_argument("--lam0", type=float, default=0.25)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--hist", type=int, default=40)
    ap.add_argument("--C0", type=float, default=32.0)
    ap.add_argument("--thr", type=float, default=0.3, help="하중을 받는다고 볼 최소 수직력 [N]")
    ap.add_argument("--stall-sec", type=float, default=1.0)
    ap.add_argument("--out", default="results/wheel_load")
    a = ap.parse_args()
    if a.model is None and a.fixed_C is None:
        ap.error("--model 또는 --fixed-C")
    s0, s1 = map(int, a.seeds.split(":"))
    mode = "1d" if a.terrain == "fbm" else "2d"
    tag = f"{mode}_fixed{a.fixed_C:g}" if a.fixed_C is not None else mode
    os.makedirs(a.out, exist_ok=True)

    model, flags = None, {}
    if a.fixed_C is None:
        from stable_baselines3 import PPO
        flags = L.flags_from_model(a.model, a.hist)
        model = PPO.load(a.model, device="cpu")

    path = os.path.join(a.out, f"wheel_load_{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "t", "stall_time", "dist_cm", "C_cm", "n_loaded"] + [f"Fn_{n[2:]}" for n in WHEELS] + ["Fn_sum"])
        for seed in range(s0, s1):
            C0 = a.C0 / 100 if a.fixed_C is None else a.fixed_C / 100
            env = L.LunarLinkEnv(terrain=a.terrain, seeds=[seed], rms_range=(a.rms, a.rms), lam0=a.lam0, T=a.T,
                                 hist=a.hist, C0=C0, **flags)
            env.reset(seed=seed)
            obs, _ = env.reset()
            if a.fixed_C is not None:
                env._target = C0
                D.set_target_C(env.d, env.rig, C0)
                act = np.array([2 * (C0 - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)
            m = env.m
            bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in WHEELS]
            done, ns = False, []
            while not done:
                if model is not None:
                    act, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(act)
                done = term or trunc
                d = env.d
                t = d.time - env.t0
                Fn = wheel_normal_forces(m, d, set(bids))
                fs = [Fn[b] for b in bids]
                n = int(sum(x > a.thr for x in fs))
                ns.append(n)
                w.writerow([seed, round(t, 3), round(t - env._t_last_prog, 3), round(info["dist_cm"], 2), round(info["C_cm"], 2), n]
                           + [round(x, 2) for x in fs] + [round(sum(fs), 2)])
            print(f"{a.terrain} seed {seed}: {info['episode_dist_cm']:6.1f} cm   n 평균 {np.mean(ns):.2f}", flush=True)

    df = pd.read_csv(path)
    stall = df.stall_time >= a.stall_sec
    drive = df.stall_time == 0
    Mg = df.Fn_sum.median()
    rows = []
    for name, sel in (("정지 중 (≥1 s 멈춤)", stall), ("주행 중", drive), ("전체", df.stall_time >= 0)):
        s = df[sel]
        rows.append(dict(state=name, steps=len(s), n_mean=s.n_loaded.mean(), n_le4=100 * (s.n_loaded <= 4).mean(),
                         n_eq8=100 * (s.n_loaded == 8).mean(), n_ge6=100 * (s.n_loaded >= 6).mean()))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(a.out, f"summary_{tag}.csv"), index=False)
    print(f"\n수직력 합 중앙값 {Mg:.1f} N (쌍 무게 11.1 N 근처면 정상)")
    print(S.round(2).to_string(index=False))

    # 정지 직전 3 초간 n 궤적 (정지 시작 시각 정렬)
    traj = []
    for seed, g in df.groupby("seed"):
        g = g.reset_index(drop=True)
        on = (g.stall_time >= a.stall_sec).to_numpy()
        starts = np.nonzero(on & ~np.r_[False, on[:-1]])[0]
        for i in starts:
            t_on = g.t[i] - a.stall_sec              # 전진이 멈춘 실제 시각
            seg = g[(g.t >= t_on - 3) & (g.t <= t_on + 2)]
            traj.append(pd.Series(seg.n_loaded.to_numpy(), index=np.round(seg.t.to_numpy() - t_on, 2)))
    import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in font_manager.findSystemFonts():
        if "malgun" in fp.lower() or "NotoSansCJK" in fp:
            font_manager.fontManager.addfont(fp)
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "savefig.dpi": 200})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.arange(-0.5, 9.5, 1)
    ax[0].hist(df[drive].n_loaded, bins=bins, density=True, alpha=0.55, color="#8A8F99", label=f"주행 중 (평균 {df[drive].n_loaded.mean():.1f})")
    ax[0].hist(df[stall].n_loaded, bins=bins, density=True, alpha=0.75, color="#C0392B", label=f"정지 중 (평균 {df[stall].n_loaded.mean():.1f})")
    ax[0].axvline(4, color="#1A1F2B", ls=":", lw=1.2)
    ax[0].set_xlabel("하중을 받는 바퀴 수 n (8개 중)"); ax[0].set_ylabel("시간 비율"); ax[0].set_xticks(range(9))
    ax[0].legend(frameon=False, fontsize=9.5); ax[0].set_title(f"(a) {mode.upper()} 시험 지형: 정지 중 vs 주행 중", loc="left", fontsize=11)
    if traj:
        T_ = pd.concat(traj, axis=1).groupby(level=0).mean().mean(axis=1)
        ax[1].plot(T_.index, T_.values, color="#C0392B", lw=2.2)
        ax[1].axvline(0, color="#1A1F2B", ls=":", lw=1.2); ax[1].axhline(4, color="#8A8F99", ls="--", lw=1)
        ax[1].set_xlabel("전진이 멈춘 시각 기준 [s]"); ax[1].set_ylabel("n 평균"); ax[1].set_ylim(0, 8.5)
        ax[1].set_title(f"(b) 걸리기 직전·직후 ({len(traj)}건 평균)", loc="left", fontsize=11)
    for x in ax:
        x.grid(alpha=0.3); x.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"fig_wheel_load_{tag}.png"), facecolor="white")
    print("saved", os.path.join(a.out, f"fig_wheel_load_{tag}.png"))


if __name__ == "__main__":
    main()
