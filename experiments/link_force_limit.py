r"""링크 힘 상한을 낮춰도 같은 정책이 빠져나오는가?  ("링크가 밀어서 간다"는 반론 검증)

같은 정책, 같은 지형에서 링크 액추에이터의 힘 한계만 40 N → 5, 3, 1 N 으로 줄여 돌린다.
관측에 들어가는 링크 힘 정규화(힘/40 N)는 그대로 두므로 정책이 보는 입력 규칙은 바뀌지 않는다.
탈출률·거리가 그대로면 링크는 받침을 바꿀 뿐 밀어서 넘기는 것이 아니고, 무너지면 링크 힘이 한몫한다는 뜻이다.

    python link_force_limit.py --model models\ppo_stall4_best.zip --terrain fbm   --seeds 7000:7050 --flink 40 5 3 1 --T 60 --out results\flink --jobs 12
    python link_force_limit.py --model models\ppo_stall4_best.zip --terrain fbm2d --seeds 3000:3050 --flink 40 5 3 1 --T 60 --out results\flink --jobs 12

--jobs N : 지형 N 개를 동시에 돌린다 (16 스레드 PC 면 12 정도). 이미 끝난 힘 한계는 --flink 에서 빼면 된다.

출력 (--out 폴더)
  rollout_<1d|2d>_F<N>.csv   log_rollouts.py 와 같은 형식 (analyze_escapes.py 에 그대로 넣을 수 있음)
  summary_<1d|2d>.csv        힘 한계별 거리·정지·탈출·포화 비율
  fig_flink_<1d|2d>.png      거리와 탈출률 막대

저장소 루트에서 실행 (lunar_env.py, rover_dyn.py, analyze_escapes.py 와 같은 자리).
참고: 로버 한 대 바퀴 추진력 최대 4τ/r = 5.5 N, 쌍 무게 11.1 N.  3 N 은 추진력의 절반, 1 N 은 1/5.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, csv, os
import numpy as np
import pandas as pd
import lunar_env as L
import rover_dyn as D
from analyze_escapes import stall_events


_G = {}


def _init(model_path, hist):
    """워커 프로세스마다 모델을 한 번만 적재."""
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    _G["flags"] = L.flags_from_model(model_path, hist)
    _G["model"] = PPO.load(model_path, device="cpu")


def _work(args):
    terrain, seed, rms, lam0, T, hist, C0, flink = args
    rows, dist, sat, env = run_seed(_G["model"], _G["flags"], terrain, seed, rms, lam0, T, hist, C0, flink)
    arr = np.array([[r[5], r[6], r[9]] for r in rows])
    return seed, rows, dist, sat, float(np.abs(arr[:, 0] - arr[:, 1]).mean()), float(np.abs(arr[:, 2]).max())


def run_seed(model, flags, terrain, seed, rms, lam0, T, hist, C0, flink):
    env = L.LunarLinkEnv(terrain=terrain, seeds=[seed], rms_range=(rms, rms), lam0=lam0, T=T, hist=hist, C0=C0, **flags)
    env.reset(seed=seed)
    obs, _ = env.reset()
    # 힘 한계만 바꾼다. rig.flink(관측 정규화 기준) 는 손대지 않는다.
    env.m.actuator_forcerange[env.rig.act_link] = (-flink, flink)
    xA0, xB0 = env._xAB()
    rows, sat, n = [], 0, 0
    done = False
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        done = term or trunc
        d, rig = env.d, env.rig
        t = d.time - env.t0
        xA, xB = env._xAB()
        F = info["link_N"]
        n += 1; sat += abs(F) >= 0.95 * flink
        rows.append([seed, round(t, 3), round((xA0 - xA) * 100, 2), round((xB0 - xB) * 100, 2), round(info["dist_cm"], 2),
                     round(info["target_cm"], 2), round(info["C_cm"], 2), round(t - env._t_last_prog, 3),
                     round(D.pitch_deg(d, rig), 3), round(F, 2)])
    return rows, info["episode_dist_cm"], sat / max(n, 1), env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--terrain", default="fbm", choices=["fbm", "fbm2d"])
    ap.add_argument("--seeds", default="7000:7050")
    ap.add_argument("--flink", type=float, nargs="+", default=[40.0, 5.0, 3.0, 1.0], help="링크 힘 한계 [N]")
    ap.add_argument("--rms", type=float, default=22.0)
    ap.add_argument("--lam0", type=float, default=0.25)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--hist", type=int, default=40)
    ap.add_argument("--C0", type=float, default=32.0, help="시작 링크 길이 [cm]")
    ap.add_argument("--jobs", type=int, default=1, help="동시에 돌릴 지형 수")
    ap.add_argument("--out", default="results/flink")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    pool = None
    if a.jobs > 1:
        import multiprocessing as mp
        pool = mp.Pool(a.jobs, initializer=_init, initargs=(a.model, a.hist))
    else:
        _init(a.model, a.hist)
    mode = "1d" if a.terrain == "fbm" else "2d"
    os.makedirs(a.out, exist_ok=True)

    summary = []
    for flink in a.flink:
        path = os.path.join(a.out, f"rollout_{mode}_F{flink:g}.csv")
        dists, sats, tracks, fmax = [], [], [], 0.0
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["mode", "seed", "t", "xA", "xB", "x_pair", "C_target", "C_actual", "stall_time", "pitch", "link_force"])
            jobs = [(a.terrain, seed, a.rms, a.lam0, a.T, a.hist, a.C0 / 100, flink) for seed in range(s0, s1)]
            it = pool.imap(_work, jobs) if pool else map(_work, jobs)
            for seed, rows, dist, sat, track, fm in it:
                for r in rows:
                    w.writerow([mode] + r)
                dists.append(dist); sats.append(sat); tracks.append(track); fmax = max(fmax, fm)
                print(f"F≤{flink:g} N  {a.terrain} seed {seed}: {dist:6.1f} cm   힘 포화 {100 * sat:4.0f}%   |목표−실제 C| 평균 {track:.2f} cm", flush=True)
        df = pd.read_csv(path)
        ev = [e for _, g in df.groupby("seed") for e in stall_events(g)]
        n_st = len(ev); n_esc = sum(e["escaped"] for e in ev)
        absdC = np.median([e["absdC"] for e in ev if e["escaped"]]) if n_esc else float("nan")
        reached = int((df.groupby("seed").t.max() < a.T - 0.1).sum())
        summary.append(dict(flink_N=flink, mean_dist_cm=np.mean(dists), median_dist_cm=np.median(dists),
                            reached_end=reached, n_stall=n_st, n_escaped=n_esc,
                            escape_rate=100 * n_esc / max(n_st, 1), absdC_median=absdC,
                            force_sat_frac=100 * np.mean(sats), track_err_cm=np.mean(tracks), Fmax_N=fmax))
        print(f"== F≤{flink:g} N: 평균 {np.mean(dists):.1f} cm, 정지 {n_st}건 중 탈출 {n_esc}건 ({100 * n_esc / max(n_st, 1):.0f}%), "
              f"힘 포화 {100 * np.mean(sats):.0f}%, 추종 오차 {np.mean(tracks):.2f} cm\n", flush=True)

    if pool:
        pool.close(); pool.join()
    tag = mode + "_F" + "_".join(f"{f:g}" for f in a.flink)
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(a.out, f"summary_{tag}.csv"), index=False)
    print(S.round(2).to_string(index=False))

    import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in font_manager.findSystemFonts():
        if "malgun" in fp.lower() or "NotoSansCJK" in fp:
            font_manager.fontManager.addfont(fp)
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "savefig.dpi": 200})
    labels = [f"{f:g} N" for f in S.flink_N]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].bar(labels, S.mean_dist_cm, color="#8E44AD")
    for i, v in enumerate(S.mean_dist_cm):
        ax[0].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=10)
    ax[0].set_ylabel(f"{a.T:.0f} s 평균 주행 거리 [cm]"); ax[0].set_title(f"(a) 링크 힘 한계별 거리 ({mode.upper()} {len(dists)}개 지형)", loc="left", fontsize=11)
    ax[1].bar(labels, S.escape_rate, color="#2F6FB3")
    for i, (v, n_) in enumerate(zip(S.escape_rate, S.n_stall)):
        ax[1].text(i, v, f"{v:.0f}%\n({n_}건)", ha="center", va="bottom", fontsize=9)
    ax[1].set_ylim(0, 115); ax[1].set_ylabel("정지 사건 중 탈출 [%]"); ax[1].set_title("(b) 탈출률", loc="left", fontsize=11)
    for x in ax:
        x.set_xlabel("링크 힘 한계"); x.grid(alpha=0.3, axis="y"); x.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"fig_flink_{tag}.png"), facecolor="white")
    print("saved", os.path.join(a.out, f"fig_flink_{tag}.png"))


if __name__ == "__main__":
    main()
