"""
정책(또는 고정 C) 롤아웃을 50 ms마다 기록해 CSV로 남긴다 (탈출 해부용 원자료).
eval_policy.py 와 같은 조건(terrain, seeds=[seed], rms 22°, lam0 0.25, T 15 s, 정책 시작 C0 = 32 cm, 모델 관측 플래그 자동 복원)으로 돈다.

    # 정책
    python log_rollouts.py --model models\\ppo_stall4_best.zip --terrain fbm   --seeds 7000:7050 --out results\\rollout_1d.csv
    python log_rollouts.py --model models\\ppo_stall4_best.zip --terrain fbm2d --seeds 3000:3050 --out results\\rollout_2d.csv
    # 고정 C (비교군): --fixed-C 를 주면 모델 없이 그 길이로 고정
    python log_rollouts.py --fixed-C 42 --terrain fbm   --seeds 7000:7050 --out results\\rollout_fixed_1d.csv
    python log_rollouts.py --fixed-C 22 --terrain fbm2d --seeds 3000:3050 --out results\\rollout_fixed_2d.csv

기록 열: mode, seed, t, xA, xB, x_pair, C_target, C_actual, stall_time, pitch, link_force
  xA, xB     : 두 로버 몸통의 전진 위치 [cm] (에피소드 시작 기준, 전진 양수)
  x_pair     : 쌍 질량중심의 전진 거리 [cm] (= info["dist_cm"])
  C_target   : 정책이 지정한 목표 링크 길이 [cm]
  C_actual   : 실제 링크 길이 [cm]
  stall_time : 두 로버가 모두 1 cm 전진한 마지막 시점부터 지난 시간 [s] (환경의 정지 타이머와 동일)
  pitch      : 피치각 [deg]
  link_force : 링크 힘 [N]
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, csv, os
import numpy as np
import lunar_env as L
import rover_dyn as D


def make_env(terrain, seed, rms, lam0, T, hist, C0=None, flags=None):
    env = L.LunarLinkEnv(terrain=terrain, seeds=[seed], rms_range=(rms, rms), lam0=lam0, T=T, hist=hist, C0=C0,
                         **(flags or {}))
    env.reset(seed=seed)          # eval_policy.py 와 같은 순서 (reset 두 번)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--fixed-C", type=float, default=None, help="cm. 주면 모델 대신 이 길이로 고정")
    ap.add_argument("--terrain", default="fbm", choices=["fbm", "fbm2d"])
    ap.add_argument("--seeds", default="7000:7050")
    ap.add_argument("--rms", type=float, default=22.0)
    ap.add_argument("--lam0", type=float, default=0.25)
    ap.add_argument("--T", type=float, default=15.0)
    ap.add_argument("--hist", type=int, default=40)
    ap.add_argument("--C0", default="32", help="정책 시작 링크 길이 [cm]. eval 파일 이름의 _C032 와 같게 32 가 기본. random 이면 무작위")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model is None and a.fixed_C is None:
        ap.error("--model 또는 --fixed-C 중 하나는 필요합니다")
    s0, s1 = map(int, a.seeds.split(":"))
    mode = "1d" if a.terrain == "fbm" else "2d"

    model, flags = None, {}
    if a.fixed_C is None:
        from stable_baselines3 import PPO
        flags = L.flags_from_model(a.model, a.hist)       # spec / stall_obs / cstar_obs / act_margin
        model = PPO.load(a.model, device="cpu")
        print("모델 관측 플래그:", flags)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "seed", "t", "xA", "xB", "x_pair", "C_target", "C_actual", "stall_time", "pitch", "link_force"])
        for seed in range(s0, s1):
            if a.fixed_C is None:
                C0 = None if str(a.C0).lower() == "random" else float(a.C0) / 100.0
                env = make_env(a.terrain, seed, a.rms, a.lam0, a.T, a.hist, C0=C0, flags=flags)
                obs, _ = env.reset()
            else:
                C = a.fixed_C / 100.0
                env = make_env(a.terrain, seed, a.rms, a.lam0, a.T, a.hist, C0=C)
                env._target = C
                D.set_target_C(env.d, env.rig, C)
                act_fixed = np.array([2 * (C - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)
            xA0, xB0 = env._xAB()
            done = False
            while not done:
                if model is not None:
                    act, _ = model.predict(obs, deterministic=True)
                else:
                    act = act_fixed
                obs, r, term, trunc, info = env.step(act)
                done = term or trunc
                d, rig = env.d, env.rig
                t = d.time - env.t0
                xA, xB = env._xAB()
                stall = t - env._t_last_prog
                w.writerow([mode, seed, round(t, 3),
                            round((xA0 - xA) * 100, 2), round((xB0 - xB) * 100, 2), round(info["dist_cm"], 2),
                            round(info["target_cm"], 2), round(info["C_cm"], 2), round(stall, 3),
                            round(D.pitch_deg(d, rig), 3), round(info["link_N"], 2)])
            print(f"{a.terrain} seed {seed}: {info['episode_dist_cm']:.1f} cm")
    print("저장:", a.out)


if __name__ == "__main__":
    main()