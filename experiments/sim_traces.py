"""
그림 A·B 용 주행 궤적 기록 (2D FBM, 같은 지형에서 정책 쌍 / 로버 한 대).
    python sim_traces.py --seeds 3027,3016 --T 60
출력: results/traces/<kind>_<seed>.npz  (t, xA, yA, xB, yB, C, dist)
  kind = stall4 (최종), spec (3차), single, single_steer
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, sys
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--seeds", type=str, default="3027")
p.add_argument("--T", type=float, default=60.0)
p.add_argument("--kinds", type=str, default="stall4,spec,single,single_steer")
p.add_argument("--jobs", type=int, default=2)
a = p.parse_args()
MODELS = {"stall4": "models/ppo_stall4_best.zip", "spec": "models/ppo_spec_best.zip"}
OUT = "results/traces"


def run(job):
    kind, seed = job
    import lunar_env as L, rover_dyn as D
    if kind in MODELS:
        from stable_baselines3 import PPO
        fl = L.flags_from_model(MODELS[kind])
        model = PPO.load(MODELS[kind], device="cpu")
        env = L.LunarLinkEnv(terrain="fbm2d", seeds=[seed], rms_range=(22, 22), C0=0.32, T=a.T, **fl)
        obs, _ = env.reset(seed=seed)
        d, rig = env.d, env.rig
        rec = []
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act); done = term or trunc
            rec.append((d.time - env.t0, d.xpos[rig.bid_A][0], d.xpos[rig.bid_A][1], d.xpos[rig.bid_B][0], d.xpos[rig.bid_B][1],
                        D.get_C(d, rig), info["dist_cm"]))
    else:
        from single_sim import SingleSim
        sim = SingleSim(terrain="fbm2d", seed=seed, rms=22.0, C0_cm=32.0, steer=3.0 if kind == "single_steer" else 0.0, T=a.T)
        rec = []
        while not sim.done:
            sim.step()
            rec.append((sim.t, sim.x, sim.y, np.nan, np.nan, np.nan, sim.dist_cm))
        rec.append(rec[-1])
        np.savez(f"{OUT}/{kind}_{seed}.npz", rec=np.array(rec, float), outcome=sim.outcome)
        return kind, seed, rec[-1][-1], sim.outcome
    np.savez(f"{OUT}/{kind}_{seed}.npz", rec=np.array(rec, float), outcome="time")
    return kind, seed, rec[-1][-1], "time"


if __name__ == "__main__":
    import multiprocessing as mp
    os.makedirs(OUT, exist_ok=True)
    jobs = [(k, int(s)) for s in a.seeds.split(",") for k in a.kinds.split(",")]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for r in pool.imap_unordered(run, jobs):
            print("%-13s %d  dist %.1f cm  %s" % r, flush=True)
