"""
정지 진단 오라클 — 걸린 자리에서 'C 만 바꿔서' 빠져나갈 수 있는지 판정한다.

결과에 쓰는 제어기가 아니라 분석 도구다. 제어기(정책 또는 고정 C)가 1.5 s 이상 무진행이면 그 자리에서
C 를 최대 속도로 전 범위 쓸어 본다 (가까운 경계 → 먼 경계).  두 로버가 모두 2 cm 이상 다시 전진하면 그 정지는
'탈출 가능' (어느 C 에서 풀렸는지 기록), 전 범위를 쓸어도 못 움직이면 '막다른 길'.
정지·탈출 판정을 두 로버 각각의 위치로 하는 이유: C 만 바꿔도 한 로버가 밀리거나 끌려와 COM 이 ΔC/2 움직인다. 그건 진행이 아니다.
    탈출 가능인데 정책이 못 빠져나왔다  → 학습 문제 (보상·탐색으로 고칠 여지)
    막다른 길                            → C 조절로는 안 되는 지형 (학습으로 못 고침, 한계로 보고)
쓸고 난 뒤에는 운전대를 제어기에 돌려주고 T 까지 계속 가서, 정지가 몇 번 났는지 다 센다.

    python stall_oracle.py models/ppo_stall2_best.zip --terrain fbm2d --seed 3000 --T 60
    python stall_oracle.py models/ppo_spec_best.zip --terrain fbm2d --seeds 3000:3050
    python stall_oracle.py --fixed 32 --terrain fbm2d --seeds 3000:3050
    python stall_oracle.py models/ppo_stall3_best.zip --terrain fbm2d --seed 3000 --T 60 --policy_only
        (--policy_only: 오라클 없이 정책 혼자. 정지마다 스스로 탈출했는지, 걸린 시간, 그동안 가 본 C 폭, 경계에 머문 비율.
         "탈출을 배웠는가"의 직접 시험. 오라클 모드는 "지형이 풀 수 있는 정지인가"의 시험이라 둘을 같이 본다.)
결과: results/stall_oracle_<tag>_<terrain>_<seeds>.csv (정지 하나가 한 줄), --policy_only 는 results/stall_policyonly_*.csv
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("model", nargs="?", default=None)
p.add_argument("--fixed",   type=float, default=None, help="정책 대신 고정 C [cm]")
p.add_argument("--terrain", default="fbm2d", choices=["fbm", "fbm2d", "sine_switch"])
p.add_argument("--seed",    type=int, default=None)
p.add_argument("--seeds",   type=str, default=None, help="예: 3000:3050")
p.add_argument("--T",       type=float, default=15.0)
p.add_argument("--C0",      type=float, default=32.0)
p.add_argument("--rms",     type=float, default=22.0)
p.add_argument("--hist",    type=int, default=40)
p.add_argument("--stall_s", type=float, default=1.5)
p.add_argument("--jobs",    type=int, default=None)
p.add_argument("--policy_only", action="store_true",
               help="오라클 쓸기 없이 제어기 혼자 달리게 두고, 정지마다 '스스로 빠져나왔는지'와 걸린 시간, 그동안 가 본 C 범위를 기록")
a = p.parse_args()
if a.model is None and a.fixed is None:
    raise SystemExit("모델 경로나 --fixed 중 하나는 필요합니다.")
if a.seeds:
    LO, HI = (int(x) for x in a.seeds.split(":")); SEEDS = list(range(LO, HI))
else:
    s0 = a.seed if a.seed is not None else (3000 if a.terrain == "fbm2d" else 2000)
    SEEDS = [s0]; LO, HI = s0, s0 + 1

_FL, _model = None, None


def _act_of(env, C):
    return np.array([2 * (np.clip(C, env.cmin, env.cmax) - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)


def job(seed):
    global _FL, _model
    import lunar_env as L, rover_dyn as D
    if a.fixed is None:
        if _FL is None:
            _FL = L.flags_from_model(a.model, a.hist)
        env = L.LunarLinkEnv(terrain=a.terrain, seeds=[seed], T=a.T, hist=a.hist, C0=a.C0 / 100,
                             rms_range=(a.rms, a.rms), **_FL)
        if _model is None:
            from stable_baselines3 import PPO
            _model = PPO.load(a.model, device="cpu")
        ctrl = lambda o: _model.predict(o, deterministic=True)[0]
    else:
        env = L.LunarLinkEnv(terrain=a.terrain, seeds=[seed], T=a.T, hist=a.hist, C0=a.C0 / 100,
                             rms_range=(a.rms, a.rms))
        ctrl = lambda o: _act_of(env, a.fixed / 100)
    env.reset(seed=seed); obs, _ = env.reset()
    cmin, cmax = env.cmin, env.cmax
    stalls = []                           # 정지 하나 = dict
    xAB = lambda: (float(env.d.xpos[env.rig.bid_A][0]), float(env.d.xpos[env.rig.bid_B][0]))
    xAB_last, t_last = xAB(), 0.0         # 마지막으로 두 로버가 모두 1 cm 전진한 시점 (C 변화에 불변)
    xAB_stall = None
    sweep = None                          # None | dict(stage, order, C_start, dist0, t0, path)
    done, info, t = False, {}, 0.0
    while not done:
        if sweep is None:
            act = ctrl(obs)
        else:
            act = _act_of(env, sweep["order"][sweep["stage"]])
        obs, _, term, trunc, info = env.step(act); done = term or trunc
        t = env.d.time - env.t0
        dist, C = info["dist_cm"], info["C_cm"] / 100
        xA, xB = xAB()
        moved = (xAB_last[0] - xA) * 100 > 1.0 and (xAB_last[1] - xB) * 100 > 1.0
        if moved:
            xAB_last, t_last = (xA, xB), t
        if sweep is not None:
            sweep["path"].append(C)
            # 탈출 = 걸린 자리에서 두 로버가 모두 2 cm 이상 전진 (한 로버만 밀리거나 끌려오는 기하 이동은 제외)
            escaped = (xAB_stall[0] - xA) * 100 > 2.0 and (xAB_stall[1] - xB) * 100 > 2.0
            if escaped:                                                # 풀렸다
                stalls[-1].update(outcome="escapable", C_escape_cm=C * 100, sweep_s=t - sweep["t0"],
                                  C_range_cm=(min(sweep["path"]) * 100, max(sweep["path"]) * 100))
                sweep = None
                continue
            tgt = sweep["order"][sweep["stage"]]
            if abs(C - tgt) < 0.005:
                if sweep.get("arrived") is None:
                    sweep["arrived"] = t
                elif t - sweep["arrived"] > a.stall_s:                 # 경계에서도 1.5 s 안 움직임
                    sweep["stage"] += 1; sweep["arrived"] = None
                    if sweep["stage"] >= len(sweep["order"]):          # 전 범위 다 쓸었다
                        stalls[-1].update(outcome="dead_end", C_escape_cm=np.nan, sweep_s=t - sweep["t0"],
                                          C_range_cm=(min(sweep["path"]) * 100, max(sweep["path"]) * 100))
                        sweep = None
            continue
        if (t - t_last) > a.stall_s:                                   # 제어기가 걸렸다 → 오라클 쓸기 시작
            near, far = (cmin, cmax) if C - cmin < cmax - C else (cmax, cmin)
            sweep = dict(stage=0, order=[near, far], t0=t, path=[C], arrived=None)
            xAB_stall = (xA, xB)
            stalls.append(dict(seed=seed, t_stall_s=t - a.stall_s, dist_cm=dist, C_stuck_cm=C * 100,
                               at_bound=int(min(C - cmin, cmax - C) < 0.005)))
    for s in stalls:                                                   # 에피소드가 끝나 쓸기를 못 마친 정지
        s.setdefault("outcome", "unfinished"); s.setdefault("C_escape_cm", np.nan); s.setdefault("sweep_s", np.nan)
        s.setdefault("C_range_cm", (np.nan, np.nan))
    return dict(seed=seed, dist=info["episode_dist_cm"], stalls=stalls)


def job_policy_only(seed):
    """제어기 혼자. 정지(1.5 s 무진행) 시작 → 두 로버 모두 2 cm 전진하면 '스스로 탈출'. 에피소드 끝까지 못 나오면 '끝까지 정지'."""
    global _FL, _model
    import lunar_env as L, rover_dyn as D
    if a.fixed is None:
        if _FL is None:
            _FL = L.flags_from_model(a.model, a.hist)
        env = L.LunarLinkEnv(terrain=a.terrain, seeds=[seed], T=a.T, hist=a.hist, C0=a.C0 / 100,
                             rms_range=(a.rms, a.rms), **_FL)
        if _model is None:
            from stable_baselines3 import PPO
            _model = PPO.load(a.model, device="cpu")
        ctrl = lambda o: _model.predict(o, deterministic=True)[0]
    else:
        env = L.LunarLinkEnv(terrain=a.terrain, seeds=[seed], T=a.T, hist=a.hist, C0=a.C0 / 100,
                             rms_range=(a.rms, a.rms))
        ctrl = lambda o: _act_of(env, a.fixed / 100)
    env.reset(seed=seed); obs, _ = env.reset()
    cmin, cmax = env.cmin, env.cmax
    xAB = lambda: (float(env.d.xpos[env.rig.bid_A][0]), float(env.d.xpos[env.rig.bid_B][0]))
    xAB_last, t_last = xAB(), 0.0
    stalls, cur = [], None            # cur: 진행 중인 정지 dict
    done, info, t = False, {}, 0.0
    t_bound = 0.0
    while not done:
        obs, _, term, trunc, info = env.step(ctrl(obs)); done = term or trunc
        t = env.d.time - env.t0
        dist, C = info["dist_cm"], info["C_cm"] / 100
        xA, xB = xAB()
        at_b = min(C - cmin, cmax - C) < 0.005
        t_bound += env.ctrl_dt * at_b
        if (xAB_last[0] - xA) * 100 > 1.0 and (xAB_last[1] - xB) * 100 > 1.0:
            xAB_last, t_last = (xA, xB), t
        if cur is not None:
            cur["Cs"].append(C); cur["t_bound"] += env.ctrl_dt * at_b
            if (cur["xAB"][0] - xA) * 100 > 2.0 and (cur["xAB"][1] - xB) * 100 > 2.0:
                cur.update(outcome="self_escaped", dur_s=t - cur["t0"], C_end_cm=C * 100)
                stalls.append(cur); cur = None
                xAB_last, t_last = (xA, xB), t
            continue
        if (t - t_last) > a.stall_s:
            cur = dict(seed=seed, t_stall_s=t - a.stall_s, dist_cm=dist, C_stuck_cm=C * 100, at_bound=int(at_b),
                       t0=t, xAB=(xA, xB), Cs=[C], t_bound=0.0)
    if cur is not None:
        cur.update(outcome="stuck_to_end", dur_s=t - cur["t0"], C_end_cm=C * 100); stalls.append(cur)
    for s_ in stalls:
        s_["C_range_cm"] = (min(s_["Cs"]) * 100, max(s_["Cs"]) * 100)
        s_["C_span_cm"] = s_["C_range_cm"][1] - s_["C_range_cm"][0]
        s_["bound_frac"] = s_["t_bound"] / max(s_["dur_s"], 1e-9)
        del s_["Cs"], s_["xAB"], s_["t0"], s_["t_bound"]
    return dict(seed=seed, dist=info["episode_dist_cm"], stalls=stalls, t_bound=t_bound)


if __name__ == "__main__":
    import multiprocessing as mp
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    fn_job = job_policy_only if a.policy_only else job
    if len(SEEDS) == 1:
        runs = [fn_job(SEEDS[0])]
    else:
        with mp.Pool(a.jobs or max(1, mp.cpu_count())) as pool:
            runs = pool.map(fn_job, SEEDS)
    label = f"고정 C={a.fixed:.0f}" if a.fixed is not None else os.path.basename(a.model)
    tag = (f"fixed{a.fixed:.0f}" if a.fixed is not None else os.path.basename(a.model).replace(".zip", ""))
    if a.policy_only:
        rows = [s_ for r in runs for s_ in r["stalls"]]
        n_esc = sum(1 for s_ in rows if s_["outcome"] == "self_escaped")
        n_stuck = len(rows) - n_esc
        dists = [r["dist"] for r in runs]
        print(f"\n[정책 혼자] {label}  {a.terrain} seed {LO}~{HI-1}, T={a.T:.0f}s   주행 평균 {np.mean(dists):.1f} cm")
        print(f"  정지 {len(rows)}회 / {len(runs)} 에피소드  →  스스로 탈출 {n_esc}  끝까지 정지 {n_stuck}")
        if rows:
            esc = [s_ for s_ in rows if s_["outcome"] == "self_escaped"]
            if esc:
                print(f"  스스로 탈출한 정지: 걸린 시간 중앙값 {np.median([s_['dur_s'] for s_ in esc]):.1f} s (최대 {max(s_['dur_s'] for s_ in esc):.1f}), "
                      f"그동안 가 본 C 폭 중앙값 {np.median([s_['C_span_cm'] for s_ in esc]):.1f} cm")
            stk = [s_ for s_ in rows if s_["outcome"] == "stuck_to_end"]
            if stk:
                print(f"  끝까지 정지: 정지 시작 거리 {', '.join(f'{s_['dist_cm']:.0f}' for s_ in stk)} cm, "
                      f"남은 시간 {', '.join(f'{s_['dur_s']:.0f}' for s_ in stk)} s, 그동안 가 본 C 폭 {', '.join(f'{s_['C_span_cm']:.1f}' for s_ in stk)} cm, "
                      f"경계에 머문 비율 {', '.join(f'{s_['bound_frac']*100:.0f}%' for s_ in stk)}")
            print(f"  에피소드 전체에서 C 가 경계(18/44)에 있던 시간 비율: {np.sum([r['t_bound'] for r in runs]) / (len(runs) * a.T) * 100:.0f}%")
            print(f"\n  {'seed':>5} {'t[s]':>5} {'dist':>6} {'C걸림':>6} {'판정':>13} {'걸린 s':>6} {'C폭':>5} {'경계%':>5}")
            for s_ in rows:
                print(f"  {s_['seed']:5d} {s_['t_stall_s']:5.1f} {s_['dist_cm']:6.1f} {s_['C_stuck_cm']:6.1f} {s_['outcome']:>13} {s_['dur_s']:6.1f} {s_['C_span_cm']:5.1f} {s_['bound_frac']*100:5.0f}")
            fn = f"results/stall_policyonly_{tag}_{a.terrain}_{LO}-{HI}.csv"
            keys = ["seed", "t_stall_s", "dist_cm", "C_stuck_cm", "at_bound", "outcome", "dur_s", "C_end_cm", "C_span_cm", "bound_frac", "C_range_cm"]
            with open(fn, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
                for s_ in rows:
                    w.writerow({k: s_[k] for k in keys})
            print(f"\n저장: {fn}   ({time.time()-t0:.0f}s)")
        else:
            print(f"\n정지 없음   ({time.time()-t0:.0f}s)")
        raise SystemExit
    rows = [s for r in runs for s in r["stalls"]]
    n_esc = sum(1 for s in rows if s["outcome"] == "escapable")
    n_dead = sum(1 for s in rows if s["outcome"] == "dead_end")
    n_unf = len(rows) - n_esc - n_dead
    print(f"\n[정지 진단] {label}  {a.terrain} seed {LO}~{HI-1}, T={a.T:.0f}s   (오라클 쓸기 포함 주행 평균 {np.mean([r['dist'] for r in runs]):.1f} cm)")
    print(f"  정지 {len(rows)}회 / {len(runs)} 에피소드  →  C 만 바꿔 탈출 가능 {n_esc}  막다른 길 {n_dead}  미완 {n_unf}")
    if rows:
        print(f"  경계(18 또는 44)에 붙어서 걸린 비율: {np.mean([s['at_bound'] for s in rows])*100:.0f}%")
    if n_esc:
        es = [s for s in rows if s["outcome"] == "escapable"]
        dC = [abs(s["C_escape_cm"] - s["C_stuck_cm"]) for s in es]
        print(f"  탈출 가능한 정지: 풀리는 C 까지 거리 중앙값 {np.median(dC):.1f} cm (최대 {max(dC):.1f}), 쓸기 시간 중앙값 {np.median([s['sweep_s'] for s in es]):.1f} s")
    print(f"\n  {'seed':>5} {'t[s]':>5} {'dist':>6} {'C걸림':>6} {'판정':>10} {'풀린 C':>7} {'쓸기 s':>6}")
    for s in rows:
        ce = f"{s['C_escape_cm']:7.1f}" if not np.isnan(s["C_escape_cm"]) else "      -"
        print(f"  {s['seed']:5d} {s['t_stall_s']:5.1f} {s['dist_cm']:6.1f} {s['C_stuck_cm']:6.1f} {s['outcome']:>10} {ce} {s['sweep_s']:6.1f}")
    fn = f"results/stall_oracle_{tag}_{a.terrain}_{LO}-{HI}.csv"
    if rows:
        with open(fn, "w", newline="") as fh:
            keys = ["seed", "t_stall_s", "dist_cm", "C_stuck_cm", "at_bound", "outcome", "C_escape_cm", "sweep_s", "C_range_cm"]
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            for s in rows:
                w.writerow({k: s[k] for k in keys})
        print(f"\n저장: {fn}   ({time.time()-t0:.0f}s)")
    else:
        print(f"\n정지 없음   ({time.time()-t0:.0f}s)")
