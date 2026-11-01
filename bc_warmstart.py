"""
탈출 행동 모방 초기화 (4차 2단계) — 오라클 쓸기 궤적으로 정책의 '걸렸을 때' 행동만 덮어쓴 뒤 PPO 로 이어 학습한다.

왜: 정지 벌점·탐색 보너스는 "걸렸을 때 C 를 쓸어라"를 배우라는 신호지만, 포화된 정책은 그 행동을 한 번도 안 해 보니
    보상을 받을 기회가 없다 (탐색 잡음 0.8 cm 로는 6 cm 떨어진 풀리는 C 에 못 닿는다).  그래서 학습 전에 한 번
    보여 준다.  stall_oracle 과 같은 쓸기(가까운 경계 → 먼 경계, 두 로버가 모두 2 cm 전진하면 정책에게 반환)를
    학습 지형(seed 0~999, mix 0.3, rms 18~26)에서 돌리며, 쓸기 중인 스텝은 (관측, 오라클 행동), 나머지 스텝은
    (관측, 정책 자신의 행동)을 모아 평균 행동만 지도 학습한다.  정책의 평상시 행동은 자기 행동을 과녁으로 쓰니
    그대로 남고(망각 방지), 걸린 상태의 행동만 "쓸기"로 바뀐다.  log_std 는 고정(탐색 폭 보존), 가치망은 손대지 않는다.

    최종 제어기는 신경망 하나다.  오라클은 학습 때만 쓰는 교사이고 평가·배포에는 없다.  논문에는
    "오라클 쓸기 궤적으로 모방 초기화한 뒤 PPO 미세조정 (RL with demonstrations)" 으로 적는다.

    python bc_warmstart.py models/ppo_stall2_best.zip --out models/ppo_stall2_bc.zip
    python train_ppo.py --resume models/ppo_stall2_bc.zip --steps 600000 --mix 0.3 --ent 0.01 --spec \\
           --stall_pen 0.3 --stall_move_bonus 0.3 --stall_obs --act_margin 2.0 --T 25 --tag stall4

출력: 모방 전후의 (a) 쓸기 스텝 행동 오차, (b) 평상시 스텝 행동 오차(망각 점검), (c) 학습 지형 20개에서 오라클 없이
      정책 혼자 돌렸을 때 정지 횟수·경계 정지 비율·주행거리 (전/후).
"""
import argparse, os, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--out",      type=str, default=None)
p.add_argument("--episodes", type=int, default=160, help="오라클 포함 롤아웃 에피소드 수 (학습 지형)")
p.add_argument("--T",        type=float, default=25.0)
p.add_argument("--mix",      type=float, default=0.3)
p.add_argument("--rms",      type=str, default="18,26")
p.add_argument("--hist",     type=int, default=40)
p.add_argument("--epochs",   type=int, default=30)
p.add_argument("--lr",       type=float, default=1e-4)
p.add_argument("--anchor",   type=float, default=1.0, help="쓸기 스텝 1개당 섞는 평상시 스텝 수 (망각 방지)")
p.add_argument("--stall_s",  type=float, default=1.5)
p.add_argument("--check",    type=int, default=20, help="모방 전후 점검용 에피소드 수 (0 이면 생략)")
p.add_argument("--jobs",     type=int, default=None)
a = p.parse_args()
OUT = a.out or (a.model[:-9] + "_bc.zip" if a.model.endswith("_best.zip") else a.model[:-4] + "_bc.zip")

_FL, _model = None, None


def _load():
    global _FL, _model
    import lunar_env as L
    if _FL is None:
        _FL = L.flags_from_model(a.model, a.hist)
    if _model is None:
        from stable_baselines3 import PPO
        _model = PPO.load(a.model, device="cpu")
    return _FL, _model


def _act_of(env, C):
    return np.array([2 * (np.clip(C, env.cmin, env.cmax) - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)


def _env(seed):
    import lunar_env as L
    FL, _ = _load()
    rms = tuple(float(x) for x in a.rms.split(","))
    env = L.LunarLinkEnv(terrain="mix" if a.mix > 0 else "fbm", mix_p=a.mix, seeds=(0, 1000), rms_range=rms,
                         T=a.T, hist=a.hist, **FL)
    env.reset(seed=seed)
    return env


def rollout(seed, use_oracle=True):
    """한 에피소드.  반환 obs 배열, 실행한 행동, 오라클 플래그, 정지 통계."""
    FL, model = _load()
    env = _env(seed)
    obs, _ = env.reset()
    cmin, cmax = env.cmin, env.cmax
    xAB = lambda: (float(env.d.xpos[env.rig.bid_A][0]), float(env.d.xpos[env.rig.bid_B][0]))
    xAB_last, t_last, xAB_stall = xAB(), 0.0, None
    sweep = None
    O, A, F = [], [], []
    n_stall, n_bound, done, info = 0, 0, False, {}
    while not done:
        act_pol = model.predict(obs, deterministic=True)[0]
        if sweep is None:
            act = act_pol
        else:
            act = _act_of(env, sweep["order"][sweep["stage"]])
        O.append(obs.copy()); A.append(np.asarray(act, dtype=np.float32).ravel()); F.append(sweep is not None)
        obs, _, term, trunc, info = env.step(act); done = term or trunc
        t = env.d.time - env.t0
        C = info["C_cm"] / 100
        xA, xB = xAB()
        if (xAB_last[0] - xA) * 100 > 1.0 and (xAB_last[1] - xB) * 100 > 1.0:
            xAB_last, t_last = (xA, xB), t
        if sweep is not None:
            if (xAB_stall[0] - xA) * 100 > 2.0 and (xAB_stall[1] - xB) * 100 > 2.0:
                sweep = None; continue
            tgt = sweep["order"][sweep["stage"]]
            if abs(C - tgt) < 0.005:
                if sweep["arrived"] is None:
                    sweep["arrived"] = t
                elif t - sweep["arrived"] > a.stall_s:
                    sweep["stage"] += 1; sweep["arrived"] = None
                    if sweep["stage"] >= len(sweep["order"]):
                        sweep = None                      # 막다른 길: 정책에게 돌려준다
            continue
        if (t - t_last) > a.stall_s:
            n_stall += 1
            n_bound += int(min(C - cmin, cmax - C) < 0.005)
            if use_oracle:
                near, far = (cmin, cmax) if C - cmin < cmax - C else (cmax, cmin)
                sweep = dict(stage=0, order=[near, far], arrived=None); xAB_stall = (xA, xB)
            else:
                t_last = t                                # 오라클 없이: 1.5 s 마다 다시 센다 (정지 '지속' 횟수)
    return dict(obs=np.array(O, dtype=np.float32), act=np.array(A, dtype=np.float32), orc=np.array(F, dtype=bool),
                n_stall=n_stall, n_bound=n_bound, dist=info["episode_dist_cm"])


def _job_collect(seed):
    return rollout(seed, use_oracle=True)


def _job_check(args):
    seed, path = args
    global _model
    from stable_baselines3 import PPO
    _load(); _model = PPO.load(path, device="cpu")
    r = rollout(seed, use_oracle=False)
    return dict(n_stall=r["n_stall"], n_bound=r["n_bound"], dist=r["dist"])


def check(path, seeds, pool):
    rs = pool.map(_job_check, [(s, path) for s in seeds])
    ns = sum(r["n_stall"] for r in rs); nb = sum(r["n_bound"] for r in rs)
    return ns / len(rs), (nb / ns if ns else 0.0), float(np.mean([r["dist"] for r in rs]))


if __name__ == "__main__":
    import multiprocessing as mp, torch
    ctx = mp.get_context("spawn")                       # 부모가 torch 를 든 채 fork 하면 멈춘다
    t0 = time.time()
    seeds = list(range(5000, 5000 + a.episodes))
    chk = list(range(6000, 6000 + a.check))
    with ctx.Pool(a.jobs or max(1, mp.cpu_count())) as pool:
        if a.check:
            s0, b0, d0 = check(a.model, chk, pool)
            print(f"[모방 전] 정책 혼자 ({a.check} 에피소드, T={a.T:.0f}s): 정지 {s0:.1f}회/에피소드, 그중 경계에서 {b0*100:.0f}%, 주행 {d0:.1f} cm")
        runs = pool.map(_job_collect, seeds)
    obs = np.concatenate([r["obs"] for r in runs]); act = np.concatenate([r["act"] for r in runs])
    orc = np.concatenate([r["orc"] for r in runs])
    n_orc = int(orc.sum())
    print(f"수집: {len(runs)} 에피소드, {len(obs):,} 스텝, 쓸기 스텝 {n_orc:,} ({n_orc/len(obs)*100:.1f}%)  "
          f"오라클 포함 주행 {np.mean([r['dist'] for r in runs]):.1f} cm   ({time.time()-t0:.0f}s)")
    if n_orc < 200:
        raise SystemExit("쓸기 스텝이 너무 적습니다. --episodes 를 늘리십시오.")

    rng = np.random.default_rng(0)
    idx_orc = np.nonzero(orc)[0]
    idx_own = rng.choice(np.nonzero(~orc)[0], size=min(int(n_orc * a.anchor), int((~orc).sum())), replace=False)
    idx = np.concatenate([idx_orc, idx_own])

    from stable_baselines3 import PPO
    model = PPO.load(a.model, device="cpu")
    pol = model.policy
    obs_t = torch.as_tensor(obs[idx]); act_t = torch.as_tensor(act[idx])
    is_orc = torch.as_tensor(orc[idx])

    def mean_err(mask):
        with torch.no_grad():
            mu = pol.get_distribution(obs_t[mask]).distribution.mean
            return float((mu - act_t[mask]).abs().mean())                # 정규화 단위 (1.0 = 13 cm)
    e_orc0, e_own0 = mean_err(is_orc), mean_err(~is_orc)

    # 평균만 학습: 정책망 + 행동 헤드.  log_std, 가치망 고정.
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    n = len(idx); bs = 256
    for ep in range(a.epochs):
        perm = torch.randperm(n); tot = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            dist = pol.get_distribution(obs_t[b])
            loss = -dist.log_prob(act_t[b]).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"  epoch {ep:3d}  NLL {tot/n:.3f}")
    e_orc1, e_own1 = mean_err(is_orc), mean_err(~is_orc)
    print(f"행동 평균 오차 (정규화 단위, 1.0 = 13 cm):  쓸기 스텝 {e_orc0:.3f} → {e_orc1:.3f}    평상시 스텝 {e_own0:.3f} → {e_own1:.3f} (망각 점검, 작아야 함)")

    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    model.save(OUT)
    print(f"저장: {OUT}")

    if a.check:
        with ctx.Pool(a.jobs or max(1, mp.cpu_count())) as pool:
            s1, b1, d1 = check(OUT, chk, pool)
        print(f"[모방 후] 정책 혼자 ({a.check} 에피소드): 정지 {s1:.1f}회/에피소드 (전 {s0:.1f}), 경계 정지 {b1*100:.0f}% (전 {b0*100:.0f}%), "
              f"주행 {d1:.1f} cm (전 {d0:.1f})")
        print("  (모방만으로 주행이 조금 떨어질 수 있습니다. 쓸기는 배웠는데 '어디서 멈출지'는 PPO 가 다듬습니다. 경계 정지 비율이 떨어졌는지가 핵심입니다.)")
    print(f"총 {time.time()-t0:.0f}s")
