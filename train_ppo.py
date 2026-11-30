"""
PPO 학습 — 1D FBM 지형에서 IMU 이력만 보고 C 를 고르는 정책.

    python train_ppo.py                         # 기본: 2M 스텝, 코어 수만큼 병렬
    python train_ppo.py --steps 500000 --tag quick
    python train_ppo.py --envs 4 --hist 20      # 관측 이력 절제실험용

출력
    models/ppo_<tag>.zip           최종 모델
    models/ppo_<tag>_best.zip      평가 지형에서 최고 성능 모델 (이걸 쓰십시오)
    models/ckpt_<tag>/             10만 스텝마다 체크포인트
    logs/<tag>/                    tensorboard + progress.csv

중단 후 이어서 학습 / 미세조정
    python train_ppo.py --resume models/ppo_<tag>.zip --steps 1000000
    python train_ppo.py --resume models/ppo_spec_best.zip --steps 600000 --mix 0.3 --ent 0.005 --spec --stall_pen 0.3 --tag stall
        (4차: 3차 모델에서 출발해 정지 벌점만 추가. 관측 크기 같음 → 2 시간이면 됨)
    python train_ppo.py --steps 2000000 --mix 0.3 --ent 0.005 --spec --stall_pen 0.3 --cstar_obs --tag hybrid
        (5차: 추정기 출력을 관측에 추가. 관측 크기 바뀌어 처음부터. results/cstar_amp5_T15.csv 필요)
    python train_ppo.py --steps 2000000 --terrain sine_switch --ent 0.005 --spec --stall_pen 0.3 --tag sinesw
        (6차: λ 가 바뀌는 사인 전용 학습. "RL 이 λ→C 사상을 배우는가" 직접 시험. 평가는 response_curve + eval --terrain sine_switch)
    python train_ppo.py --widen_from models/ppo_stall_best.zip --steps 600000 --mix 0.3 --ent 0.005 --spec --stall_pen 0.3 --stall_obs --act_margin 2.0 --tag stall2
        (4차 재시도: 정지 시간 입력 + 행동 포화 방지. 4차 가중치에서 출발. 2 시간)
    python train_ppo.py --resume models/ppo_stall2_best.zip --steps 600000 --mix 0.3 --ent 0.01 --spec --stall_pen 0.3 --stall_move_bonus 0.3 --stall_obs --act_margin 2.0 --T 25 --tag stall3
        (4차 3번째: 걸린 상태에서 새 C 에 닿으면 보너스 + 탐색 폭 확대 + 25 s 에피소드. 3 시간)
    python train_ppo.py --resume models/ppo_stall3_best.zip --steps 600000 --mix 0.3 --ent 0.01 --spec --stall_pen 0.3 --stall_move_bonus 0.3 --stall_bonus_mode seek --stall_obs --act_margin 2.0 --T 25 --tag stall5
        (4차 5번째: seek 보너스. stall3 가 한쪽으로만 쓸고 경계에 앉는 맹점(되돌아오는 길에 보상 0)을 메운다. 3 시간)
    python train_ppo.py --widen_from models/ppo_stall_best.zip --steps 600000 --mix 0.3 --ent 0.005 --spec --stall_pen 0.3 --cstar_obs --tag stall_hybrid
        (4차 + 추정기: 4차 가중치를 복사하고 λ 입력 3칸만 새로 배움. 관측 크기가 달라도 됨. 2 시간)

학습 시간 감: 환경 1개가 약 50 스텝/s. 8코어면 약 400 스텝/s → 1M 스텝에 40분.
"""
import argparse, os, time, multiprocessing as mp
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--steps",  type=int,   default=2_000_000)
p.add_argument("--envs",   type=int,   default=None, help="병렬 환경 수. 생략 시 코어 수")
p.add_argument("--tag",    type=str,   default="fbm1d")
p.add_argument("--hist",   type=int,   default=40,   help="관측 이력 프레임 수 (50ms 단위)")
p.add_argument("--lam0",   type=float, default=0.25)
p.add_argument("--rms",    type=str,   default="18,26", help="학습 RMS 경사 범위 [deg]")
p.add_argument("--T",      type=float, default=15.0)
p.add_argument("--dc_pen", type=float, default=0.05)
p.add_argument("--lr",     type=float, default=3e-4)
p.add_argument("--seed",   type=int,   default=0)
p.add_argument("--resume", type=str,   default=None)
p.add_argument("--eval_every", type=int, default=50_000)
p.add_argument("--mix",    type=float, default=0.0,
               help="학습 지형 중 단일 사인 비율 (0=FBM만, 0.3 권장). λ 는 12~34cm 무작위")
p.add_argument("--terrain", type=str, default=None, choices=[None, "fbm", "mix", "sine_switch"],
               help="학습 지형을 직접 지정. 생략 시 --mix>0 이면 mix, 아니면 fbm. sine_switch = λ 전환 사인 전용 (6차)")
p.add_argument("--spec",   action="store_true",
               help="관측에 스펙트럼 특징(대역 로그파워 5 + 지배 파장) 추가. 지각=푸리에, 제어=학습")
p.add_argument("--ent",    type=float, default=0.0,
               help="엔트로피 계수. 0.005 정도면 행동 분포가 경계값으로 무너지는 걸 완화")
p.add_argument("--stall_pen", type=float, default=0.0,
               help="(4차) 1 s 넘게 전진이 없으면 매 스텝 벌점. 0.3 권장 (10 s 멈추면 −60 ≈ 60 cm 손해)")
p.add_argument("--stall_obs", action="store_true",
               help="(4차) 관측에 '마지막 전진 후 지난 시간' 1칸 추가. --resume 과는 같이 못 씀 (관측 크기 바뀜)")
p.add_argument("--cstar_obs", action="store_true",
               help="(5차) 관측에 추정기 출력 3칸 추가 [유효, C*(λ̂), conf]. results/cstar_amp5_T15.csv 필요")
p.add_argument("--act_margin", type=float, default=0.0,
               help="행동 공간을 ±(1+m) 로 넓히고 1 을 넘는 만큼 벌점(--sat_pen). 경계 포화 방지. 2.0 권장")
p.add_argument("--sat_pen", type=float, default=0.5, help="행동이 경계(±1)를 넘은 양에 대한 스텝당 벌점")
p.add_argument("--stall_bonus_mode", type=str, default="novelty", choices=["novelty", "seek"],
               help="novelty = 새 C 에 닿은 만큼만, seek = novelty + 안 가 본 C 쪽으로 다가간 만큼(되돌아오는 길에도 보상, 왕복은 0)")
p.add_argument("--stall_move_bonus", type=float, default=0.0,
               help="걸린 상태에서 C 를 움직이면 스텝당 최대 이만큼 보너스 (방향 무관). stall_pen 과 같은 값이면 '움직이면 공짜'")
p.add_argument("--widen_from", type=str, default=None,
               help="관측이 더 작은 모델에서 가중치를 복사해 시작 (새 입력 칸의 가중치는 0). 예: 4차 모델 + --cstar_obs")
a = p.parse_args()
EXTRA = dict(stall_pen=a.stall_pen, stall_obs=a.stall_obs, cstar_obs=a.cstar_obs,
             act_margin=a.act_margin, sat_pen=a.sat_pen, stall_move_bonus=a.stall_move_bonus,
             stall_bonus_mode=a.stall_bonus_mode)


def make_train_env(rank):
    def _f():
        import lunar_env as L
        rms = tuple(float(x) for x in a.rms.split(","))
        env = L.LunarLinkEnv(terrain=a.terrain or ("mix" if a.mix > 0 else "fbm"), mix_p=a.mix,
                             seeds=(0, 1000), rms_range=rms,
                             lam0=a.lam0, T=a.T, hist=a.hist, dC_penalty=a.dc_pen,
                             spec=a.spec, **EXTRA)
        env.reset(seed=a.seed * 1000 + rank)
        return env
    return _f


def make_eval_env():
    def _f():
        import lunar_env as L
        env = L.LunarLinkEnv(terrain="fbm", seeds=list(range(2000, 2020)),
                             rms_range=(22.0, 22.0), lam0=a.lam0, T=a.T,
                             hist=a.hist, dC_penalty=a.dc_pen, spec=a.spec, **EXTRA)
        env.reset(seed=12345)
        return env
    return _f


if __name__ == "__main__":
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure

    # tensorboard 는 있으면 쓰고 없으면 CSV 만 남긴다 (logs/<tag>/progress.csv)
    try:
        import tensorboard  # noqa
        tb_dir = f"logs/{a.tag}"
    except ImportError:
        tb_dir = None

    n_envs = a.envs or max(1, mp.cpu_count())
    os.makedirs("models", exist_ok=True); os.makedirs("logs", exist_ok=True)
    print(f"envs={n_envs}  steps={a.steps:,}  hist={a.hist}  lam0={a.lam0}  "
          f"rms={a.rms}  T={a.T}s  dC_pen={a.dc_pen}  mix={a.mix}  ent={a.ent}  spec={a.spec}  "
          f"stall_pen={a.stall_pen}  move_bonus={a.stall_move_bonus}({a.stall_bonus_mode})  stall_obs={a.stall_obs}  cstar_obs={a.cstar_obs}  act_margin={a.act_margin}  "
          f"terrain={a.terrain or ('mix' if a.mix > 0 else 'fbm')}  tag={a.tag}")
    if a.resume:
        import lunar_env as L
        fl = L.flags_from_model(a.resume, a.hist)
        want = dict(spec=a.spec, stall_obs=a.stall_obs, cstar_obs=a.cstar_obs, act_margin=a.act_margin)
        if fl != want:
            raise SystemExit(f"--resume 모델의 관측 플래그 {fl} 와 지금 지정한 {want} 가 다릅니다. "
                             f"관측 크기가 바뀌면 이어서 학습할 수 없습니다 (처음부터 학습하거나 플래그를 맞추십시오).")

    venv = SubprocVecEnv([make_train_env(i) for i in range(n_envs)]) \
        if n_envs > 1 else DummyVecEnv([make_train_env(0)])
    eval_env = DummyVecEnv([lambda: Monitor(make_eval_env()())])

    # 롤아웃 길이: 환경당 256 스텝 → 8 코어면 2048 스텝 (약 7 에피소드)
    n_steps = 256
    if a.resume:
        model = PPO.load(a.resume, env=venv, tensorboard_log=tb_dir, seed=a.seed)        
        model.ent_coef = a.ent                       # 이어 학습에서도 지정한 엔트로피 계수를 쓴다
        print(f"resumed from {a.resume}  (ent_coef={a.ent})")
    elif a.widen_from:
        # 관측이 작은 모델(예: 4차, 206) → 큰 관측(예: +cstar 3칸, 209). 첫 층의 새 열만 0 으로 두고 나머지는 복사.
        # 복사 직후 정책은 옛 모델과 똑같이 행동하고, 학습하면서 새 칸을 쓰는 법을 배운다.
        import torch
        old = PPO.load(a.widen_from, device="cpu")
        model = PPO("MlpPolicy", venv, verbose=1, seed=a.seed,
                    learning_rate=a.lr, n_steps=n_steps,
                    batch_size=min(256, n_steps * n_envs),
                    n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=a.ent, vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                    tensorboard_log=tb_dir)
        sd_old, sd_new = old.policy.state_dict(), model.policy.state_dict()
        n_old, n_new = old.observation_space.shape[0], model.observation_space.shape[0]
        assert n_new >= n_old, f"새 관측({n_new})이 옛 관측({n_old})보다 작습니다"
        copied, widened = 0, []
        with torch.no_grad():
            for k, v_old in sd_old.items():
                v_new = sd_new[k]
                if v_old.shape == v_new.shape:
                    sd_new[k] = v_old.clone(); copied += 1
                elif v_old.dim() == 2 and v_old.shape[0] == v_new.shape[0] and v_old.shape[1] == n_old and v_new.shape[1] == n_new:
                    w = torch.zeros_like(v_new); w[:, :n_old] = v_old; sd_new[k] = w; widened.append(k)
                else:
                    raise RuntimeError(f"모양이 안 맞는 층: {k} {tuple(v_old.shape)} → {tuple(v_new.shape)}")
        model.policy.load_state_dict(sd_new)
        print(f"widened from {a.widen_from}: 관측 {n_old} → {n_new}, 복사 {copied} 텐서, 첫 층 확장 {widened}")
    else:
        model = PPO("MlpPolicy", venv, verbose=1, seed=a.seed,
                    learning_rate=a.lr, n_steps=n_steps,
                    batch_size=min(256, n_steps * n_envs),
                    n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=a.ent, vf_coef=0.5, max_grad_norm=0.5,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                    tensorboard_log=tb_dir)
    model.set_logger(configure(f"logs/{a.tag}", ["stdout", "csv"] + (["tensorboard"] if tb_dir else [])))

    callbacks = [
        CheckpointCallback(save_freq=max(100_000 // n_envs, 1),
                           save_path=f"models/ckpt_{a.tag}", name_prefix="ppo"),
        EvalCallback(eval_env, best_model_save_path=f"models/best_{a.tag}",
                     log_path=f"logs/{a.tag}", eval_freq=max(a.eval_every // n_envs, 1),
                     n_eval_episodes=20, deterministic=True, render=False),
    ]

    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=callbacks,
                reset_num_timesteps=a.resume is None, progress_bar=False)
    el = time.time() - t0

    model.save(f"models/ppo_{a.tag}.zip")
    best = f"models/best_{a.tag}/best_model.zip"
    if os.path.exists(best):
        import shutil; shutil.copy(best, f"models/ppo_{a.tag}_best.zip")
    print(f"\n학습 완료: {a.steps:,} 스텝, {el/60:.1f} 분 ({a.steps/el:.0f} 스텝/s)")
    print(f"저장: models/ppo_{a.tag}.zip  /  models/ppo_{a.tag}_best.zip")
    print(f"다음: python eval_policy.py models/ppo_{a.tag}_best.zip")
    venv.close(); eval_env.close()
