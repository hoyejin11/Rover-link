"""
학습된 정책을 뷰어로 보기 / 영상으로 녹화하기 — C 가 지형에 따라 조절되는지 눈으로 확인.

    python view_policy.py models/ppo_spec_best.zip --spec                        # FBM seed 2002, 실시간 뷰어
    python view_policy.py models/ppo_spec_best.zip --spec --seed 2010 --speed 0.5  # 다른 지형, 0.5 배속(느리게)
    python view_policy.py models/ppo_spec_best.zip --spec --terrain sine --lam 0.20 # 사인 지형
    python view_policy.py models/ppo_spec_best.zip --spec --terrain fbm2d --seed 3000 # 2D 울퉁불퉁 (평가 seed 3000~3049), 비스듬한 카메라
    python view_policy.py models/ppo_spec_best.zip --spec --fixed 32              # 같은 지형을 고정 C=32 로 (비교용)
    python view_policy.py models/ppo_spec_best.zip --spec --record                # 뷰어 대신 mp4 저장 (figures/)
    python view_policy.py models/ppo_spec_best.zip --spec --record --fixed 32 --side_by_side   # RL | 고정 C 나란히
    python view_policy.py models/ppo_spec_best.zip --terrain fbm2d --seed 3027 --T 60 --record --vs models/ppo_stall4_best.zip \
           --labels "run 3: parks at C=44,run 4: escapes"                                      # 정책 | 정책 나란히
    python view_policy.py models/ppo_stall4_best.zip --terrain fbm2d --seed 3006 --T 15 --record --vs single \
           --labels "pair, adaptive C (RL),single rover (no link)"                              # 쌍 | 로버 한 대 나란히
           (로버 한 대 = 쌍의 로버 하나 그대로. 링크 없음, 바퀴 지령은 쌍과 같은 상시 최대 토크, 학습할 것이 없다.
            출발점은 쌍의 앞 로버 자리 -C0/2. 지형·seed 동일. single_rover.py 와 같은 설정.  --steer 3 을 주면 방향 유지 판)

뷰어: 카메라가 로버를 따라가고, 콘솔에 1 초마다 t / 주행거리 / 현재 C / 목표 C / 피치 가 찍힌다.
녹화: 화면 왼쪽 위에 C, 목표 C, 주행거리, 속도가 겹쳐 나온다.  pip install imageio imageio-ffmpeg pillow
"""
import argparse, os, time
import numpy as np
import mujoco

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--terrain", type=str, default="fbm", choices=["fbm", "fbm2d", "sine", "sine_switch"])
p.add_argument("--seed",  type=int,   default=2002)
p.add_argument("--rms",   type=float, default=22.0)
p.add_argument("--lam0",  type=float, default=0.25)
p.add_argument("--lam",   type=float, default=0.20, help="사인 지형 파장 [m]")
p.add_argument("--amp",   type=float, default=0.05, help="사인 진폭 peak-to-peak [m]")
p.add_argument("--C0",    type=float, default=32.0, help="출발 C [cm]")
p.add_argument("--T",     type=float, default=15.0)
p.add_argument("--hist",  type=int,   default=40)
p.add_argument("--spec",  action="store_true")
p.add_argument("--mu",    type=float, default=1.2)
p.add_argument("--fixed", type=float, default=None, help="정책 대신 이 고정 C [cm] 로 달린다")
p.add_argument("--unstick", action="store_true", help="정지 탈출 규칙(unstick.py)을 RL 위에 얹는다")
p.add_argument("--speed", type=float, default=1.0,  help="재생 배속 (뷰어/영상 모두)")
p.add_argument("--record", action="store_true",     help="뷰어 대신 mp4 로 저장")
p.add_argument("--side_by_side", action="store_true", help="--record 와 함께: 왼쪽 RL, 오른쪽 --fixed C")
p.add_argument("--vs", type=str, default=None, help="--record 와 함께: 왼쪽 model, 오른쪽 이 모델 (정책 대 정책). 예: --vs models/ppo_stall4_best.zip.  'single' 이면 오른쪽에 로버 한 대(링크 없음)")
p.add_argument("--steer", type=float, default=0.0, help="--vs single 과 함께: 한 대의 방향 유지 P 이득 (0 = 조향 없음, 3 = single_rover.py --steer 3 과 동일)")
p.add_argument("--labels", type=str, default=None, help="--vs 와 함께 왼쪽,오른쪽 라벨. 예: \"run 3 (no escape),run 4 (escape learned)\"")
p.add_argument("--fps",   type=int,   default=20)
p.add_argument("--width",  type=int,   default=960)
p.add_argument("--height", type=int,   default=540)
p.add_argument("--out",   type=str,   default=None)
p.add_argument("--azimuth",   type=float, default=None, help="카메라 방위각 [deg]. 기본: 1D 90(옆), 2D 135(비스듬히)")
p.add_argument("--elevation", type=float, default=None, help="카메라 고도각 [deg]. 기본: 1D -18, 2D -30")
p.add_argument("--distance",  type=float, default=None, help="카메라 거리 [m]. 기본 0.75 (2D 0.9)")
a = p.parse_args()
AZ   = a.azimuth   if a.azimuth   is not None else (135.0 if a.terrain == "fbm2d" else 90.0)
ELEV = a.elevation if a.elevation is not None else (-30.0 if a.terrain == "fbm2d" else -18.0)
DIST = a.distance  if a.distance  is not None else (0.9 if a.terrain == "fbm2d" else 0.75)

import lunar_env as L
import rover_dyn as D
FL = L.flags_from_model(a.model, a.hist)          # 모델 관측 크기에서 자동 (--spec 안 써도 됨)
print(f"모델 관측 플래그: {FL}")


def make_env(fl=None):
    fl = FL if fl is None else fl
    if a.terrain == "sine":
        env = L.LunarLinkEnv(terrain="sine", fixed_lam=a.lam, fixed_amp=a.amp, T=a.T, hist=a.hist,
                             C0=a.C0 / 100, mu=a.mu, **fl)
    else:
        env = L.LunarLinkEnv(terrain=a.terrain, seeds=[a.seed], rms_range=(a.rms, a.rms), lam0=a.lam0,
                             T=a.T, hist=a.hist, C0=a.C0 / 100, mu=a.mu, **fl)
    env.reset(seed=a.seed)
    obs, _ = env.reset()
    return env, obs


class Runner:
    """env 하나 + 행동 선택기. step() 마다 50 ms 진행.  model_path 를 주면 그 모델(관측 플래그도 그 모델 것)."""
    def __init__(self, fixed=None, label="", model_path=None):
        mp_ = model_path or a.model
        fl = FL if model_path is None else L.flags_from_model(model_path, a.hist)
        self.env, self.obs = make_env(fl)
        self.fixed, self.label, self.done = fixed, label, False
        self.model = None
        if fixed is None:
            from stable_baselines3 import PPO
            self.model = PPO.load(mp_, device="cpu")
            assert self.model.observation_space.shape == self.env.observation_space.shape, \
                f"관측 크기 불일치: 모델 {self.model.observation_space.shape} vs 환경 {self.env.observation_space.shape}  (--spec 여부 확인)"
        self.info = {}
        self.C_log, self.t_log = [], []
        self.u = None
        if fixed is None and a.unstick:
            from unstick import Unstick
            self.u = Unstick(self.env); self.label += " + unstick"

    def step(self):
        if self.done:
            return
        if self.fixed is None:
            act, _ = self.model.predict(self.obs, deterministic=True)
            if self.u is not None:
                act = self.u.act(act, self.info, self.env.d.time - self.env.t0)
        else:
            act = np.array([2 * (self.fixed / 100 - self.env.cmin) / (self.env.cmax - self.env.cmin) - 1], dtype=np.float32)
        self.obs, _, term, trunc, self.info = self.env.step(act)
        self.done = term or trunc
        self.C_log.append(self.info["C_cm"]); self.t_log.append(self.env.d.time - self.env.t0)

    @property
    def t(self): return self.env.d.time - self.env.t0
    @property
    def pitch(self): return D.pitch_deg(self.env.d, self.env.rig)
    @property
    def com_x(self): return D.com_x(self.env.d, self.env.rig)
    @property
    def com_y(self): return float((self.env.d.xpos[self.env.rig.bid_A][1] + self.env.d.xpos[self.env.rig.bid_B][1]) / 2)


class SingleRunner:
    """로버 한 대 (링크 없음, single_sim.SingleSim). 바퀴 지령은 쌍과 같은 상시 최대 토크라 학습할 것이 없다.
    쌍의 앞 로버 자리(-C0/2)에서 출발, 같은 지형·seed. --steer 로 방향 유지 제어를 붙일 수 있다.
    녹화 루프가 쓰는 속성(env.m/d/ctrl_dt/terrain_info, step, done, info, com_x/com_y, t, pitch)만 갖춘다."""
    single = True

    def __init__(self, label="single rover (no link)"):
        from single_sim import SingleSim
        self.label, self.done, self.u, self.fixed = label, False, None, None
        self.info, self.C_log, self.t_log = {}, [], []
        self.sim = SingleSim(terrain=a.terrain, seed=a.seed, rms=a.rms, lam0=a.lam0, lam=a.lam, amp=a.amp,
                             mu=a.mu, C0_cm=a.C0, steer=a.steer, T=a.T)
        self.m, self.d, self.ctrl_dt, self.terrain_info = self.sim.m, self.sim.d, self.sim.ctrl_dt, self.sim.terrain_info
        self.env = self

    def step(self):
        if self.done:
            return
        inf = self.sim.step()
        self.info = dict(dist_cm=inf["dist_cm"], C_cm=float("nan"), target_cm=float("nan"), tilt=inf["tilt"], y=inf["y"])
        self.t_log.append(self.t)
        if self.sim.done:
            self.done = True
            self.info["episode_dist_cm"] = inf["episode_dist_cm"]
            self.info["outcome"] = inf["outcome"]

    @property
    def t(self): return self.sim.t
    @property
    def pitch(self): return self.sim.pitch
    @property
    def com_x(self): return self.sim.x
    @property
    def com_y(self): return self.sim.y


def describe(env):
    ti = env.terrain_info
    if ti["kind"] == "sine":
        return f"sine lam={ti['lam']*100:.0f} cm amp={ti['amp']*100:.0f} cm"
    if ti["kind"] == "sine_switch":
        return f"sine_switch seed={ti['seed']}  lam: " + " > ".join(f"{s_[2]*100:.0f}" for s_ in ti["segs"][:6]) + " cm"
    return f"{ti['kind']} seed={ti['seed']} rms={ti['rms']:.0f} deg"


# ============================ 뷰어 ============================
if not a.record:
    import mujoco.viewer
    run = Runner(fixed=a.fixed, label="fixed" if a.fixed else "RL")
    print(f"지형: {describe(run.env)}   {'고정 C=' + f'{a.fixed:.0f} cm' if a.fixed else 'RL 정책'}   출발 C={a.C0:.0f} cm   배속 {a.speed:g}x")
    print(f"{'t[s]':>5} {'dist[cm]':>9} {'C[cm]':>6} {'target':>7} {'pitch':>7}")
    with mujoco.viewer.launch_passive(run.env.m, run.env.d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = DIST, AZ, ELEV
        t_rep = -1.0
        while viewer.is_running() and not run.done:
            t_wall = time.time()
            run.step()
            viewer.cam.lookat[:] = [run.com_x, 0.0, 0.04]
            viewer.sync()
            if run.t - t_rep >= 1.0:
                t_rep = run.t
                if run.info:
                    flag = "  <- 탈출 규칙" if (run.u is not None and run.u.active) else ""
                    print(f"{run.t:5.1f} {run.info['dist_cm']:9.1f} {run.info['C_cm']:6.1f} {run.info['target_cm']:7.1f} {run.pitch:7.1f}{flag}")
            # 실시간 유지: 한 스텝 = 50 ms 시뮬레이션
            lag = run.env.ctrl_dt / a.speed - (time.time() - t_wall)
            if lag > 0:
                time.sleep(lag)
        C = np.array(run.C_log)
        print(f"\n끝: 주행 {run.info.get('episode_dist_cm', run.info['dist_cm']):.1f} cm   "
              f"C 평균 {C.mean():.1f} cm, 표준편차 {C.std():.1f} cm, 범위 {C.min():.1f}~{C.max():.1f} cm"
              + (f"   탈출 규칙 발동 {run.u.n_events}회" if run.u is not None else ""))
        while viewer.is_running():          # 끝나도 창은 유지
            viewer.sync(); time.sleep(0.05)
    raise SystemExit

# ============================ 녹화 ============================
import imageio
from PIL import Image, ImageDraw, ImageFont

if a.vs == "single":
    lab = (a.labels.split(",") + ["", ""])[:2] if a.labels else ["pair, adaptive C (RL)", "single rover (no link)"]
    runs = [Runner(fixed=None, label=lab[0].strip()), SingleRunner(label=lab[1].strip())]
elif a.vs:
    lab = (a.labels.split(",") + ["", ""])[:2] if a.labels else [os.path.basename(a.model).replace(".zip", ""),
                                                                   os.path.basename(a.vs).replace(".zip", "")]
    runs = [Runner(fixed=None, label=lab[0].strip()), Runner(fixed=None, label=lab[1].strip(), model_path=a.vs)]
else:
    runs = [Runner(fixed=None, label="RL (adaptive C)")] if (a.fixed is None or a.side_by_side) else []
    if a.fixed is not None:
        runs.append(Runner(fixed=a.fixed, label=f"fixed C = {a.fixed:.0f} cm"))

try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22); font2 = ImageFont.truetype("DejaVuSans.ttf", 18)
except OSError:
    font = font2 = ImageFont.load_default()

rends = []
for r in runs:
    m = r.env.m
    m.vis.map.znear = 0.01
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.width); m.vis.global_.offheight = max(m.vis.global_.offheight, a.height)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = DIST, AZ, ELEV
    rends.append((mujoco.Renderer(m, a.height, a.width), cam))


def overlay(img, r):
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    if not r.info:
        return img
    v = (r.info["dist_cm"] / r.t) if r.t > 0.5 else 0.0
    if getattr(r, "single", False):
        lines = [r.label,
                 "no link, nothing to adapt" + (f"   heading hold P={a.steer:g}" if a.steer > 0 else "   (wheels: same full torque, no steering)"),
                 f"t = {r.t:5.1f} s   x = {r.info['dist_cm']:6.1f} cm   v = {v:5.1f} cm/s",
                 f"pitch = {r.pitch:+5.1f} deg   tilt = {r.info['tilt']:4.1f} deg   y = {r.info['y']*100:+5.1f} cm"
                 + ({"flipped": "   FLIPPED", "off_course": "   OFF COURSE", "edge": "   END OF TERRAIN"}.get(r.info.get("outcome"), ""))]
    else:
        lines = [r.label + ("   [UNSTICK]" if (r.u is not None and r.u.active) else ""),
                 f"C = {r.info['C_cm']:5.1f} cm   target {r.info['target_cm']:5.1f} cm",
                 f"t = {r.t:5.1f} s   x = {r.info['dist_cm']:6.1f} cm   v = {v:5.1f} cm/s",
                 f"pitch = {r.pitch:+5.1f} deg"]
    dr.rectangle([8, 8, 470, 8 + 28 * len(lines) + 6], fill=(0, 0, 0, 160))
    for i, s in enumerate(lines):
        dr.text((16, 12 + 28 * i), s, font=font if i == 0 else font2, fill=(255, 255, 255))
    # C(t) 미니 그래프 (오른쪽 아래)
    if len(r.C_log) > 2 and not getattr(r, "single", False):
        W, H = 260, 90; x1, y1 = im.width - W - 12, im.height - H - 40
        dr.rectangle([x1, y1, x1 + W, y1 + H], fill=(0, 0, 0, 160))
        C = np.array(r.C_log); t = np.array(r.t_log)
        xs = x1 + (t / a.T) * W
        ys = y1 + H - (C - 18) / (44 - 18) * H
        dr.line(list(zip(xs.tolist(), ys.tolist())), fill=(0, 220, 255), width=2)
        dr.text((x1 + 4, y1 + 2), "C(t)  18-44 cm", font=font2, fill=(200, 200, 200))
    return np.asarray(im)


def footer(frame, env):
    im = Image.fromarray(frame); dr = ImageDraw.Draw(im)
    s = f"playback {a.speed:g}x    terrain: {describe(env)}    start C = {a.C0:.0f} cm"
    dr.rectangle([0, im.height - 30, im.width, im.height], fill=(0, 0, 0))
    dr.text((12, im.height - 26), s, font=font2, fill=(200, 200, 200))
    return np.asarray(im)


if a.vs:
    tag = os.path.basename(a.model).replace(".zip", "").replace("ppo_", "").replace("_best", "") + "_vs_" + \
          ((f"single_steer{a.steer:g}" if a.steer > 0 else "single") if a.vs == "single" else os.path.basename(a.vs).replace(".zip", "").replace("ppo_", "").replace("_best", ""))
else:
    tag = ("rl" if runs[0].fixed is None else f"fixed{runs[0].fixed:.0f}") + (f"_vs_fixed{a.fixed:.0f}" if a.side_by_side and a.fixed else "")
terr = f"sine{a.lam*100:.0f}" if a.terrain == "sine" else f"{a.terrain}{a.seed}"
out = a.out or f"figures/view_{tag}_{terr}.mp4"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
steps_per_frame = max(1, int(round(a.speed / (a.fps * runs[0].env.ctrl_dt))))   # 1x, 20fps → 1 스텝/프레임
writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=1)
nfr = 0
while not all(r.done for r in runs):
    row = []
    for r, (rend, cam) in zip(runs, rends):
        for _ in range(steps_per_frame):
            r.step()
        cam.lookat[:] = [r.com_x, getattr(r, "com_y", 0.0), 0.04]      # 2D 에서 옆으로 밀려도 화면에 남게
        rend.update_scene(r.env.d, camera=cam)
        row.append(overlay(rend.render(), r))
    frame = np.concatenate(row, axis=1) if len(row) > 1 else row[0]
    writer.append_data(footer(frame, runs[0].env))
    nfr += 1
    if nfr % (a.fps * 2) == 0:
        print(f"  {runs[0].t:5.1f} s / {a.T:.0f} s", flush=True)
writer.close()
for r in runs:
    if getattr(r, "single", False):
        print(f"{r.label}: 주행 {r.info.get('episode_dist_cm', r.info['dist_cm']):.1f} cm   끝: {r.info.get('outcome', '')}")
        continue
    C = np.array(r.C_log)
    print(f"{r.label}: 주행 {r.info.get('episode_dist_cm', r.info['dist_cm']):.1f} cm   C 평균 {C.mean():.1f}, 표준편차 {C.std():.1f}, 범위 {C.min():.1f}~{C.max():.1f} cm")
print(f"saved: {out}   ({nfr} frames, {nfr/a.fps:.1f} s)")
