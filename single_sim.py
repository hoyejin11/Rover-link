"""
로버 한 대 시뮬레이션 (링크 없음) — single_rover.py(평가)와 view_policy.py --vs single(영상)이 같이 쓴다.

쌍(rover_dyn)의 로버 하나를 그대로 떼어 낸 것: 몸통 12×10×4 cm, 바퀴 4개(반경 3.5 cm, 축간 9 cm), 같은 기어·마찰.
바퀴 지령은 쌍과 같은 상시 최대 토크(R.DRIVE)라 학습할 것이 없다.  선택적으로 방향 유지 제어(steer)를 붙인다.

같은 지형(seed·RMS·λ0 동일), 출발점은 쌍의 앞 로버 자리 -C0/2.
스폰 높이는 로버 발자국 아래 지형 최고점 바로 위 (쌍처럼 지형 전체 최고점 14 cm 에서 떨어뜨리면 한 대는 착지 때 구르거나 요가 틀어진다).

끝나는 조건과 분류
  flipped    : 기울기 > flip_deg (코스 안에서)
  off_course : |y| > y_edge  (좌우 요철에서 요가 틀어져 코스를 벗어남. 지형 폭은 ±0.6 m 라 그 밖은 낭떠러지)
  edge       : |x| > edge_m  (지형 끝)
  time       : T 초

방향 유지(steer=K>0): 요각 ψ 를 0 으로(또는 중심선 복귀를 위해 ψ_ref = clip(ky·y, ±15°)) 되돌리는 P 제어.
  +y 쪽 바퀴 u = clip(-1 + K(ψ-ψ_ref), -1, 1),  -y 쪽 바퀴 u = clip(-1 - K(ψ-ψ_ref), -1, 1)
  (+y 쪽 바퀴가 전진 추력을 내면 반시계 토크. 그쪽 추력을 줄이면 시계 방향으로 돈다.)
"""
import numpy as np
import mujoco
import rover_model as R
import rover_dyn as D
import terrain_random as TR


def build_xml_single(elev, gear, g, mu, x0, ny, z0):
    asset = (f'<asset><hfield name="terr" nrow="{ny}" ncol="{R.HF_NX}" '
             f'size="{R.HF_LX} {R.HF_LY} {elev} 0.05"/></asset>')
    terr = ('<geom type="hfield" hfield="terr" pos="0 0 0" '
            f'rgba="0.55 0.54 0.52 1" friction="{mu} 0.01 0.001"/>')
    body = (f'<body name="rover_A" pos="{x0} 0 {z0}"><freejoint/>'
            f'<geom type="box" size="{R.BL/2} {R.BW/2} {R.BH/2}" density="500" rgba="0.20 0.60 0.35 1"/>'
            f'{D._wheels("A", mu)}</body>')
    return f"""
<mujoco model="luna-single">
  <option timestep="0.0005" gravity="0 0 -{g}"/>
  <default><geom solref="0.008 1" solimp="0.9 0.95 0.001" friction="1.0 0.01 0.001"/></default>
  <visual>
    <headlight ambient="0.05 0.05 0.06" diffuse="0.10 0.10 0.10" specular="0.0 0.0 0.0"/>
    <rgba haze="0 0 0 0"/>
    <map shadowclip="2" shadowscale="1.2"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset><texture name="sky" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0" width="8" height="8"/></asset>
  {asset}
  <worldbody>
    <light pos="2 -1.2 0.5" dir="-0.80 0.48 -0.36" directional="true" castshadow="true"
           diffuse="1.15 1.12 1.05" specular="0.15 0.15 0.15"/>
    {terr}{body}
  </worldbody>
  <actuator>{D._motors("A", gear)}</actuator>
</mujoco>"""


def make_terrain(terrain, seed, rms, lam0=0.25, lam=0.20, amp=0.05):
    """(Z[ny, HF_NX] 0~1, elev[m], ny, info).  LunarLinkEnv._build 와 같은 호출."""
    if terrain == "fbm":
        row, elev = TR.fbm_row(seed=seed, lam0=lam0, rms_deg=rms)
        ny = R.HF_NY
        return np.tile(row, (ny, 1)), elev, ny, dict(kind="fbm", seed=seed, rms=rms)
    if terrain == "fbm2d":
        ny = 400
        Z, elev = TR.fbm2d_field(seed=seed, rms_deg=rms, ny=ny, lam0=lam0)
        return Z, elev, ny, dict(kind="fbm2d", seed=seed, rms=rms)
    if terrain == "sine":
        modes = [(lam, amp, 0.0)]
        ny = R.HF_NY
        return np.tile(R.terrain_row(modes), (ny, 1)), R.amp_total(modes), ny, dict(kind="sine", lam=lam, amp=amp)
    raise ValueError(f"지원하지 않는 지형: {terrain}")


class SingleSim:
    def __init__(self, terrain="fbm", seed=0, rms=22.0, lam0=0.25, lam=0.20, amp=0.05,
                 mu=1.2, g=9.81, C0_cm=32.0, x0=None, steer=0.0, ky=0.5,
                 y_edge=0.5, flip_deg=60.0, edge_m=3.6, settle=1.0, T=15.0, ctrl_dt=0.05):
        Z, elev, ny, self.terrain_info = make_terrain(terrain, seed, rms, lam0, lam, amp)
        self.x_start = -C0_cm / 200.0 if x0 is None else x0
        # 스폰 높이: 로버 발자국(x0±8 cm, y±7.5 cm) 아래 지형의 최고점 + 바퀴 반경 + 몸통 반높이 + 5 mm.
        # (중심점 높이로 놓으면 경사면에서 몸통이 지형을 파고들어 튕겨 나가며 구른다)
        xs = np.linspace(-R.HF_LX, R.HF_LX, R.HF_NX); ys = np.linspace(-R.HF_LY, R.HF_LY, ny)
        cols = np.abs(xs - self.x_start) <= (R.WX + R.WR)
        rows = np.abs(ys) <= (R.WY + R.WW)
        z_terr = float(Z[np.ix_(rows, cols)].max()) * elev
        z0 = z_terr + R.WR + R.BH / 2 + 0.005
        gear = R.GEAR * g / 9.81
        self.m = mujoco.MjModel.from_xml_string(build_xml_single(elev, gear, g, mu, self.x_start, ny, z0))
        self.m.hfield_data[:] = np.asarray(Z, dtype=np.float32).ravel()
        self.d = mujoco.MjData(self.m)
        self.bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "rover_A")
        self.act_py = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("m_A0", "m_A2")]  # +y 쪽
        self.act_my = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ("m_A1", "m_A3")]  # -y 쪽
        self.steer, self.ky = steer, ky
        self.y_edge, self.flip_deg, self.edge_m = y_edge, flip_deg, edge_m
        self.T_sim, self.ctrl_dt = T * (9.81 / g), ctrl_dt
        self.n_sub = int(round(ctrl_dt / self.m.opt.timestep))
        mujoco.mj_forward(self.m, self.d)
        while self.d.time < settle:
            mujoco.mj_step(self.m, self.d)
        self.t0 = self.d.time
        self.x0 = float(self.d.xpos[self.bid][0])
        self.x_last, self.t_last = self.x0, 0.0
        self.done, self.outcome = False, "time"
        self.ymax = 0.0
        self.info = {}

    # ---- 상태 ----
    @property
    def t(self): return self.d.time - self.t0
    @property
    def x(self): return float(self.d.xpos[self.bid][0])
    @property
    def y(self): return float(self.d.xpos[self.bid][1])
    @property
    def dist_cm(self): return (self.x0 - self.x) * 100
    @property
    def tilt(self): return float(R.tilt_deg(self.d, "rover_A"))
    @property
    def pitch(self):
        Rm = self.d.xmat[self.bid].reshape(3, 3)
        return float(np.degrees(np.arcsin(np.clip(-Rm[2, 0], -1.0, 1.0))))
    @property
    def yaw(self):
        Rm = self.d.xmat[self.bid].reshape(3, 3)
        return float(np.arctan2(Rm[1, 0], Rm[0, 0]))

    # ---- 한 제어 스텝 (50 ms) ----
    def step(self):
        if self.done:
            return self.info
        if self.steer > 0:
            psi_ref = float(np.clip(self.ky * self.y, -0.26, 0.26))      # 중심선 복귀: y>0 이면 ψ>0 (−x 진행 시 −y 로 이동)
            e = self.yaw - psi_ref
            self.d.ctrl[:] = R.DRIVE
            for a_ in self.act_py: self.d.ctrl[a_] = float(np.clip(-1.0 + self.steer * e, -1.0, 1.0))
            for a_ in self.act_my: self.d.ctrl[a_] = float(np.clip(-1.0 - self.steer * e, -1.0, 1.0))
        else:
            self.d.ctrl[:] = R.DRIVE
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        t, x, y = self.t, self.x, self.y
        self.ymax = max(self.ymax, abs(y))
        if (self.x_last - x) * 100 > 1.0:
            self.x_last, self.t_last = x, t
        tilt = self.tilt
        if abs(y) > self.y_edge:
            self.done, self.outcome = True, "off_course"
        elif tilt > self.flip_deg:
            self.done, self.outcome = True, "flipped"
        elif abs(x) > self.edge_m:
            self.done, self.outcome = True, "edge"
        elif t >= self.T_sim:
            self.done, self.outcome = True, "time"
        self.info = dict(dist_cm=self.dist_cm, tilt=tilt, y=y, t=t)
        if self.done:
            self.info.update(episode_dist_cm=self.dist_cm, outcome=self.outcome,
                             stuck_end=int(self.outcome == "time" and (t - self.t_last) >= 3.0),
                             t_last_prog_s=self.t_last, ymax=self.ymax)
        return self.info

    def run(self):
        while not self.done:
            self.step()
        return self.info
