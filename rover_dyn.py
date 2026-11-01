"""
luna-link : C 가변 모델 (RL 용)
================================

rover_model.py 와의 차이 — 딱 하나, 연결 방식입니다.

  rover_model.py (고정 C)
      로버 A, B 를 각각 자유물체로 띄우고 <equality><weld> 로 묶음.
      weld 는 상대 위치 6자유도를 모두 고정 → C 가 상수.

  rover_dyn.py (가변 C)
      로버 B 를 로버 A 의 자식 바디로 넣고 x 방향 slide 조인트로 연결.
      상대 회전은 여전히 0 (강체 쌍 가정 유지), x 방향만 1자유도.
      그 조인트 길이가 곧 C 이고, position 액추에이터로 지령합니다.

바뀌는 것
  - C 가 런타임 변수. d.ctrl[rig.act_link] = 목표 C [m]
  - 액추에이터 힘을 "링크 힘" 센서로 관측에 쓸 수 있음 (link_force)
  - 자유도 20 → 15 (weld 제약 6개 사라짐). 제약 솔버를 타지 않아 더 빠르고 더 단단함
  - 로드는 시각 요소(레일)로만 남음. contype=0 이라 충돌 없음.
    길이가 C 에 따라 변하지 않으므로 전체 질량 M 이 C 와 무관해짐
    (고정 C 모델에서는 로드 질량이 C 에 비례해 M 이 0.5% 흔들렸습니다)

좌표 순서를 가정하지 마십시오. rig 가 모든 인덱스를 이름으로 찾아 담고 있습니다.
"""
import numpy as np
import mujoco
import rover_model as R

# 로드 밀도 — 전체 질량 M 을 고정 C 모델의 1.134 kg 에 맞추는 값.
# make_dyn 이 실제 M 을 계산해 rig.M 에 담으므로, 바꾸면 그 값만 따라갑니다.
ROD_DENSITY = 138.0

C_MIN_DEFAULT = 0.16    # 조인트 물리 한계 [m]
C_MAX_DEFAULT = 0.46
KP_DEFAULT    = 8000.0  # 위치 액추에이터 강성 [N/m]
KV_DEFAULT    = 80.0    # 위치 액추에이터 감쇠 [N·s/m]

# 링크 액추에이터 힘 한계 [N] — 지구 기준. 중력에 비례해 스케일된다.
#   F/(Mg) = 40/(1.134*9.81) = 3.6 으로 세 중력에서 같게 유지.
#   이 스케일링을 안 하면 달에서 링크가 상대적으로 6배 강해져서,
#   구동 토크는 Π 를 고정했는데 링크만 세진 비일관 모델이 된다.
FLINK_REF = 40.0

# 링크 최대 변화율 [m/s] — 지구 기준. 중력에 비례해 스케일된다.
#   주행 속도가 v ∝ g 이므로 Ċ/v 를 세 중력에서 같게 유지한다.
#   물리적 근거: 실제 망원식 붐/리드스크류 액추에이터는 느리다.
#   설계적 근거: 이 제한이 없으면 정책이 C 를 고주파로 흔들어 추진력을 얻는
#   꼼수를 배운다. 측정해 보면 ±8cm @2Hz 가 링크에 약 1 W 를 넣는데,
#   구동계 전체가 1.2 W 라서 사실상 두 번째 추진기가 된다.
#   Ċ_max/v ≈ 0.36 (v ≈ 11 cm/s) 이면 파장 하나 지나는 동안 C 를 0.36λ 만큼
#   바꿀 수 있어 지형 추종에는 충분하고, 2 Hz 진동(필요 100 cm/s)은 불가능하다.
RATE_REF = 0.04


MU_DEFAULT = 1.2   # 바퀴-지형 쿨롱 마찰. 고정 C 모델(_v3)과 같은 값.
                   # 레골리스는 보통 더 낮게 잡는다 (0.5~0.8, 출처 필요).
                   # μN/(τ/r) 가 g 와 무관하므로 μ 는 중력과 독립인 축이다.


def _wheels(tag, mu=MU_DEFAULT):
    s = ""
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        n = f"{tag}{i}"
        s += (f'<body name="w_{n}" pos="{sx*R.WX} {sy*R.WY} {-R.BH/2}">'
              f'<joint name="jw_{n}" type="hinge" axis="0 1 0" damping="0.01"/>'
              f'<geom type="cylinder" size="{R.WR} {R.WW}" quat="0.7071 0.7071 0 0" '
              f'density="700" friction="{mu} 0.01 0.001" rgba="0.15 0.15 0.15 1"/>'
              f'</body>')
    return s


def _motors(tag, gear):
    return "".join(
        f'<motor name="m_{tag}{i}" joint="jw_{tag}{i}" gear="{gear}" ctrlrange="-1 1"/>'
        for i in range(4))


def build_xml_dyn(C0, amp, flat=False, gear=R.GEAR, g=9.81,
                  cmin=C_MIN_DEFAULT, cmax=C_MAX_DEFAULT,
                  kp=KP_DEFAULT, kv=KV_DEFAULT, flink=None, mu=MU_DEFAULT):
    if flink is None:
        flink = FLINK_REF * g / 9.81
    if flat:
        asset, terr = "", f'<geom type="plane" size="20 20 0.1" friction="{mu} 0.01 0.001"/>'
        z0 = R.WR + R.BH/2 + 0.001
    else:
        asset = (f'<asset><hfield name="terr" nrow="{R.HF_NY}" ncol="{R.HF_NX}" '
                 f'size="{R.HF_LX} {R.HF_LY} {amp} 0.05"/></asset>')
        terr = ('<geom type="hfield" hfield="terr" pos="0 0 0" '
                f'rgba="0.55 0.54 0.52 1" friction="{mu} 0.01 0.001"/>')
        z0 = amp + R.WR + R.BH/2 + 0.001

    rail = cmax + 0.02   # 레일은 B 가 갈 수 있는 끝보다 조금 길게

    # 로버 A 가 부모. 중심을 -C0/2 에 두어 쌍의 무게중심이 x=0 에서 출발하게 맞춤
    # (고정 C 모델과 같은 출발 조건)
    body = f"""
    <body name="rover_A" pos="{-C0/2} 0 {z0}">
      <freejoint/>
      <geom type="box" size="{R.BL/2} {R.BW/2} {R.BH/2}" density="500" rgba="0.20 0.60 0.35 1"/>
      <site name="hub_A" pos="0 0 0" size="0.005"/>
      <geom name="rail" type="capsule" fromto="0 0 0  {rail} 0 0" size="0.006"
            density="{ROD_DENSITY}" contype="0" conaffinity="0" rgba="0.85 0.55 0.20 1"/>
      {_wheels("A", mu)}
      <body name="rover_B" pos="0 0 0">
        <joint name="link" type="slide" axis="1 0 0" range="{cmin} {cmax}"
               damping="2.0" armature="0.005"/>
        <geom type="box" size="{R.BL/2} {R.BW/2} {R.BH/2}" density="500" rgba="0.25 0.45 0.80 1"/>
        <site name="hub_B" pos="0 0 0" size="0.005"/>
        {_wheels("B", mu)}
      </body>
    </body>"""

    return f"""
<mujoco model="luna-link-dyn">
  <option timestep="0.0005" gravity="0 0 -{g}"/>
  <default><geom solref="0.008 1" solimp="0.9 0.95 0.001" friction="1.0 0.01 0.001"/></default>
  <visual>
    <headlight ambient="0.05 0.05 0.06" diffuse="0.10 0.10 0.10" specular="0.0 0.0 0.0"/>
    <rgba haze="0 0 0 0"/>
    <map shadowclip="2" shadowscale="1.2"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="flat" rgb1="0 0 0" rgb2="0 0 0"
             width="8" height="8"/>
  </asset>
  {asset}
  <worldbody>
    <light pos="2 -1.2 0.5" dir="-0.80 0.48 -0.36" directional="true" castshadow="true"
           diffuse="1.15 1.12 1.05" specular="0.15 0.15 0.15"/>
    {terr}
    {body}
  </worldbody>
  <actuator>
    {_motors("A", gear)}{_motors("B", gear)}
    <position name="a_link" joint="link" kp="{kp}" kv="{kv}"
              ctrlrange="{cmin} {cmax}" forcerange="{-flink} {flink}"/>
  </actuator>
</mujoco>"""


class Rig:
    """이름으로 찾아둔 인덱스 모음 — qpos/ctrl 순서를 코드에서 가정하지 않게 한다"""

    def __init__(self, m, C0, cmin, cmax):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "link")
        self.qadr_link = int(m.jnt_qposadr[jid])
        self.dadr_link = int(m.jnt_dofadr[jid])
        self.act_link = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "a_link")
        self.act_wheels = [
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"m_{t}{i}")
            for t in ("A", "B") for i in range(4)]
        self.wheel_bids = {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"w_{t}{i}")
            for t in ("A", "B") for i in range(4)}
        self.bid_A = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rover_A")
        self.bid_B = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "rover_B")
        self.C0, self.cmin, self.cmax = C0, cmin, cmax
        self.M = float(m.body_subtreemass[self.bid_A])   # 쌍 전체 질량 [kg]
        self.flink = float(m.actuator_forcerange[self.act_link][1])  # 링크 힘 한계 [N]
        wg = [g_ for g_ in range(m.ngeom) if m.geom_bodyid[g_] in self.wheel_bids]
        self.mu = float(m.geom_friction[wg[0]][0])                     # 바퀴 마찰


def make_dyn(C0=0.26, lam=0.20, amp=0.05, modes=None, hf_row=None, hf_amp=None,
             flat=False, gear=None, g=9.81,
             cmin=C_MIN_DEFAULT, cmax=C_MAX_DEFAULT,
             kp=KP_DEFAULT, kv=KV_DEFAULT, flink=None, mu=MU_DEFAULT):
    """
    지형을 주는 방법 세 가지 (위에서부터 우선):
      hf_row  : 0~1 로 정규화된 heightfield 한 행 + hf_amp [m]  (FBM 등 임의 지형)
      modes   : [(lam, amp, phase), ...]  사인 모드 합
      lam/amp : 단일 사인

    gear=None 이면 R.GEAR * g/9.81 로 자동 (무차원수 Π 고정).
    """
    if gear is None:
        gear = R.GEAR * g / 9.81

    if hf_row is not None:
        if hf_amp is None:
            raise ValueError("hf_row 를 주면 hf_amp [m] 도 주셔야 합니다")
        elev = float(hf_amp)
        row = np.asarray(hf_row, dtype=np.float64)
    else:
        if modes is None:
            modes = [(lam, amp, 0.0)]
        elev = R.amp_total(modes)
        row = R.terrain_row(modes)

    m = mujoco.MjModel.from_xml_string(
        build_xml_dyn(C0, elev, flat, gear, g, cmin, cmax, kp, kv, flink, mu))
    if not flat:
        if row.size != R.HF_NX:
            raise ValueError(f"hf_row 길이가 {row.size} 인데 HF_NX={R.HF_NX} 이어야 합니다")
        m.hfield_data[:] = np.tile(row, (R.HF_NY, 1)).ravel().astype(np.float32)

    d = mujoco.MjData(m)
    rig = Rig(m, C0, cmin, cmax)

    # 조인트를 C0 에 놓고 액추에이터 지령도 같은 값으로 초기화
    d.qpos[rig.qadr_link] = C0
    d.ctrl[rig.act_link] = C0
    mujoco.mj_forward(m, d)
    return m, d, rig


# ---- 런타임 접근자 ----

def get_C(d, rig):
    """현재 실제 연결 길이 [m]"""
    return float(d.qpos[rig.qadr_link])


def get_Cdot(d, rig):
    """연결 길이 변화 속도 [m/s]"""
    return float(d.qvel[rig.dadr_link])


def set_target_C(d, rig, C):
    """목표 연결 길이 지령 [m] — 조인트 범위로 자동 클립"""
    d.ctrl[rig.act_link] = float(np.clip(C, rig.cmin, rig.cmax))


def rate_limit(g=9.81):
    """그 중력에서의 최대 C 변화율 [m/s]"""
    return RATE_REF * g / 9.81


def step_target_C(d, rig, C_cmd, dt, rate):
    """
    변화율 제한을 걸어 지령을 한 스텝 전진시킨다.
    정책이 내놓은 C_cmd 로 순간이동하지 않고, 최대 rate [m/s] 로만 접근한다.
    RL 래퍼와 룰베이스 전략 모두 이 함수를 거쳐야 공정한 비교가 된다.
    """
    cur = float(d.ctrl[rig.act_link])
    step = float(np.clip(C_cmd - cur, -rate * dt, rate * dt))
    d.ctrl[rig.act_link] = float(np.clip(cur + step, rig.cmin, rig.cmax))
    return d.ctrl[rig.act_link]


def link_force(d, rig):
    """링크 액추에이터가 내는 힘 [N]. 양수 = 밀어서 벌림. 관측용 센서."""
    return float(d.actuator_force[rig.act_link])


def link_power(d, rig):
    """링크 액추에이터 순간 일률 [W] = |F · Ċ|. 보상의 에너지 페널티용."""
    return abs(link_force(d, rig) * get_Cdot(d, rig))


def drive(d, rig, u=R.DRIVE):
    """바퀴 8개에 같은 지령 (-1 = 전진, -x 방향)"""
    for a in rig.act_wheels:
        d.ctrl[a] = u


def com_x(d, rig):
    """쌍의 기하 중심 x [m] — 고정 C 모델의 com_x 와 같은 정의"""
    return float((d.xpos[rig.bid_A][0] + d.xpos[rig.bid_B][0]) / 2)


def tilt_deg(d, name="rover_A"):
    return R.tilt_deg(d, name)


def pitch_deg(d, rig):
    """몸통 피치각 [deg] — IMU 가 읽는 값. 양수 = 코가 들림(+x 쪽이 위)."""
    Rm = d.xmat[rig.bid_A].reshape(3, 3)
    return float(np.degrees(np.arcsin(np.clip(-Rm[2, 0], -1.0, 1.0))))


def n_contact(m, d, rig, fmin=0.01):
    """법선력이 fmin 을 넘는 바퀴 개수 (0~8)"""
    touched = set()
    f6 = np.zeros(6)
    for c in range(d.ncon):
        con = d.contact[c]
        for b in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
            if b in rig.wheel_bids:
                mujoco.mj_contactForce(m, d, c, f6)
                if abs(f6[0]) > fmin:
                    touched.add(b)
    return len(touched)


def pi_number(rig, gear, g, n_c=4):
    """무차원 구동수 Π = n_c·τ/(r·M·g) 와 그에 따른 한계 오르막각 [deg]"""
    pi = n_c * gear / (R.WR * rig.M * g)
    theta = np.degrees(np.arcsin(min(1.0, pi)))
    return float(pi), float(theta)


if __name__ == "__main__":
    m, d, rig = make_dyn(0.26)
    gear = R.GEAR
    pi, th = pi_number(rig, gear, 9.81)
    print(f"nq={m.nq}  nv={m.nv}  nu={m.nu}  neq={m.neq}")
    print(f"M = {rig.M:.4f} kg   (고정 C 모델 1.134 kg)")
    print(f"Pi = {pi:.4f}   theta_max = {th:.2f} deg")
    print(f"link: qpos[{rig.qadr_link}]  qvel[{rig.dadr_link}]  ctrl[{rig.act_link}]")
    print(f"C0 = {get_C(d, rig)*100:.2f} cm")
