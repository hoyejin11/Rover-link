"""
luna-link: 연결형 로봇 쌍의 험지 이동 시뮬레이션
모델 정의 (단일 소스) — pair_view.py 와 sweep_C.py 가 공통으로 사용
"""
import numpy as np
import mujoco

# ---- 로봇 사양 (원 논문 스케일 근사) ----
L      = 0.06     # 몸통 한 변 = UBL (unit body length) [m]
LEGLEN = 0.045    # 다리 길이 [m]
STROKE = 0.0125   # 다리 수직 진폭 [m] (총 2.5cm 왕복)
TILT   = 0.012    # 다리 끝 뒤쪽 오프셋 [m] — 추진력의 원천(앞뒤 비대칭)
KP     = 600      # 다리 액추에이터 강성
FREQ   = 20.0     # 진동 주파수 [Hz]

# ---- 지형 사양 ----
BR     = 0.025    # 반구 바위 반경 [m]


def _leg(name, x, y):
    return (f'<body name="{name}" pos="{x} {y} {-L/2}">'
            f'<joint name="j_{name}" type="slide" axis="0 0 1" '
            f'range="-{STROKE} {STROKE}" damping="0.02"/>'
            f'<geom type="capsule" fromto="0 0 0  {-TILT} 0 {-LEGLEN}" '
            f'size="0.005" density="500" rgba="0.15 0.15 0.15 1"/></body>')


def _legs(tag):
    h = L * 0.4
    return (_leg(f"{tag}_fl",  h,  h) + _leg(f"{tag}_fr",  h, -h)
          + _leg(f"{tag}_bl", -h,  h) + _leg(f"{tag}_br", -h, -h))


def _act(tag):
    return "".join(
        f'<position name="a_{tag}_{s}" joint="j_{tag}_{s}" '
        f'kp="{KP}" ctrlrange="-{STROKE} {STROKE}"/>'
        for s in ["fl", "fr", "bl", "br"])


def _terrain(lam, nx=50, ny=4):
    """반구 바위를 간격 lam 의 격자로 배치"""
    return "".join(
        f'<geom type="sphere" size="{BR}" pos="{-0.25 + i*lam} {j*lam} 0" '
        f'rgba="0.60 0.55 0.50 1"/>'
        for i in range(nx) for j in range(-ny, ny + 1))


def build_xml(C, lam=0.07, gravity=9.81, flat=False):
    """
    C       : 연결 길이 (두 로봇 중심 간 거리) [m]
    lam     : 지형 공간 주기 (바위 격자 간격) [m]
    gravity : 중력 가속도 크기 [m/s^2]  (달=1.62, 화성=3.72, 지구=9.81)
    flat    : True 면 바위 없는 평지
    """
    z0   = (0 if flat else BR) + L/2 + LEGLEN + 0.002
    terr = "" if flat else _terrain(lam)
    return f"""
<mujoco model="luna-link">
  <option timestep="0.0004" gravity="0 0 -{gravity}"/>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001" friction="0.7 0.005 0.0001"/>
  </default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="10 10 0.1" rgba="0.85 0.85 0.85 1"/>
    {terr}

    <body name="robot_A" pos="{-C/2} 0 {z0}">
      <freejoint/>
      <geom type="box" size="{L/2} {L/2} {L/2}" density="400" rgba="0.20 0.60 0.35 1"/>
      {_legs("A")}
      <site name="hub_A" pos="0 0 0" size="0.004"/>
    </body>

    <body name="robot_B" pos="{C/2} 0 {z0}">
      <freejoint/>
      <geom type="box" size="{L/2} {L/2} {L/2}" density="400" rgba="0.25 0.45 0.80 1"/>
      {_legs("B")}
      <body name="rod" pos="0 0 0">
        <joint name="rod_pitch" type="hinge" axis="0 1 0" damping="0.001"/>
        <geom type="capsule" fromto="0 0 0  {-C} 0 0" size="0.004"
              density="100" rgba="0.85 0.55 0.20 1"/>
        <site name="rodend" pos="{-C} 0 0" size="0.004" rgba="1 0 0 1"/>
      </body>
    </body>
  </worldbody>

  <!-- 강체 링크: 막대 끝을 A 중심에 연결 → 중심 간 거리 = C 로 고정, 피치만 자유 -->
  <equality>
    <connect name="link" site1="rodend" site2="hub_A"/>
  </equality>

  <actuator>
    {_act("A")}
    {_act("B")}
  </actuator>
</mujoco>"""


def make(C, lam=0.07, gravity=9.81, flat=False):
    model = mujoco.MjModel.from_xml_string(build_xml(C, lam, gravity, flat))
    return model, mujoco.MjData(model)


def gait_ctrl(t, ramp_from=0.0, ramp=0.5):
    """대각선 교차 보행: (fl,br) 과 (fr,bl) 이 반대 위상"""
    s  = min(max(t - ramp_from, 0.0) / ramp, 1.0)
    pa = s * STROKE * np.sin(2 * np.pi * FREQ * t)
    pb = s * STROKE * np.sin(2 * np.pi * FREQ * t + np.pi)
    return [pa, pb, pb, pa,  pa, pb, pb, pa]


def com_x(data):
    return (data.body("robot_A").xpos[0] + data.body("robot_B").xpos[0]) / 2
