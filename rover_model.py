"""
luna-link : 강체 링크로 연결된 휠 로버 쌍의 험지 이동 (달 탐사 시나리오)
모델 정의 공용 모듈 — rover_view.py / rover_sweep.py 가 import 해서 사용

설계 근거
  - NASA JPL DuAxel 이 바퀴 로버 2대를 연결한 실존 행성 탐사 아키텍처라,
    휠 구동이 달 탐사 응용과 직결된다.
  - 지형은 사인파 모드들의 합(heightfield).
        z(x) = Σ_n (amp_n/2) [1 + sin(2π x/lam_n + φ_n)]
    퍼텐셜 U = m g z 가 높이에 선형이라 모드별로 분해되고,
    두 로버 합 포텐셜에서 모드 n 은 억제 인자 cos(π C/lam_n) 을 따로 받는다.
  - 연결 길이 C 와 각 모드 주기 lam_n 의 비가 통과/갇힘을 결정한다.
"""
import numpy as np
import mujoco

# ---- 로버 사양 ----
BL, BW, BH = 0.12, 0.10, 0.04      # 몸통 길이/폭/높이 [m]  (BL = UBL)
WR, WW     = 0.035, 0.015          # 바퀴 반경 / 두께 [m]
WX, WY     = 0.045, 0.058          # 바퀴 장착 위치 (중심 기준) [m]
GEAR       = 0.048                 # 모터 기어비 = 구동 토크 (임계 난이도, 지구 기준)
DRIVE      = -1.0                  # 모터 지령 (-1 = 전진, -x 방향)

# ---- 지형 heightfield 해상도 ----
HF_NX, HF_NY = 4000, 40            # 8 m / 4000 = 2 mm 간격 (lam=5cm 도 25점)
HF_LX, HF_LY = 4.0, 0.6            # 지형 반길이 [m]


def _rover(tag, x0, z0, color, rod=None):
    wheels = ""
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        n = f"{tag}{i}"
        wheels += (
            f'<body name="w_{n}" pos="{sx*WX} {sy*WY} {-BH/2}">'
            f'<joint name="jw_{n}" type="hinge" axis="0 1 0" damping="0.01"/>'
            f'<geom type="cylinder" size="{WR} {WW}" quat="0.7071 0.7071 0 0" '
            f'density="700" friction="1.2 0.01 0.001" rgba="0.15 0.15 0.15 1"/></body>')
    rodstr = ""
    if rod is not None:
        rodstr = (
            f'<geom name="rod" type="capsule" fromto="0 0 0  {-rod} 0 0" '
            f'size="0.006" density="200" contype="0" conaffinity="0" '
            f'rgba="0.85 0.55 0.20 1"/>'
            f'<site name="rodend" pos="{-rod} 0 0" size="0.005" rgba="1 0 0 1"/>')
    return (
        f'<body name="rover_{tag}" pos="{x0} 0 {z0}"><freejoint/>'
        f'<geom type="box" size="{BL/2} {BW/2} {BH/2}" density="500" rgba="{color}"/>'
        f'<site name="hub_{tag}" pos="0 0 0" size="0.005"/>{wheels}{rodstr}</body>')


def _motors(tag, gear):
    return "".join(
        f'<motor name="m_{tag}{i}" joint="jw_{tag}{i}" gear="{gear}" ctrlrange="-1 1"/>'
        for i in range(4))


def build_xml(C, amp, flat=False, gear=GEAR, g=9.81):
    """amp: 지형 전체 높이(peak-to-peak) [m] = hfield elevation"""
    if flat:
        asset, terr = "", '<geom type="plane" size="20 20 0.1"/>'
        z0 = WR + BH/2 + 0.001
    else:
        asset = (f'<asset><hfield name="terr" nrow="{HF_NY}" ncol="{HF_NX}" '
                 f'size="{HF_LX} {HF_LY} {amp} 0.05"/></asset>')
        terr = ('<geom type="hfield" hfield="terr" pos="0 0 0" '
                'rgba="0.62 0.58 0.52 1" friction="1.2 0.01 0.001"/>')
        z0 = amp + WR + BH/2 + 0.001
    return f"""
<mujoco model="luna-link-rovers">
  <option timestep="0.0005" gravity="0 0 -{g}"/>
  <default><geom solref="0.008 1" solimp="0.9 0.95 0.001" friction="1.0 0.01 0.001"/></default>
  {asset}
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    {terr}
    {_rover("A", -C/2, z0, "0.20 0.60 0.35 1")}
    {_rover("B",  C/2, z0, "0.25 0.45 0.80 1", rod=C)}
  </worldbody>
  <!-- 강체 링크: 중심 간 거리 = C -->
  <equality><weld site1="rodend" site2="hub_A"/></equality>
  <actuator>{_motors("A", gear)}{_motors("B", gear)}</actuator>
</mujoco>"""


# ---- 지형 (다중 모드) ----
# modes = [(lam, amp, phase), ...]   lam[m], amp[m]=그 모드의 peak-to-peak, phase[rad]
# 단일 모드 (lam, amp, 0) 하나만 넣으면 예전 코드와 완전히 같은 지형이 된다.

def amp_total(modes):
    """전체 peak-to-peak 높이 = Σ amp_n  (hfield elevation 으로 사용)"""
    return sum(mode[1] for mode in modes)


def terrain_z(x, modes):
    """해석용 지형 높이 z(x) [m]. hfield 가 만드는 높이와 같은 식."""
    z = 0.5 * amp_total(modes)
    for lam, amp, ph in modes:
        z = z + 0.5 * amp * np.sin(2 * np.pi * x / lam + ph)
    return z


def terrain_slope_deg(x, modes):
    """그 x 위치의 지형 경사각 [deg]"""
    dzdx = 0.0
    for lam, amp, ph in modes:
        dzdx = dzdx + 0.5 * amp * (2 * np.pi / lam) * np.cos(2 * np.pi * x / lam + ph)
    return np.degrees(np.arctan(dzdx))


def terrain_row(modes):
    """hfield 한 행 (값 0~1). elevation = amp_total 과 곱해지면 terrain_z 가 된다."""
    xs = np.linspace(-HF_LX, HF_LX, HF_NX)
    return terrain_z(xs, modes) / amp_total(modes)


def make(C, lam=0.20, amp=0.05, flat=False, gear=GEAR, g=9.81, modes=None):
    """
    C: 연결 길이[m], g: 중력[m/s^2]
    modes: [(lam, amp, phase), ...]  다중 모드 지형.
           None 이면 (lam, amp) 단일 모드 — 예전 호출과 호환.
    """
    if modes is None:
        modes = [(lam, amp, 0.0)]
    m = mujoco.MjModel.from_xml_string(build_xml(C, amp_total(modes), flat, gear, g))
    if not flat:
        row = terrain_row(modes)
        m.hfield_data[:] = np.tile(row, (HF_NY, 1)).ravel().astype(np.float32)
    return m, mujoco.MjData(m)


def com_x(d):
    return (d.body("rover_A").xpos[0] + d.body("rover_B").xpos[0]) / 2


def tilt_deg(d, name):
    R = d.body(name).xmat.reshape(3, 3)
    return np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))


def terrain_phase(x, lam):
    """로버가 놓인 지형 위상 (0=골짜기, 0.5=마루) — 해석용"""
    return (x / lam) % 1.0
