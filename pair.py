import time
import mujoco
import mujoco.viewer
import numpy as np

TILT = 0.010      # 다리 기울기
C = 0.11          # ★연결 길이 [m] — 이번 연구의 핵심 변수
BODY = 0.08       # 몸통 한 변 (UBL) — C/BODY 가 무차원 연결 길이

def leg(name, x, y):
    return f"""
      <body name="{name}" pos="{x} {y} -0.010">
        <joint name="j_{name}" type="slide" axis="0 0 1" range="-0.008 0.008" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0  {-TILT} 0 -0.025" size="0.004" density="600" rgba="0.1 0.1 0.1 1"/>
      </body>"""

def robot(tag, x0, color):
    return f"""
    <body name="robot_{tag}" pos="{x0} 0 0.045">
      <freejoint/>
      <geom name="torso_{tag}" type="box" size="0.04 0.04 0.010" density="900" rgba="{color}"/>
      {leg(f"{tag}_fl",  0.032,  0.032)}
      {leg(f"{tag}_fr",  0.032, -0.032)}
      {leg(f"{tag}_bl", -0.032,  0.032)}
      {leg(f"{tag}_br", -0.032, -0.032)}
      <site name="hook_{tag}" pos="{'0.04' if tag=='B' else '-0.04'} 0 0" size="0.003"/>
    </body>"""

def act(tag):
    return "".join(
        f'<position name="a_{tag}_{s}" joint="j_{tag}_{s}" kp="60" ctrlrange="-0.008 0.008"/>'
        for s in ["fl", "fr", "bl", "br"])

# 로봇 A가 앞(-x 방향 진행), B가 뒤. 중심 간 거리 = C
xml = f"""
<mujoco model="luna-link-pair">
  <option timestep="0.0005" gravity="0 0 -9.81"/>
  <default><geom solref="0.004 1" solimp="0.95 0.99 0.001"/></default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="5 5 0.1" rgba="0.85 0.85 0.85 1" friction="0.5 0.005 0.0001"/>
    {robot("A", -C/2, "0.2 0.6 0.3 1")}
    {robot("B",  C/2, "0.3 0.4 0.8 1")}
  </worldbody>

  <equality>
    <!-- 강체 링크: 두 로봇을 고정 거리로 연결 -->
    <connect name="link" site1="hook_A" site2="hook_B"/>
  </equality>

  <actuator>
    {act("A")}
    {act("B")}
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

FREQ, AMP, RAMP = 12.0, 0.008, 1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    t_report = 0.0
    while viewer.is_running():
        t = data.time
        s = min(t / RAMP, 1.0)
        pa = s * AMP * np.sin(2*np.pi*FREQ*t)
        pb = s * AMP * np.sin(2*np.pi*FREQ*t + np.pi)
        data.ctrl[:] = [pa, pb, pb, pa,  pa, pb, pb, pa]   # A 4개 + B 4개
        mujoco.mj_step(model, data)
        viewer.sync()

        if t - t_report > 2.0:
            t_report = t
            xa = data.body("robot_A").xpos[0]
            xb = data.body("robot_B").xpos[0]
            com = (xa + xb) / 2
            print(f"t={t:5.1f}s  CoM={com*100:+6.2f} cm  v={com/max(t,1e-6)*100:+5.2f} cm/s  "
                  f"gap={(xb-xa)*100:5.2f} cm")
        time.sleep(model.opt.timestep)