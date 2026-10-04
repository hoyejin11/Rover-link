import time
import mujoco
import mujoco.viewer
import numpy as np

TILT = 0.010   # 다리 끝이 뒤로 빠진 거리 [m] — 이 비대칭이 추진력의 원천

xml = f"""
<mujoco model="vibro-walker">
  <option timestep="0.0005" gravity="0 0 -9.81"/>

  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="5 5 0.1" rgba="0.85 0.85 0.85 1" friction="0.5 0.005 0.0001"/>

    <body name="robot" pos="0 0 0.045">
      <freejoint/>
      <geom name="torso" type="box" size="0.04 0.04 0.010" density="900" rgba="0.2 0.6 0.3 1"/>

      <body name="leg_fl" pos="0.032 0.032 -0.010">
        <joint name="j_fl" type="slide" axis="0 0 1" range="-0.008 0.008" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0  {-TILT} 0 -0.025" size="0.004" density="600" rgba="0.1 0.1 0.1 1"/>
      </body>
      <body name="leg_fr" pos="0.032 -0.032 -0.010">
        <joint name="j_fr" type="slide" axis="0 0 1" range="-0.008 0.008" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0  {-TILT} 0 -0.025" size="0.004" density="600" rgba="0.1 0.1 0.1 1"/>
      </body>
      <body name="leg_bl" pos="-0.032 0.032 -0.010">
        <joint name="j_bl" type="slide" axis="0 0 1" range="-0.008 0.008" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0  {-TILT} 0 -0.025" size="0.004" density="600" rgba="0.1 0.1 0.1 1"/>
      </body>
      <body name="leg_br" pos="-0.032 -0.032 -0.010">
        <joint name="j_br" type="slide" axis="0 0 1" range="-0.008 0.008" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0  {-TILT} 0 -0.025" size="0.004" density="600" rgba="0.1 0.1 0.1 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="a_fl" joint="j_fl" kp="60" ctrlrange="-0.008 0.008"/>
    <position name="a_fr" joint="j_fr" kp="60" ctrlrange="-0.008 0.008"/>
    <position name="a_bl" joint="j_bl" kp="60" ctrlrange="-0.008 0.008"/>
    <position name="a_br" joint="j_br" kp="60" ctrlrange="-0.008 0.008"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

FREQ = 12.0
AMP = 0.008
RAMP = 1.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    t_report = 0.0
    while viewer.is_running():
        t = data.time
        s = min(t / RAMP, 1.0)
        pa = s * AMP * np.sin(2*np.pi*FREQ*t)
        pb = s * AMP * np.sin(2*np.pi*FREQ*t + np.pi)
        data.ctrl[:] = [pa, pb, pb, pa]
        mujoco.mj_step(model, data)
        viewer.sync()

        # 2초마다 전진 거리 출력
        if t - t_report > 2.0:
            t_report = t
            x = data.body("robot").xpos[0]
            print(f"t={t:5.1f}s   x={x*100:+6.2f} cm   v={x/max(t,1e-6)*100:+5.2f} cm/s")

        time.sleep(model.opt.timestep)
        