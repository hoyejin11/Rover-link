"""
연결된 로버 쌍을 뷰어로 관찰. 카메라가 로버를 따라가고, 배속 재생이 된다.
    python rover_view.py                 # C=26cm, 실시간
    python rover_view.py 0.30            # C=30cm (갇힘)
    python rover_view.py 0.30 5          # 시작 위치 +5cm (초기 위상 1/4 파장 이동)
    python rover_view.py 0.26 0 3        # 3배속 재생
    python rover_view.py 0.26 flat       # 평지
인자: C[m]  오프셋[cm] 또는 flat  배속
"""
import sys, time
import mujoco, mujoco.viewer
import rover_model as R

C     = float(sys.argv[1]) if len(sys.argv) > 1 else 0.26
arg2  = sys.argv[2] if len(sys.argv) > 2 else ""
flat  = arg2 == "flat"
OFF   = 0.0 if (flat or arg2 == "") else float(arg2) / 100.0
SPEED = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
LAM, AMP = 0.20, 0.05

m, d = R.make(C, lam=LAM, amp=AMP, flat=flat)

# 두 로버를 같이 옮겨야 weld 가 안 싸운다 (A: qpos[0], B: qpos[11])
if OFF != 0.0:
    d.qpos[0]  += OFF
    d.qpos[11] += OFF

print(f"C={C*100:.0f}cm  C/UBL={C/R.BL:.2f}  C/lam={C/LAM:.2f}  offset={OFF*100:+.1f}cm  speed={SPEED:g}x  "
      f"terrain={'flat' if flat else f'sine lam={LAM*100:.0f}cm amp={AMP*100:.0f}cm'}")

NSUB = max(1, int(round(SPEED)))          # 화면 한 번 갱신할 때 물리 스텝 수

with mujoco.viewer.launch_passive(m, d) as viewer:
    # 옆에서 보는 추적 카메라
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.75, 90, -18

    x0, t0, t_rep = None, None, 0.0
    while viewer.is_running():
        for _ in range(NSUB):
            if d.time < 1.0:
                d.ctrl[:] = 0                  # 착지 안정화
            else:
                if x0 is None:
                    x0, t0 = R.com_x(d), d.time
                d.ctrl[:] = R.DRIVE
            mujoco.mj_step(m, d)
        viewer.cam.lookat[:] = [R.com_x(d), 0.0, 0.04]
        viewer.sync()

        if x0 is not None and d.time - t_rep > 2.0:
            t_rep = d.time
            dx = R.com_x(d) - x0
            pa = R.terrain_phase(d.body("rover_A").xpos[0], LAM)
            pb = R.terrain_phase(d.body("rover_B").xpos[0], LAM)
            print(f"t={d.time:5.1f}s  dx={dx*100:+7.2f}cm  v={dx/(d.time-t0)*100:+6.2f}cm/s  "
                  f"phase A={pa:.2f} B={pb:.2f}  dphi={abs(pa-pb):.2f}")
        time.sleep(m.opt.timestep)
