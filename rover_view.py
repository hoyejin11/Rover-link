"""
연결된 로버 쌍을 뷰어로 관찰.
    python rover_view.py            # C=26cm (통과 예상)
    python rover_view.py 0.30       # C=30cm (갇힘 예상)
    python rover_view.py 0.26 flat  # 평지
"""
import sys, time
import mujoco, mujoco.viewer
import rover_model as R

C    = float(sys.argv[1]) if len(sys.argv) > 1 else 0.26
flat = len(sys.argv) > 2 and sys.argv[2] == "flat"
LAM, AMP = 0.20, 0.05

m, d = R.make(C, lam=LAM, amp=AMP, flat=flat)
print(f"C={C*100:.0f}cm  C/UBL={C/R.BL:.2f}  C/lam={C/LAM:.2f}  "
      f"terrain={'flat' if flat else f'sine lam={LAM*100:.0f}cm amp={AMP*100:.0f}cm'}")

with mujoco.viewer.launch_passive(m, d) as viewer:
    x0, t0, t_rep = None, None, 0.0
    while viewer.is_running():
        if d.time < 1.0:
            d.ctrl[:] = 0                      # 착지 안정화
        else:
            if x0 is None:
                x0, t0 = R.com_x(d), d.time
            d.ctrl[:] = R.DRIVE
        mujoco.mj_step(m, d)
        viewer.sync()

        if x0 is not None and d.time - t_rep > 2.0:
            t_rep = d.time
            dx = R.com_x(d) - x0
            pa = R.terrain_phase(d.body("rover_A").xpos[0], LAM)
            pb = R.terrain_phase(d.body("rover_B").xpos[0], LAM)
            print(f"t={d.time:5.1f}s  dx={dx*100:+7.2f}cm  v={dx/(d.time-t0)*100:+6.2f}cm/s  "
                  f"phase A={pa:.2f} B={pb:.2f}  dphi={abs(pa-pb):.2f}")
        time.sleep(m.opt.timestep)
