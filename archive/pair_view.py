"""
연결된 로봇 쌍을 뷰어로 관찰.
    python pair_view.py            # 험지, C=11cm
    python pair_view.py 0.13       # 험지, C=13cm
    python pair_view.py 0.11 flat  # 평지
"""
import sys, time
import mujoco, mujoco.viewer
import model as M

C    = float(sys.argv[1]) if len(sys.argv) > 1 else 0.11
flat = len(sys.argv) > 2 and sys.argv[2] == "flat"
LAM  = 0.07

m, d = M.make(C, lam=LAM, flat=flat)
print(f"C={C*100:.1f}cm  C/UBL={C/M.L:.2f}  C/lam={C/LAM:.2f}  terrain={'flat' if flat else 'rough'}")

SETTLE = 1.0   # 착지 안정화 시간 [s]
with mujoco.viewer.launch_passive(m, d) as viewer:
    x0, t0, t_rep = None, None, 0.0
    while viewer.is_running():
        t = d.time
        if t < SETTLE:
            d.ctrl[:] = 0
        else:
            if x0 is None:
                x0, t0 = M.com_x(d), t
            d.ctrl[:] = M.gait_ctrl(t, ramp_from=t0)
        mujoco.mj_step(m, d)
        viewer.sync()

        if x0 is not None and t - t_rep > 2.0:
            t_rep = t
            dx = M.com_x(d) - x0
            print(f"t={t:5.1f}s  dx={dx*100:+7.2f}cm  v={dx/(t-t0)*100:+6.2f}cm/s")
        time.sleep(m.opt.timestep)
