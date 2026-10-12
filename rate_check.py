"""변화율 제한이 진동 추진 꼼수를 죽이는지, 지형 추종은 살리는지 확인"""
import numpy as np, mujoco, rover_model as R, rover_dyn as D

AMP = 0.05            # _v3 스윕과 같은 고정 진폭
T_SIM, SETTLE = 16.0, 1.0

def roll(lam, policy, C0, rate=None):
    m, d, rig = D.make_dyn(C0, modes=[(lam, AMP, 0.0)])
    D.set_target_C(d, rig, C0)
    while d.time < SETTLE: mujoco.mj_step(m, d)
    x0, t0, dt = D.com_x(d, rig), d.time, m.opt.timestep
    work = 0.0
    while d.time < T_SIM:
        cmd = policy(d.time - t0)
        if rate is None: D.set_target_C(d, rig, cmd)
        else:            D.step_target_C(d, rig, cmd, dt, rate)
        D.drive(d, rig)
        mujoco.mj_step(m, d)
        work += D.link_power(d, rig) * dt
    return abs(D.com_x(d, rig) - x0) * 100, work / (d.time - t0)

RATE = D.rate_limit(9.81)
print(f"고정 진폭 {AMP*100:.0f}cm, T={T_SIM-SETTLE:.0f}s, 변화율 제한 {RATE*100:.0f}cm/s\n")
print(f"{'lam':>5} {'전략':>22} | {'제한없음[cm]':>12} {'W':>6} | {'제한있음[cm]':>12} {'W':>6}")
print("-"*72)
for lam in (0.12, 0.20, 0.28):
    for name, pol, C0 in [
        ("고정 C=26",        lambda t: 0.26, 0.26),
        ("고정 C=30",        lambda t: 0.30, 0.30),
        ("진동 ±8cm @2Hz",   lambda t: 0.30 + 0.08*np.sin(4*np.pi*t), 0.30),
        ("진동 ±8cm @1Hz",   lambda t: 0.30 + 0.08*np.sin(2*np.pi*t), 0.30),
        ("계단 26->34 @5s",  lambda t: 0.26 if t < 5 else 0.34, 0.26),
    ]:
        d0, w0 = roll(lam, pol, C0, rate=None)
        d1, w1 = roll(lam, pol, C0, rate=RATE)
        print(f"{lam*100:5.0f} {name:>22} | {d0:12.1f} {w0:6.3f} | {d1:12.1f} {w1:6.3f}")
    print("-"*72)
