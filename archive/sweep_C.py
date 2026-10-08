"""
연결 길이 C 스윕 — 성공 창(sweet spot) 탐색.
    python sweep_C.py                      # 기본: 지구중력, lam=7cm
    python sweep_C.py --g 1.62             # 달 중력
    python sweep_C.py --lam 0.08 --seeds 3
결과는 results/sweep_g{G}_lam{LAM}.csv 로 저장.
"""
import argparse, os, csv
import numpy as np
import mujoco
import model as M

p = argparse.ArgumentParser()
p.add_argument("--g",     type=float, default=9.81, help="중력 [m/s^2]")
p.add_argument("--lam",   type=float, default=0.07, help="지형 주기 [m]")
p.add_argument("--cmin",  type=float, default=0.08)
p.add_argument("--cmax",  type=float, default=0.18)
p.add_argument("--cstep", type=float, default=0.005)
p.add_argument("--T",     type=float, default=18.0, help="구동 시간 [s]")
p.add_argument("--seeds", type=int,   default=1,    help="조건당 반복 수")
a = p.parse_args()

SETTLE = 1.0

def run(C, seed=0):
    m, d = M.make(C, lam=a.lam, gravity=a.g)
    if seed:                       # 초기 자세를 미세하게 흔들어 시드 효과
        rng = np.random.default_rng(seed)
        d.qpos[0] += rng.uniform(-0.004, 0.004)
        d.qpos[7] += rng.uniform(-0.004, 0.004)
    while d.time < SETTLE:
        mujoco.mj_step(m, d)
    x0, t0 = M.com_x(d), d.time
    stuck_t, last_x, last_check = 0.0, x0, d.time
    while d.time < a.T:
        d.ctrl[:] = M.gait_ctrl(d.time, ramp_from=t0)
        mujoco.mj_step(m, d)
        if d.time - last_check > 0.5:          # 0.5초마다 갇힘 판정
            if abs(M.com_x(d) - last_x) < 0.0015:
                stuck_t += 0.5
            last_x, last_check = M.com_x(d), d.time
    dt = d.time - t0
    return (M.com_x(d) - x0) / dt * 100, stuck_t / dt   # v[cm/s], 갇힘 비율

os.makedirs("results", exist_ok=True)
fn = f"results/sweep_g{a.g:.2f}_lam{a.lam*100:.0f}.csv"
print(f"g={a.g} m/s^2   lam={a.lam*100:.1f}cm   UBL={M.L*100:.1f}cm   -> {fn}")
print(f"{'C[cm]':>6} {'C/UBL':>6} {'C/lam':>6} {'v[cm/s]':>9} {'stuck':>6}")

rows = []
for C in np.arange(a.cmin, a.cmax + 1e-9, a.cstep):
    vs, ss = [], []
    for s in range(a.seeds):
        v, st = run(C, seed=s)
        vs.append(v); ss.append(st)
    v, st = float(np.mean(vs)), float(np.mean(ss))
    bar = "#" * max(0, int(v * 15))
    print(f"{C*100:6.1f} {C/M.L:6.2f} {C/a.lam:6.2f} {v:9.3f} {st:6.2f} {bar}")
    rows.append(dict(C_cm=C*100, C_UBL=C/M.L, C_lam=C/a.lam,
                     v_cms=v, stuck_frac=st, g=a.g, lam_cm=a.lam*100))

with open(fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"\nsaved: {fn}")
