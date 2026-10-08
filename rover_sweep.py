"""
연결 길이 C 스윕 — 성공 창(sweet spot) 탐색.
    python rover_sweep.py                       # 지구중력
    python rover_sweep.py --g 1.62              # 달
    python rover_sweep.py --g 3.72 --seeds 3    # 화성, 반복 3회
결과: results/rover_g{G}_lam{LAM}.csv
"""
import argparse, os, csv
import numpy as np
import mujoco
import rover_model as R

p = argparse.ArgumentParser()
p.add_argument("--g",     type=float, default=9.81)
p.add_argument("--lam",   type=float, default=0.20, help="지형 주기 [m]")
p.add_argument("--amp",   type=float, default=0.05, help="지형 진폭 [m]")
p.add_argument("--gear",  type=float, default=R.GEAR)
p.add_argument("--cmin",  type=float, default=0.16)
p.add_argument("--cmax",  type=float, default=0.44)
p.add_argument("--cstep", type=float, default=0.02)
p.add_argument("--T",     type=float, default=25.0)
p.add_argument("--seeds", type=int,   default=1)
a = p.parse_args()

SETTLE = 1.0

A_SIN  = a.amp / 2.0                      # 사인 진폭
WHEELS = [f"w_{t}{i}" for t in ("A", "B") for i in range(4)]


def slope_deg(x):
    """그 x 위치의 지형 경사각 [deg]"""
    dzdx = A_SIN * (2*np.pi/a.lam) * np.cos(2*np.pi*x/a.lam)
    return np.degrees(np.arctan(dzdx))


def contact_slopes(m, d, wheel_bids):
    """접지(법선력>0)된 바퀴들의 지형 경사 리스트"""
    touched = set()
    for c in range(d.ncon):
        con = d.contact[c]
        for b in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
            if b in wheel_bids:
                f6 = np.zeros(6)
                mujoco.mj_contactForce(m, d, c, f6)
                if abs(f6[0]) > 0.01:
                    touched.add(b)
    return [slope_deg(d.xpos[b][0]) for b in touched]

def run(C, seed=0):
    m, d = R.make(C, lam=a.lam, amp=a.amp, gear=a.gear, g=a.g)
    wheel_bids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, w) for w in WHEELS}

    if seed:
        rng = np.random.default_rng(seed)
        d.qpos[0] += rng.uniform(-0.01, 0.01)

    while d.time < SETTLE:
        mujoco.mj_step(m, d)

    x0, t0 = R.com_x(d), d.time
    stuck, lastx, lastc, maxtilt = 0.0, x0, d.time, 0.0
    sl_std, sl_mean, n_cont = [], [], []

    while d.time < a.T:
        d.ctrl[:] = R.DRIVE
        mujoco.mj_step(m, d)
        maxtilt = max(maxtilt, R.tilt_deg(d, "rover_A"), R.tilt_deg(d, "rover_B"))

        if d.time - lastc > 0.5:
            cx = R.com_x(d)
            if abs(cx - lastx) < 0.002:
                stuck += 0.5
            lastx, lastc = cx, d.time

            s = contact_slopes(m, d, wheel_bids)
            if s:
                sl_std.append(float(np.std(s)))
                sl_mean.append(float(np.mean(s)))
                n_cont.append(len(s))

    dt = d.time - t0
    return dict(
        v=(R.com_x(d) - x0) / dt * 100,
        stuck=stuck / dt,
        tilt=maxtilt,
        slope_std=float(np.mean(sl_std)) if sl_std else 0.0,
        slope_mean=float(np.mean(sl_mean)) if sl_mean else 0.0,
        n_contact=float(np.mean(n_cont)) if n_cont else 0.0,
    )

os.makedirs("results", exist_ok=True)
fn = f"results/rover_g{a.g:.2f}_lam{a.lam*100:.0f}.csv"
print(f"g={a.g}  lam={a.lam*100:.0f}cm  amp={a.amp*100:.0f}cm  gear={a.gear}  UBL={R.BL*100:.0f}cm")
print(f"{'C[cm]':>6} {'C/UBL':>6} {'C/lam':>6} {'v[cm/s]':>9} {'stuck':>6} "
      f"{'경사std':>7} {'접지수':>6}  상태")

rows = []
for C in np.arange(a.cmin, a.cmax + 1e-9, a.cstep):
    res = [run(C, seed=s) for s in range(a.seeds)]
    v    = float(np.mean([r["v"] for r in res]))
    st   = float(np.mean([r["stuck"] for r in res]))
    mt   = float(np.max([r["tilt"] for r in res]))
    sstd = float(np.mean([r["slope_std"] for r in res]))
    smen = float(np.mean([r["slope_mean"] for r in res]))
    nct  = float(np.mean([r["n_contact"] for r in res]))

    state = "통과" if st < 0.25 else ("경계" if st < 0.75 else "갇힘")
    bar = "#" * min(25, int(abs(v) * 2))
    print(f"{C*100:6.1f} {C/R.BL:6.2f} {C/a.lam:6.2f} {v:9.3f} {st:6.2f} "
          f"{sstd:7.1f} {nct:6.1f}  {state} {bar}")

    rows.append(dict(C_cm=C*100, C_UBL=C/R.BL, C_lam=C/a.lam, v_cms=v,
                     stuck_frac=st, slope_std_deg=sstd, slope_mean_deg=smen,
                     n_contact=nct, max_tilt_deg=mt, g=a.g,
                     lam_cm=a.lam*100, amp_cm=a.amp*100, gear=a.gear))
    
with open(fn, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"\nsaved: {fn}")
