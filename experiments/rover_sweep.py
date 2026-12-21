"""
연결 길이 C 스윕 — 성공 창(sweet spot) 탐색.
    python rover_sweep.py                        # 지구, 단일 모드 (lam=20cm, amp=5cm)
    python rover_sweep.py --g 1.62               # 달  (gear, T, 갇힘 문턱 자동 스케일)
    python rover_sweep.py --g 3.72 --seeds 3     # 화성, 반복 3회
    python rover_sweep.py --modes 0.20:0.05:0,0.10:0.025:0 --tag _m2    # 2배조파 추가
결과: results/rover_g{G}_lam{LAM}{tag}.csv  또는  results/rover_g{G}_modes{...}{tag}.csv
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np
import mujoco
import rover_model as R

G0 = 9.81   # 지구 중력 — 모든 스케일링의 기준

p = argparse.ArgumentParser()
p.add_argument("--g",     type=float, default=G0)
p.add_argument("--lam",   type=float, default=0.20, help="지형 주기 [m] (단일 모드)")
p.add_argument("--amp",   type=float, default=0.05, help="지형 높이 peak-to-peak [m] (단일 모드)")
p.add_argument("--modes", type=str,   default=None,
               help='다중 모드 "lam:amp:phase,lam:amp:phase" (m, m, rad). 주면 --lam/--amp 무시')
p.add_argument("--gear",  type=float, default=None,
               help="모터 기어비. 생략 시 GEAR*(g/9.81) 로 자동 (무차원수 Π 고정)")
p.add_argument("--cmin",  type=float, default=0.16)
p.add_argument("--cmax",  type=float, default=0.44)
p.add_argument("--cstep", type=float, default=0.02)
p.add_argument("--T",     type=float, default=25.0, help="지구 기준 시뮬 시간 [s]. g 에 반비례로 자동 연장")
p.add_argument("--seeds", type=int,   default=1)
p.add_argument("--tag",   type=str,   default="", help="결과 파일 이름 꼬리표 (예: _test)")
a = p.parse_args()


def parse_modes(s):
    out = []
    for tok in s.split(","):
        parts = tok.split(":")
        lam_, amp_ = float(parts[0]), float(parts[1])
        ph_ = float(parts[2]) if len(parts) > 2 else 0.0
        out.append((lam_, amp_, ph_))
    return out


MODES = parse_modes(a.modes) if a.modes else [(a.lam, a.amp, 0.0)]
LAM1  = MODES[0][0]                               # 기본파 (C/lam 표시용)
GEAR  = a.gear if a.gear is not None else R.GEAR * a.g / G0

# ---- 중력 스케일링된 측정 기준 ----
# 속도 v ∝ g 이므로, 지구에서 25초에 가는 거리를 다른 중력에서도 가도록 시간을 늘리고,
# "0.5초에 2mm 미만 = 제자리" 문턱도 g 에 비례시킨다. 안 하면 저중력에서 느린 통과가 갇힘으로 찍힌다.
T_SIM     = a.T   * (G0 / a.g)
STUCK_EPS = 0.002 * (a.g / G0)

SETTLE = 1.0
WHEELS = [f"w_{t}{i}" for t in ("A", "B") for i in range(4)]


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
    return [R.terrain_slope_deg(d.xpos[b][0], MODES) for b in touched]


def run(C, seed=0):
    m, d = R.make(C, gear=GEAR, g=a.g, modes=MODES)
    wheel_bids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, w) for w in WHEELS}

    if seed:
        rng = np.random.default_rng(seed)
        dx = rng.uniform(-0.01, 0.01)
        d.qpos[0]  += dx
        d.qpos[11] += dx

    while d.time < SETTLE:
        mujoco.mj_step(m, d)

    x0, t0 = R.com_x(d), d.time
    stuck, lastx, lastc, maxtilt = 0.0, x0, d.time, 0.0
    sl_std, sl_mean, n_cont = [], [], []

    while d.time < T_SIM:
        d.ctrl[:] = R.DRIVE
        mujoco.mj_step(m, d)
        maxtilt = max(maxtilt, R.tilt_deg(d, "rover_A"), R.tilt_deg(d, "rover_B"))

        if d.time - lastc > 0.5:
            cx = R.com_x(d)
            if abs(cx - lastx) < STUCK_EPS:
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


def save_csv(fn, rows):
    """엑셀이 파일을 열고 있어도 결과를 잃지 않도록 시간 꼬리표 파일로 대체 저장"""
    for target in (fn, fn.replace(".csv", f"_{time.strftime('%H%M%S')}.csv")):
        try:
            with open(target, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            print(f"\nsaved: {target}")
            return
        except PermissionError:
            print(f"\n[!] {target} 쓰기 실패 (파일이 열려 있음?) — 다른 이름으로 저장 시도")
    print("[!] 저장 실패 — 아래 표를 복사해 두세요")


# ---- 실행 ----
os.makedirs("results", exist_ok=True)
modes_str = ",".join(f"{l:.4f}:{amp:.4f}:{ph:.3f}" for l, amp, ph in MODES)
if a.modes:
    mtag = "_modes" + "+".join(f"{l*100:.0f}" for l, _, _ in MODES)
else:
    mtag = f"_lam{LAM1*100:.0f}"
fn = f"results/rover_g{a.g:.2f}{mtag}{a.tag}.csv"

print(f"g={a.g}  gear={GEAR:.4f}  T={T_SIM:.0f}s  stuck_eps={STUCK_EPS*1000:.2f}mm  UBL={R.BL*100:.0f}cm")
print("modes (lam[cm], amp[cm], phase): " +
      "  ".join(f"({l*100:.1f}, {amp*100:.1f}, {ph:.2f})" for l, amp, ph in MODES))
print(f"{'C[cm]':>6} {'C/UBL':>6} {'C/lam1':>7} {'v[cm/s]':>9} {'stuck':>6} "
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
    print(f"{C*100:6.1f} {C/R.BL:6.2f} {C/LAM1:7.2f} {v:9.3f} {st:6.2f} "
          f"{sstd:7.1f} {nct:6.1f}  {state} {bar}", flush=True)

    rows.append(dict(C_cm=C*100, C_UBL=C/R.BL, C_lam=C/LAM1, v_cms=v,
                     stuck_frac=st, slope_std_deg=sstd, slope_mean_deg=smen,
                     n_contact=nct, max_tilt_deg=mt, g=a.g,
                     lam_cm=LAM1*100, amp_cm=R.amp_total(MODES)*100, gear=GEAR,
                     T_sim=T_SIM, stuck_eps_mm=STUCK_EPS*1000, modes=modes_str))

save_csv(fn, rows)
