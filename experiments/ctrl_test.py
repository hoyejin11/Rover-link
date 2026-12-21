"""
C 추종 성능 — 액추에이터가 지령을 얼마나 빨리/정확히 따라오는가.

RL 설계에 직접 쓰이는 숫자를 냅니다.
  - 상승 시간: 정책이 한 번 판단한 C 가 실제로 반영되기까지 걸리는 시간
  - 최대 변화율: 파장 하나를 지나는 동안 C 를 얼마나 바꿀 수 있는가
  - 링크 힘: 물리적으로 말이 되는 크기인가 (150 N 한계에 붙으면 설계를 고쳐야 함)

    python ctrl_test.py
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco
import rover_model as R
import rover_dyn as D

MODES = [(0.20, 0.05, 0.0)]


def step_response(C_from, C_to, flat=True, drive=False, T=2.0):
    """C 계단 지령에 대한 응답. 10~90% 상승 시간, 오버슈트, 최대 힘."""
    m, d, rig = D.make_dyn(C_from, modes=MODES, flat=flat)
    D.set_target_C(d, rig, C_from)
    while d.time < 1.0:                      # 정착
        if drive:
            D.drive(d, rig)
        mujoco.mj_step(m, d)

    t0 = d.time
    D.set_target_C(d, rig, C_to)
    ts, cs, fs = [], [], []
    while d.time - t0 < T:
        if drive:
            D.drive(d, rig)
        mujoco.mj_step(m, d)
        ts.append(d.time - t0)
        cs.append(D.get_C(d, rig))
        fs.append(D.link_force(d, rig))

    ts, cs, fs = np.array(ts), np.array(cs), np.array(fs)
    sat = float(np.mean(np.abs(fs) > 0.98 * rig.flink))   # 힘 포화 시간 비율
    span = C_to - C_from
    lo, hi = C_from + 0.1 * span, C_from + 0.9 * span
    cross = lambda lvl: (ts[np.argmax(cs >= lvl)] if span > 0
                         else ts[np.argmax(cs <= lvl)])
    t10, t90 = cross(lo), cross(hi)
    overshoot = (cs.max() - C_to) if span > 0 else (C_to - cs.min())
    settle = np.nan
    tol = 0.001                               # 1 mm 이내 정착
    bad = np.where(np.abs(cs - C_to) > tol)[0]
    if len(bad) and bad[-1] + 1 < len(ts):
        settle = ts[bad[-1] + 1]
    return dict(rise_ms=(t90 - t10) * 1000, overshoot_mm=overshoot * 1000,
                settle_ms=settle * 1000, fmax=np.abs(fs).max(), sat=sat,
                final_err_mm=abs(cs[-1] - C_to) * 1000, flink=rig.flink)


def slew_test(freq_hz, C_lo=0.22, C_hi=0.38, T=8.0):
    """사인 지령을 주행 중에 따라가게 하고 추종 오차와 실제 변화율을 측정"""
    C0 = 0.5 * (C_lo + C_hi)
    m, d, rig = D.make_dyn(C0, modes=MODES)
    D.set_target_C(d, rig, C0)
    while d.time < 1.0:
        D.drive(d, rig)
        mujoco.mj_step(m, d)

    t0, x0 = d.time, D.com_x(d, rig)
    err, rate, fs = [], [], []
    while d.time - t0 < T:
        tgt = C0 + 0.5 * (C_hi - C_lo) * np.sin(2 * np.pi * freq_hz * (d.time - t0))
        D.set_target_C(d, rig, tgt)
        D.drive(d, rig)
        mujoco.mj_step(m, d)
        err.append(abs(D.get_C(d, rig) - tgt))
        rate.append(abs(D.get_Cdot(d, rig)))
        fs.append(abs(D.link_force(d, rig)))

    dist = abs(D.com_x(d, rig) - x0) * 100
    return dict(err_mean_mm=np.mean(err) * 1000, err_max_mm=np.max(err) * 1000,
                rate_max_cms=np.max(rate) * 100, fmax=np.max(fs),
                sat=float(np.mean(np.array(fs) > 0.98 * rig.flink)),
                dist_cm=dist, v_cms=dist / (d.time - t0))


if __name__ == "__main__":
    print("=" * 72)
    print("1. 계단 응답 — 평지, 정지")
    print(f"{'지령':>14} {'상승[ms]':>9} {'오버슈트[mm]':>13} {'정착[ms]':>9} "
          f"{'최대힘[N]':>10} {'포화%':>7} {'잔류[mm]':>9}")
    for cf, ct in [(0.26, 0.36), (0.36, 0.26), (0.26, 0.28), (0.26, 0.44)]:
        r = step_response(cf, ct)
        print(f"{cf*100:5.0f} -> {ct*100:3.0f}cm {r['rise_ms']:9.1f} "
              f"{r['overshoot_mm']:13.2f} {r['settle_ms']:9.1f} "
              f"{r['fmax']:10.1f} {r['sat']*100:7.1f} {r['final_err_mm']:9.3f}")

    print()
    print("2. 계단 응답 — 사인 지형(lam=20cm), 주행 중")
    print(f"{'지령':>14} {'상승[ms]':>9} {'오버슈트[mm]':>13} {'정착[ms]':>9} "
          f"{'최대힘[N]':>10} {'포화%':>7} {'잔류[mm]':>9}")
    for cf, ct in [(0.26, 0.34), (0.34, 0.26), (0.30, 0.26)]:
        r = step_response(cf, ct, flat=False, drive=True)
        print(f"{cf*100:5.0f} -> {ct*100:3.0f}cm {r['rise_ms']:9.1f} "
              f"{r['overshoot_mm']:13.2f} {r['settle_ms']:9.1f} "
              f"{r['fmax']:10.1f} {r['sat']*100:7.1f} {r['final_err_mm']:9.3f}")

    print()
    print("3. 사인 추종 — 주행 중, 22~38cm 왕복")
    print(f"{'주기[Hz]':>9} {'평균오차[mm]':>13} {'최대오차[mm]':>13} "
          f"{'최대속도[cm/s]':>15} {'최대힘[N]':>10} {'포화%':>7} {'주행[cm]':>9}")
    for f_hz in (0.25, 0.5, 1.0, 2.0):
        r = slew_test(f_hz)
        print(f"{f_hz:9.2f} {r['err_mean_mm']:13.2f} {r['err_max_mm']:13.2f} "
              f"{r['rate_max_cms']:15.1f} {r['fmax']:10.1f} {r['sat']*100:7.1f} "
              f"{r['dist_cm']:9.1f}")

    print()
    print("=" * 72)
    print("해석 기준")
    print("  상승 시간이 100ms 이내면, 12cm/s 로 20cm 파장을 지나는 1.7초 동안")
    print("  C 를 여러 번 바꿀 수 있습니다. 정책의 판단 주기를 50~100ms 로 잡으면 됩니다.")
    print("  링크 힘이 150N 에 붙으면 forcerange 를 올리거나 kp 를 낮춰야 합니다.")
