"""
접지 바퀴 진단 — 갇힘 메커니즘 분석용.

갇힌 순간(또는 임의 시점)에 8개 바퀴 각각의
  - 지형 위상        (0.25=마루, 0.75=골짜기)
  - 지형 높이
  - 지형 경사각      (dz/dx 의 arctan)
  - 접촉 수직력      (0이면 공중에 떠 있음)
을 출력한다.

사용법:
    python wheel_diag.py                 # C=26, 30, 34cm 비교
    python wheel_diag.py 0.30            # C=30cm 하나만
    python wheel_diag.py 0.30 --g 1.62   # 달 중력
"""
import sys, argparse
import numpy as np
import mujoco
import rover_model as R

p = argparse.ArgumentParser()
p.add_argument("C", nargs="?", type=float, default=None, help="연결 길이 [m]")
p.add_argument("--lam", type=float, default=0.20)
p.add_argument("--amp", type=float, default=0.05)
p.add_argument("--g",   type=float, default=9.81)
p.add_argument("--T",   type=float, default=20.0, help="이 시점까지 돌린 뒤 관찰")
a = p.parse_args()

A_SIN = a.amp / 2.0          # 사인 진폭 (amp 는 골짜기~마루 전체 높이차)

def terrain_z(x):
    return A_SIN * (1 + np.sin(2*np.pi*x/a.lam))

def terrain_slope_deg(x):
    dzdx = A_SIN * (2*np.pi/a.lam) * np.cos(2*np.pi*x/a.lam)
    return np.degrees(np.arctan(dzdx))

def wheel_normal_force(m, d, body_name):
    """그 바퀴에 걸린 접촉 법선력의 크기 합"""
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
    total = 0.0
    for c in range(d.ncon):
        con = d.contact[c]
        if bid in (m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]):
            f6 = np.zeros(6)
            mujoco.mj_contactForce(m, d, c, f6)
            total += abs(f6[0])      # 법선 성분
    return total

def analyze(C):
    m, d = R.make(C, lam=a.lam, amp=a.amp, g=a.g)
    while d.time < 1.0:                  # 착지 안정화
        mujoco.mj_step(m, d)
    x_start = R.com_x(d)
    while d.time < a.T:                  # 구동
        d.ctrl[:] = R.DRIVE
        mujoco.mj_step(m, d)
    moved = (R.com_x(d) - x_start) * 100

    print(f"\n{'='*72}")
    print(f"C={C*100:.0f}cm   C/lam={C/a.lam:.2f}   cos(piC/lam)={np.cos(np.pi*C/a.lam):+.3f}   "
          f"g={a.g}   이동거리={moved:+.2f}cm")
    print(f"{'='*72}")
    print(f"{'바퀴':>6} {'위상':>7} {'위치':>7} {'높이[cm]':>9} {'경사[deg]':>10} {'접촉력[N]':>10}")

    contact_slopes = []
    for tag in ("A", "B"):
        for i in range(4):
            bn = f"w_{tag}{i}"
            x  = d.body(bn).xpos[0]
            ph = (x / a.lam) % 1.0
            fz = wheel_normal_force(m, d, bn)
            th = terrain_slope_deg(x)
            loc = "마루" if 0.15 < ph < 0.35 else ("골짜기" if 0.65 < ph < 0.85 else "경사면")
            mark = "" if fz > 0.01 else "  (공중)"
            if fz > 0.01:
                contact_slopes.append(th)
            print(f"{bn:>6} {ph:7.3f} {loc:>7} {terrain_z(x)*100:9.1f} {th:10.1f} {fz:10.2f}{mark}")

    if contact_slopes:
        s = np.array(contact_slopes)
        print(f"  접지 {len(s)}/8개 | 경사 평균 {s.mean():+.1f}deg, "
              f"표준편차 {s.std():.1f}deg, 범위 [{s.min():+.1f}, {s.max():+.1f}]")
        print(f"  --> 경사 다양성(표준편차)이 작을수록 모든 바퀴가 같은 조건 = 갇히기 쉬움")

if a.C is not None:
    analyze(a.C)
else:
    for C in (0.26, 0.30, 0.34):
        analyze(C)
