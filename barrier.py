"""
에너지 장벽 이론값 (oracle) — 시뮬레이션 없이 numpy 만으로 계산.

두 로버 합 포텐셜  U(x; C) = m g [ z(x) + z(x+C) ]
장벽  ΔU(C) = max_x U − min_x U   (수치적으로 한 주기 안에서 정확히 계산)
무차원화: ΔU / (m g A1),  A1 = 기본파 사인 진폭 = amp1/2

단일 모드 검산: ΔU/(mgA) = 4|cos(πC/λ)|  와 일치해야 함.

    python barrier.py                                   # 단일 모드, C 16~44cm
    python barrier.py --modes 0.20:0.05:0,0.10:0.025:0  # 2배조파 추가
    python barrier.py --modes 0.20:0.05:0,0.0667:0.025:0 --cmin 0.14 --cmax 0.50
"""
import argparse
import numpy as np
import rover_model as R

p = argparse.ArgumentParser()
p.add_argument("--modes", type=str, default="0.20:0.05:0")
p.add_argument("--cmin",  type=float, default=0.16)
p.add_argument("--cmax",  type=float, default=0.44)
p.add_argument("--cstep", type=float, default=0.02)
a = p.parse_args()


def parse_modes(s):
    out = []
    for tok in s.split(","):
        parts = tok.split(":")
        out.append((float(parts[0]), float(parts[1]),
                    float(parts[2]) if len(parts) > 2 else 0.0))
    return out


def barrier(C, modes, n=20000):
    """ΔU/(m g) [m] — 두 로버 합 높이의 peak-to-peak"""
    lam1 = modes[0][0]
    xs = np.linspace(0, 20 * lam1, n)          # 비정수비 모드까지 커버하도록 넉넉히
    U = R.terrain_z(xs, modes) + R.terrain_z(xs + C, modes)
    return U.max() - U.min()


def cos_bound(C, modes):
    """상한 근사: Σ 4 A_n |cos(πC/λ_n)|  (A_n = amp_n/2)"""
    return sum(4 * 0.5 * amp * abs(np.cos(np.pi * C / lam)) for lam, amp, _ in modes)


MODES = parse_modes(a.modes)
A1 = MODES[0][1] / 2
print("modes (lam[cm], amp[cm], phase):",
      "  ".join(f"({l*100:.2f}, {amp*100:.2f}, {ph:.2f})" for l, amp, ph in MODES))
print(f"{'C[cm]':>6} {'C/lam1':>7} {'ΔU/mgA1':>8} {'cos합/A1':>9}   장벽 크기")
for C in np.arange(a.cmin, a.cmax + 1e-9, a.cstep):
    dU = barrier(C, MODES) / A1
    cb = cos_bound(C, MODES) / A1
    print(f"{C*100:6.1f} {C/MODES[0][0]:7.2f} {dU:8.3f} {cb:9.3f}   " + "#" * int(dU * 5))
