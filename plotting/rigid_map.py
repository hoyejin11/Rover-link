r"""점질량 모형 · 강체 모형 · 실험(고정 C 전수 탐색)을 같은 (λ, C) 격자에서 나란히 그린다.

    python rigid_map.py --sweep results\cstar_amp5_T15.csv --out figures\poster\fig_model_vs_sweep.png
    python rigid_map.py --out figures\poster\fig_model_vs_sweep.png          # 실험 없이 두 모형만 (λ 8~40, C 18~44)

(a) 점질량: tanθ = (2πa/λ)|cos(πC/λ)|,  a = 높이/2.  식 2에서 바로 나옴.
(b) 강체  : 네 축 바퀴중심점의 위쪽 볼록껍질 위 COM 높이 h(x0)의 최대 경사 (barrier.py 와 같은 계산).
(c) 실험  : 전수 탐색 표. 열 이름은 lam/lam_cm, C/C_cm, dist/dist_cm/v_cms 를 자동으로 찾는다.
            --sweep 을 주면 그 표의 λ, C 값을 격자로 쓰고 두 모형도 같은 격자에서 계산한다.
세 칸 모두 "정지"(15 s 주행 5 cm 미만)를 주황으로 칠하고 C = (k/2)·λ 선을 긋는다 (정수 실선, 반정수 파선).
가로 λ, 세로 C (원고 그림 5 와 같은 방향).
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, glob
import numpy as np
import pandas as pd
import matplotlib
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap

for f in font_manager.findSystemFonts():
    if "malgun" in f.lower() or "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "savefig.dpi": 200, "font.size": 10.5})

p = argparse.ArgumentParser()
p.add_argument("--sweep", default=None, help="전수 탐색 CSV (글롭 가능). 없으면 두 모형만")
p.add_argument("--lams", default="8:41:1", help="실험 파일이 없을 때 λ [cm] 시작:끝:간격")
p.add_argument("--cs", default="18:45:1", help="실험 파일이 없을 때 C [cm] 시작:끝:간격")
p.add_argument("--height", type=float, default=5.0, help="지형 높이 peak-to-peak [cm]")
p.add_argument("--d", type=float, default=None, help="축간거리 [cm] (기본: rover_model)")
p.add_argument("--r", type=float, default=None, help="바퀴 반지름 [cm] (기본: rover_model)")
p.add_argument("--thresh", type=float, default=30.0, help="모형 정지 문턱 [deg] (sinθ = (4/8)Π → 29.7°)")
p.add_argument("--stall-cm", type=float, default=5.0, help="실험에서 정지로 볼 15 s 주행 거리 [cm]")
p.add_argument("--integer-lams", action="store_true", help="정수 λ 만 사용 (원고 그림 5 의 33 λ × 14 C = 462칸과 맞춤)")
p.add_argument("--out", default="fig_model_vs_sweep.png")
a = p.parse_args()

try:
    import rover_model as R
    D_WB, R_W = (a.d or 2 * R.WX * 100), (a.r or R.WR * 100)
except Exception:
    D_WB, R_W = (a.d or 9.0), (a.r or 3.5)
    print(f"rover_model 없음 → d = {D_WB} cm, r = {R_W} cm 사용")


def pick(df, names):
    for n in names:
        if n in df.columns:
            return n
    raise SystemExit(f"열을 못 찾음 {names}. 파일의 열: {list(df.columns)}")


# ---------- 실험 표 ----------
E = None
if a.sweep:
    files = sorted(glob.glob(a.sweep))
    if not files:
        raise SystemExit(f"--sweep 에 맞는 파일이 없습니다: {a.sweep}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cl = pick(df, ["lam_cm", "lam", "lambda_cm", "lambda", "lam_m"])
    cc = pick(df, ["C_cm", "C", "c_cm", "c", "C_m"])
    cd = pick(df, ["dist_cm", "dist", "x_cm", "d_cm", "v_cms", "v"])
    lam_v = df[cl].to_numpy(dtype=float); C_v = df[cc].to_numpy(dtype=float); dist_v = df[cd].to_numpy(dtype=float)
    if lam_v.max() < 2: lam_v = lam_v * 100            # m → cm
    if C_v.max() < 2: C_v = C_v * 100
    if cd in ("v_cms", "v"): dist_v = dist_v * 15      # 속도 → 15 s 거리
    lam_v, C_v = np.round(lam_v, 1), np.round(C_v, 1)
    if a.integer_lams:
        keep = np.isclose(lam_v, np.round(lam_v))
        lam_v, C_v, dist_v = lam_v[keep], C_v[keep], dist_v[keep]
    LAMS = np.array(sorted(set(lam_v))); CS = np.array(sorted(set(C_v)))
    E = np.full((len(LAMS), len(CS)), np.nan)
    for lv, cv, dv in zip(lam_v, C_v, dist_v):
        E[np.searchsorted(LAMS, lv), np.searchsorted(CS, cv)] = float(dv < a.stall_cm)
    print(f"실험 파일 {len(files)}개, 열 {cl}/{cc}/{cd}: λ {LAMS[0]:g}~{LAMS[-1]:g} ({len(LAMS)}개), "
          f"C {CS[0]:g}~{CS[-1]:g} ({len(CS)}개), 거리 {dist_v.min():.1f}~{dist_v.max():.1f} cm, 칸 {len(lam_v)}")
else:
    lo, hi, st = (float(x) for x in a.lams.split(":")); LAMS = np.arange(lo, hi, st)
    lo, hi, st = (float(x) for x in a.cs.split(":")); CS = np.arange(lo, hi, st)

# ---------- 두 모형 ----------
amp = a.height / 2
_xx = np.linspace(-R_W, R_W, 121); _yy = np.sqrt(R_W ** 2 - _xx ** 2)


def z(x, lam):
    return amp * np.sin(2 * np.pi * x / lam)


def wheel_center_h(xc, lam):
    return np.max(z(xc + _xx, lam) + _yy)


def body_h(x0, C, lam):
    ax = np.array([x0 - D_WB / 2, x0 + D_WB / 2, x0 + C - D_WB / 2, x0 + C + D_WB / 2])
    h = np.array([wheel_center_h(x, lam) for x in ax])
    xc = x0 + C / 2
    best = -np.inf
    for i in range(4):
        for j in range(i + 1, 4):
            if not (ax[i] <= xc <= ax[j]):
                continue
            line = h[i] + (ax - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i])
            if np.all(h <= line + 1e-9):
                best = max(best, h[i] + (xc - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i]))
    return best


def rigid_maxslope(C, lam, n=200):
    x0 = np.linspace(0, lam, n + 1)
    hs = np.array([body_h(x, C, lam) for x in x0])
    return np.degrees(np.arctan(np.abs(np.gradient(hs, x0)).max()))


def point_maxslope(C, lam):
    return np.degrees(np.arctan((2 * np.pi * amp / lam) * abs(np.cos(np.pi * C / lam))))


P = np.array([[point_maxslope(C, lam) for C in CS] for lam in LAMS])
Rg = np.array([[rigid_maxslope(C, lam) for C in CS] for lam in LAMS])
stall_P, stall_R = P > a.thresh, Rg > a.thresh
print(f"격자 {len(LAMS)} λ × {len(CS)} C = {P.size}칸.  정지 예측: 점질량 {stall_P.sum()}칸, 강체 {stall_R.sum()}칸")
if E is not None:
    have = ~np.isnan(E)
    agreeR = (stall_R[have] == (E[have] > 0.5)).mean(); agreeP = (stall_P[have] == (E[have] > 0.5)).mean()
    print(f"실험 칸 {have.sum()}개 (정지 {int(np.nansum(E))}칸).  일치율: 강체 {100 * agreeR:.0f}%, 점질량 {100 * agreeP:.0f}%")


# ---------- 그림 ----------
def draw(ax, M, title):
    cmap = ListedColormap(["#F3F4F7", "#C0392B"])
    dl = (LAMS[1] - LAMS[0]) if len(LAMS) > 1 else 1; dc = (CS[1] - CS[0]) if len(CS) > 1 else 1
    ax.pcolormesh(LAMS, CS, np.nan_to_num(M.T, nan=0.0), cmap=cmap, vmin=0, vmax=1, shading="nearest", edgecolors="white", linewidth=0.4)
    x0, x1, y0, y1 = LAMS[0] - dl / 2, LAMS[-1] + dl / 2, CS[0] - dc / 2, CS[-1] + dc / 2
    for k in range(1, 10):          # C = (k/2)·λ : 정수 실선, 반정수 파선
        r = k / 2
        xs = np.array([x0, x1]); ax.plot(xs, xs * r, color="#1A1F2B", lw=1.1 if k % 2 == 0 else 0.9, ls="-" if k % 2 == 0 else "--")
        if y0 <= x1 * r <= y1:
            ax.text(x1 - 0.2, x1 * r, f"C/λ={r:g}", ha="right", va="bottom", fontsize=8, color="#1A1F2B", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
        elif x0 <= y1 / r <= x1:
            ax.text(y1 / r, y1 - 0.2, f"C/λ={r:g}", ha="center", va="top", fontsize=8, color="#1A1F2B", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xlabel("지형 파장 λ [cm]"); ax.set_title(title, loc="left", fontsize=11)


n = 3 if E is not None else 2
fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 4.2), sharey=True)
draw(axs[0], stall_P, "(a) 점질량 모형 예측")
draw(axs[1], stall_R, "(b) 강체 받침 모형 예측")
if E is not None:
    draw(axs[2], E, f"(c) 전수 실험 {int(have.sum())}회")
axs[0].set_ylabel("링크 길이 C [cm]")
axs[0].plot([], [], color="#1A1F2B", lw=1.1, label="C/λ = 정수")
axs[0].plot([], [], color="#1A1F2B", lw=0.9, ls="--", label="C/λ = 반정수")
axs[0].bar([0], [0], color="#C0392B", label=f"정지 (15 s에 {a.stall_cm:g} cm 미만)")
axs[0].legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.9)
fig.suptitle(f"높이 {a.height:g} cm 사인 지형, 문턱 {a.thresh:g}°, d = {D_WB:g} cm, r = {R_W:g} cm", x=0.01, ha="left", fontsize=10, color="#5B6B86")
fig.tight_layout()
fig.savefig(a.out, facecolor="white")
pd.DataFrame({"lam_cm": np.repeat(LAMS, len(CS)), "C_cm": np.tile(CS, len(LAMS)), "point_deg": P.ravel(), "rigid_deg": Rg.ravel(),
              **({"exp_stall": E.ravel()} if E is not None else {})}).to_csv(a.out.rsplit(".", 1)[0] + ".csv", index=False)
print("saved", a.out)
