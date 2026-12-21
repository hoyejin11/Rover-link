"""
논문 그림 생성 — results/*_v3.csv 를 읽어 figures/ 에 PNG(300dpi)+PDF 저장.
    python make_figures.py
    python make_figures.py --results results --out figures
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import spearmanr
import rover_model as R

p = argparse.ArgumentParser()
p.add_argument("--results", default="results")
p.add_argument("--out",     default="figures")
p.add_argument("--thresh",  type=float, default=30.0)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---------- 폰트 (한글) ----------
for cand in ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR"]:
    if any(cand in f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = cand; break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.linewidth": 0.8,
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "grid.color": "#e6e5e1"})

# ---------- 색 (검증된 팔레트: 지구 파랑, 화성 주황, 달 청록) ----------
COL = {"Earth": "#2a78d6", "Mars": "#eb6834", "Moon": "#1baf7a"}
MK  = {"Earth": "o", "Mars": "s", "Moon": "^"}
LAB = {"Earth": "지구 (g=9.81)", "Mars": "화성 (g=3.72)", "Moon": "달 (g=1.62)"}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9892"
PASS, TRAP = "#2a78d6", "#e34948"

# ---------- 데이터 ----------
def load(pattern):
    fs = sorted(glob.glob(os.path.join(a.results, pattern)))
    if not fs: raise SystemExit(f"없음: {pattern}")
    return pd.read_csv(fs[-1])
D = {"Earth": load("rover_g9.81_lam20*_v3.csv"), "Mars": load("rover_g3.72_lam20*_v3.csv"),
     "Moon": load("rover_g1.62_lam20*_v3.csv")}
F = {"m2": load("rover_g9.81_modes20+10*_m2v3.csv"), "m3": load("rover_g9.81_modes20+7*_m3v3.csv")}
MODES = {"single": [(0.20, 0.05, 0.0)],
         "m2": [(0.20, 0.05, 0.0), (0.10, 0.025, 0.0)],
         "m3": [(0.20, 0.05, 0.0), (0.066667, 0.025, 0.0)]}

# ---------- 모델 ----------
D_WB, R_W = 2 * R.WX, R.WR
_xx = np.linspace(-R_W, R_W, 121); _yy = np.sqrt(R_W**2 - _xx**2)
def wheel_h(xc, modes): return np.max(R.terrain_z(xc + _xx, modes) + _yy)
def body_h(x0, C, modes):
    ax = np.array([x0 - D_WB/2, x0 + D_WB/2, x0 + C - D_WB/2, x0 + C + D_WB/2])
    h = np.array([wheel_h(x, modes) for x in ax]); xc = x0 + C/2; best = -np.inf
    for i in range(4):
        for j in range(i+1, 4):
            if not (ax[i] <= xc <= ax[j]): continue
            line = h[i] + (ax - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i])
            if np.all(h <= line + 1e-9):
                best = max(best, h[i] + (xc - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i]))
    return best
def rigid_climb(C, modes, n=400):
    lam1 = modes[0][0]; xs = np.linspace(0, lam1, n+1)
    hs = np.array([body_h(x, C, modes) for x in xs]); g = np.gradient(hs, xs)
    return np.degrees(np.arctan(max(np.max(-g), 0.0)))
def point_dU(C, modes, n=20000):
    xs = np.linspace(0, 20*modes[0][0], n); U = R.terrain_z(xs, modes) + R.terrain_z(xs + C, modes)
    return (U.max() - U.min()) / (modes[0][1] / 2)

Cfine = np.linspace(0.16, 0.44, 141)
climb_fine = {k: np.array([rigid_climb(c, m) for c in Cfine]) for k, m in MODES.items()}
point_fine = np.array([point_dU(c, MODES["single"]) for c in Cfine])
xf = Cfine / 0.20

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("saved", name)

def shade_trap(ax, climb, x, thresh):
    ax.fill_between(x, 0, 1, where=climb > thresh, transform=ax.get_xaxis_transform(),
                    color="#f3e0df", alpha=0.6, lw=0, zorder=0)

# ======================= 그림 1: 통과/갇힘 vs C/λ, 세 중력 + 강체 모델 =======================
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.12})
shade_trap(a1, climb_fine["single"], xf, a.thresh); shade_trap(a2, climb_fine["single"], xf, a.thresh)
for i, k in enumerate(["Earth", "Mars", "Moon"]):
    d = D[k]; off = (i - 1) * 0.012
    a1.plot(d.C_lam + off, d.stuck_frac, MK[k], color=COL[k], ms=6.5, mec="white", mew=0.8,
            label=LAB[k], zorder=3)
a1.set_ylabel("정지 비율  stuck_frac")
a1.set_ylim(-0.05, 1.08); a1.set_yticks([0, 0.5, 1])
a1.axhline(0.25, color=MUTED, lw=0.8, ls=":", zorder=1)
a1.text(0.805, 0.30, "통과 ↓", color=INK2, fontsize=8.5, ha="left", va="bottom")
a1.legend(loc="center left", frameon=False, handletextpad=0.4)
a1.grid(axis="y", lw=0.6)
a2.plot(xf, climb_fine["single"], color=INK, lw=2, label="강체 차량 모델: COM 궤적 최대 오르막")
a2.axhline(a.thresh, color=INK2, lw=1, ls="--")
a2.text(1.21, a.thresh + 0.6, f"모터 한계 ≈ {a.thresh:.0f}°", color=INK2, fontsize=8.5, ha="left", va="bottom")
a2.set_ylabel("오르막 경사 [°]"); a2.set_ylim(18, 38); a2.set_yticks([20, 25, 30, 35])
a2.set_xlabel("연결 길이 / 지형 파장   C/λ"); a2.set_xlim(0.75, 2.25)
a2.set_xticks(np.arange(0.8, 2.21, 0.2))
a2.legend(loc="upper left", frameon=False)
a2.grid(axis="y", lw=0.6)
a1.set_title("연결 길이에 따른 통과/정지 — 세 중력 15/15 일치, 강체 모델 13/15", loc="left", color=INK)
save(fig, "fig1_stuck_vs_C")

# ======================= 그림 2: v/g 붕괴 =======================
fig, ax = plt.subplots(figsize=(6.4, 3.4))
shade_trap(ax, climb_fine["single"], xf, a.thresh)
for i, k in enumerate(["Earth", "Mars", "Moon"]):
    d = D[k]; off = 0.0
    ax.plot(d.C_lam + off, -d.v_cms / d.g.iloc[0], MK[k] + "-", color=COL[k], ms=6.5, mec="white", mew=0.8,
            lw=1.2, label=LAB[k], zorder=3)
ax.set_xlabel("C/λ"); ax.set_ylabel("v / g   [(cm/s)/(m/s²)]")
ax.set_xlim(0.75, 2.25); ax.set_xticks(np.arange(0.8, 2.21, 0.2)); ax.set_ylim(-0.05, 1.45)
ax.legend(frameon=False, loc="upper left", ncol=3, columnspacing=1.2)
ax.grid(axis="y", lw=0.6)
ax.set_title("중력 스케일링 — Π 고정 시 v/g 가 세 중력에서 겹침 (3% 이내)", loc="left", color=INK)
save(fig, "fig2_v_over_g")

# ======================= 그림 3: 점질량 vs 강체 — 예측 대 관측 =======================
E = D["Earth"]
pt = np.array([point_dU(c/100, MODES["single"]) for c in E.C_cm])
rg = np.array([rigid_climb(c/100, MODES["single"]) for c in E.C_cm])
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, gridspec_kw={"wspace": 0.12})
for axx, xval, xlab, ttl in [(b1, pt, "점질량 모델 예측 장벽  ΔU / mgA", "(a) 점질량 모델"),
                             (b2, rg, "강체 모델 예측 최대 오르막 [°]", "(b) 강체 차량 모델")]:
    col = np.where(E.stuck_frac < 0.25, PASS, TRAP)
    axx.scatter(xval, E.stuck_frac, c=col, s=42, edgecolor="white", lw=0.8, zorder=3)
    for cx, xv, sv in zip(E.C_cm, xval, E.stuck_frac):          # C=30 (C/λ=1.5) 와 C=16 만 표시
        if round(cx) == 30:
            axx.annotate("C=30 (C/λ=1.5)", (xv, sv), xytext=(14, -22), textcoords="offset points",
                         fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        if round(cx) == 16:
            axx.annotate("C=16 (바퀴 접촉)", (xv, sv), xytext=(-40, -26), textcoords="offset points",
                         fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    rho, pv = spearmanr(xval, E.stuck_frac)
    axx.text(0.03, 0.70, f"Spearman ρ = {rho:+.2f}\np = {pv:.3f}", transform=axx.transAxes, fontsize=9, color=INK)
    axx.set_xlabel(xlab); axx.set_title(ttl, loc="left"); axx.grid(axis="y", lw=0.6)
b1.set_ylabel("관측 정지 비율 (지구)"); b1.set_yticks([0, 0.5, 1])
b2.axvline(a.thresh, color=INK2, lw=1, ls="--"); b2.text(a.thresh + 0.3, 0.5, "30°", color=INK2, fontsize=8.5)
b1.scatter([], [], c=PASS, s=42, label="통과"); b1.scatter([], [], c=TRAP, s=42, label="정지")
b1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.28))
fig.suptitle("같은 데이터, 두 모델 — 점질량은 무관(ΔU=0 에서 정지), 강체는 문턱 30° 로 분리", x=0.01, y=1.04, ha="left", fontsize=11)
save(fig, "fig3_model_comparison")

# ======================= 그림 4: 푸리에 =======================
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.0), sharex=True,
                        gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.12, "wspace": 0.1})
for j, (k, ttl) in enumerate([("m2", "2배조파 추가  $\\lambda_2$ = 10 cm"), ("m3", "3배조파 추가  $\\lambda_2$ = 6.7 cm")]):
    d = F[k]; top, bot = axs[0, j], axs[1, j]
    shade_trap(top, climb_fine[k], xf, a.thresh); shade_trap(bot, climb_fine[k], xf, a.thresh)
    col = np.where(d.stuck_frac < 0.25, PASS, TRAP)
    top.scatter(d.C_lam, d.stuck_frac, c=col, s=42, edgecolor="white", lw=0.8, zorder=3)
    top.set_ylim(-0.05, 1.08); top.set_yticks([0, 0.5, 1]); top.grid(axis="y", lw=0.6)
    top.set_title(ttl, loc="left")
    bot.plot(xf, climb_fine[k], color=INK, lw=2); bot.axhline(a.thresh, color=INK2, lw=1, ls="--")
    bot.set_ylim(18, 56); bot.set_yticks([20, 30, 40, 50]); bot.grid(axis="y", lw=0.6)
    bot.set_xlabel("C/$\\lambda_1$"); bot.set_xlim(0.75, 2.25); bot.set_xticks(np.arange(0.8, 2.21, 0.2))
    rg = np.array([rigid_climb(c/100, MODES[k]) for c in d.C_cm])
    acc = np.mean((rg > a.thresh) == (d.stuck_frac.values > 0.5))
    bot.text(0.03, 0.86, f"강체 모델 {int(round(acc*15))}/15", transform=bot.transAxes, fontsize=9, color=INK)
axs[0, 0].set_ylabel("정지 비율"); axs[1, 0].set_ylabel("오르막 경사 [°]")
axs[0, 0].scatter([], [], c=PASS, s=42, label="통과"); axs[0, 0].scatter([], [], c=TRAP, s=42, label="정지")
axs[0, 0].legend(frameon=False, loc="center left")
axs[1, 1].text(2.21, a.thresh + 0.8, "30°", color=INK2, fontsize=8.5, ha="right")
fig.suptitle("다중 모드 지형 — 같은 강체 모델, 같은 문턱 30°", x=0.01, y=0.97, ha="left", fontsize=11)
save(fig, "fig4_fourier")
print("done ->", a.out)
