"""
λ = 20 cm 사인 지형 고정 C 스윕(results/rover_g9.81_lam20_v3.csv)에서 '빗살(comb)' 그림을 그린다.
    python make_comb_fig.py [csv]   → figures/paper/fig_comb_lam20.png
위: C 축을 따라 15 s 환산 주행 거리를 색 띠로 (정지 = 주황, 통과 = 파랑), 예측 정지선 C/λ = n/2 과 통과 대역 중심 0.75 + n/2 표시.
아래: 같은 데이터를 막대로. 오른쪽: 정지 대역 / 통과 대역 / λ/4 탈출 설명 (원고 2.2절 표현 그대로).
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "Malgun" in f or "Nanum" in f:
        font_manager.fontManager.addfont(f)
_names = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((n for n in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo"] if n in _names), "DejaVu Sans")
plt.rcParams.update({"font.family": [KFONT, "DejaVu Sans"], "font.size": 9, "axes.unicode_minus": False, "savefig.dpi": 300})

CSV = sys.argv[1] if len(sys.argv) > 1 else "results/rover_g9.81_lam20_v3.csv"
OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1f1e1c", "#6f6e69", "#d9d7d0"
ORANGE, BLUE, PALE = "#C0392B", "#2f6fb3", "#f4f3ef"

df = pd.read_csv(CSV).sort_values("C_cm")
lam = float(df.lam_cm.iloc[0]); amp = float(df.amp_cm.iloc[0]); T = float(df.T_sim.iloc[0])
C = df.C_cm.values; v = -df.v_cms.values                 # 전진 = -x
dist15 = v * 15.0                                        # 15 s 환산 주행 거리 [cm]
stuck = df.stuck_frac.values > 0.5
Cmin, Cmax = C.min() - 1, C.max() + 1

fig = plt.figure(figsize=(16 / 2.54 * 1.45, 9.2 / 2.54 * 1.45))
gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1.0], height_ratios=[0.55, 1.0], hspace=0.08, wspace=0.05,
                      left=0.075, right=0.985, top=0.88, bottom=0.14)

# ── 위: 색 띠 ───────────────────────────────────────────────────────────
ax0 = fig.add_subplot(gs[0, 0])
cmap = LinearSegmentedColormap.from_list("sp", [ORANGE, "#F2C9C5", "#cfe0f3", BLUE])
norm = Normalize(0, max(dist15.max(), 1))
for c, d, s in zip(C, dist15, stuck):
    ax0.add_patch(plt.Rectangle((c - 1, 0), 2, 1, color=cmap(norm(d)), lw=0))
    ax0.text(c, 0.5, "정지" if s else f"{d:.0f}", ha="center", va="center", fontsize=6.6,
             color="white" if (s or norm(d) > 0.6) else INK, fontweight="bold" if s else None)
ax0.set_xlim(Cmin, Cmax); ax0.set_ylim(0, 1); ax0.set_yticks([])
ax0.set_xticks([]);
for sp in ax0.spines.values(): sp.set_visible(False)
ax0.text(Cmin, 1.62, f"사인 지형 λ = {lam:.0f} cm, 높이 {amp:.0f} cm 에서 고정 C 15개 (칸 안 숫자: 15 s 주행 거리 [cm])\n"
         "주황 칸 = 멈춤, 파랑 칸 = 통과 · 주황 실선 = 예측 정지선 C/λ = n/2 · 파랑 점선 = 통과 대역 중심 0.75 + n/2",
         fontsize=7.6, color=INK, ha="left", va="bottom", linespacing=1.5)
# 예측선
n_stall = [n for n in range(1, 8) if Cmin <= n / 2 * lam <= Cmax]
n_pass = [n for n in range(0, 8) if Cmin <= (0.75 + n / 2) * lam <= Cmax]
for n in n_stall:
    x = n / 2 * lam
    ax0.plot([x, x], [1.0, 1.3], color=ORANGE, lw=1.6)
    ax0.text(x, 1.33, f"C/λ = {n/2:g}", ha="center", va="bottom", fontsize=7.2, color=ORANGE)
for n in n_pass:
    x = (0.75 + n / 2) * lam
    ax0.plot([x, x], [1.0, 1.18], color=BLUE, lw=1.2, ls=(0, (3, 2)))
    ax0.text(x, 1.2, f"{0.75+n/2:g}", ha="center", va="bottom", fontsize=6.8, color=BLUE)
ax0.set_ylim(0, 2.0)

# ── 아래: 막대 ───────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[1, 0])
ax1.set_xlim(Cmin, Cmax)
ax1.bar(C, dist15, width=1.7, color=[ORANGE if s else BLUE for s in stuck], lw=0)
for n in n_stall:
    ax1.axvline(n / 2 * lam, color=ORANGE, lw=1.0, alpha=0.5)
for n in n_pass:
    ax1.axvline((0.75 + n / 2) * lam, color=BLUE, lw=0.9, ls=(0, (3, 2)), alpha=0.6)
ax1.set_ylabel("15 s 주행 거리 [cm]")
ax1.set_xticks(C); ax1.set_xticklabels([f"{c:.0f}\n{c/lam:.1f}" for c in C], fontsize=7.2)
ax1.set_xlabel("링크 길이 C [cm]  (아랫줄: C/λ)")
ax1.grid(axis="y", color=GRID, lw=0.6); ax1.set_axisbelow(True)
for sp in ["top", "right"]: ax1.spines[sp].set_visible(False)
# λ/4 화살표: 정지선 1.5λ 에서 양쪽 통과 대역 중심으로
ax1.set_ylim(0, dist15.max() * 1.32)
x0 = 1.5 * lam; y = dist15.max() * 1.04
for sgn in (-1, 1):
    ax1.annotate("", xy=(x0 + sgn * lam / 4, y), xytext=(x0, y),
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
ax1.text(x0, y + dist15.max() * 0.02, f"정지선 1.5λ 에서 λ/4 = {lam/4:.0f} cm 이동 → 통과 대역 중심", ha="center", va="bottom", fontsize=7.2, color=INK)
# 관측 요약
n_obs = int(stuck.sum())
pred_stuck = np.array([min(abs(c / lam - n / 2) for n in range(1, 8)) < 0.125 for c in C])
agree = int((pred_stuck == stuck).sum())
ax1.text(Cmax - 0.4, dist15.max() * 1.30, f"관측: 정지 {n_obs}개 / 통과 {len(C)-n_obs}개 (C 16~44 cm)\n강체 모형(numpy, 문턱 30°) 예측 일치 13/15 (원고 4.1절)",
         fontsize=7.0, color=INK, ha="right", va="top",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6))

# ── 오른쪽: 설명 세 칸 ───────────────────────────────────────────────────
axr = fig.add_subplot(gs[:, 1]); axr.set_axis_off(); axr.set_xlim(0, 1); axr.set_ylim(0, 1)
boxes = [
    ("정지 대역", ORANGE,
     "정지 길이는 C/λ = n/2 (정수배·반정수배)에 선다.\n네 축 중 받침이 되는 둘이 같은 위상에 걸려\n무게중심 경로가 문턱(약 30°)보다 가팔라지는 길이."),
    ("통과 대역", BLUE,
     "이웃한 두 정지 길이 사이(간격 λ/2)에\n통과 대역이 있고, 그 중심은 C/λ ≈ 0.75 + n/2.\n네 축이 비탈 중간에 흩어져 경로가 평평해진다."),
    ("λ/4 탈출", INK,
     "어느 정지 길이에 걸려도 C를 약 λ/4 바꾸면\n단일 사인에서는 통과 대역에 닿는다.\n여러 파장이 겹친 지형에서는 엄밀히 성립하지\n않으므로 실측으로 확인한다 (4.5절: 6.4 cm ≈ λ₀/4)."),
]
y = 0.98
for title, col, body in boxes:
    h = 0.30
    axr.add_patch(FancyBboxPatch((0.04, y - h), 0.94, h - 0.02, boxstyle="round,pad=0.012", fc=PALE, ec=col, lw=1.2))
    axr.text(0.09, y - 0.045, title, fontsize=9, color=col, fontweight="bold", va="top")
    axr.text(0.09, y - 0.095, body, fontsize=6.6, color=INK, va="top", linespacing=1.45)
    y -= h + 0.015

fig.suptitle(f"C/λ 법칙과 통과 대역의 빗살 구조  (λ = {lam:.0f} cm 전수 탐색)", x=0.075, ha="left", fontsize=11, color=INK, fontweight="bold", y=0.975)
fig.savefig(f"{OUT}/fig_comb_lam20.png", facecolor="white")
print("saved", f"{OUT}/fig_comb_lam20.png", "| 정지", n_obs, "/ 일치", agree, "/", len(C))
