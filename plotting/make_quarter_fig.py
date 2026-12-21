"""
λ/4 탈출 설명 그림.
  위: C/λ 수직선. 정지선(기둥) n/2 와 통과 대역 중심 0.75 + n/2. 어느 기둥에서든 λ/4 가면 통과 대역.
  아래: 같은 사인 지형 위에서 C = λ (같은 박자, 둘 다 마루) 와 C = 1.25λ (4분의 1박 어긋남, 하나는 비탈 중간).
    python make_quarter_fig.py [lam_cm]   → figures/paper/fig_quarter_escape.png
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Circle

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "Malgun" in f or "Nanum" in f:
        font_manager.fontManager.addfont(f)
_names = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((n for n in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo"] if n in _names), "DejaVu Sans")
plt.rcParams.update({"font.family": [KFONT, "DejaVu Sans"], "font.size": 9, "axes.unicode_minus": False, "savefig.dpi": 300})

lam = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1f1e1c", "#6f6e69", "#d9d7d0"
ORANGE, BLUE, PALE, SAND = "#C0392B", "#2f6fb3", "#f4f3ef", "#e9e6dc"

fig = plt.figure(figsize=(16 / 2.54 * 1.45, 9.6 / 2.54 * 1.45))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.45, left=0.05, right=0.98, top=0.9, bottom=0.08)

# ───────────── 위: C/λ 수직선 ─────────────
ax = fig.add_subplot(gs[0]); ax.set_axis_off()
r0, r1 = 0.3, 2.7
ax.set_xlim(r0 - 0.1, r1 + 0.1); ax.set_ylim(-1.6, 2.45)
ax.plot([r0, r1], [0, 0], color=INK, lw=1.2)
stalls = [n / 2 for n in range(1, 6)]           # 0.5 … 2.5
passes = [0.75 + n / 2 for n in range(0, 4)]    # 0.75 … 2.25
for s in stalls:
    ax.plot([s, s], [0, 1.25], color=ORANGE, lw=5, solid_capstyle="butt")
    ax.text(s, 1.33, "정지", ha="center", va="bottom", fontsize=8.5, color=ORANGE, fontweight="bold")
    ax.text(s, -0.28, f"{s:g}", ha="center", va="top", fontsize=8.5, color=ORANGE)
    ax.text(s, -0.62, f"{s*lam:.0f} cm", ha="center", va="top", fontsize=7.2, color=MUTED)
for p in passes:
    ax.add_patch(FancyBboxPatch((p - 0.17, 0.08), 0.34, 0.95, boxstyle="round,pad=0.02", fc="#dbe7f5", ec=BLUE, lw=1.0))
    ax.text(p, 0.56, "통과", ha="center", va="center", fontsize=8.5, color=BLUE, fontweight="bold")
    ax.text(p, -0.28, f"{p:g}", ha="center", va="top", fontsize=8.5, color=BLUE)
    ax.text(p, -0.62, f"{p*lam:.0f} cm", ha="center", va="top", fontsize=7.2, color=MUTED)
# λ/4 화살표: 기둥 1.5 에서 양쪽으로
s = 1.5; y = 1.62
for sgn in (-1, 1):
    ax.annotate("", xy=(s + sgn * 0.25, y), xytext=(s, y),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0))
    ax.text(s + sgn * 0.125, y + 0.08, "λ/4", ha="center", va="bottom", fontsize=8.5, color=INK)
# 기둥 간격 λ/2
ax.annotate("", xy=(1.0, -1.05), xytext=(1.5, -1.05), arrowprops=dict(arrowstyle="<|-|>", color=MUTED, lw=1.0, shrinkA=0, shrinkB=0))
ax.text(1.25, -1.12, "정지선 간격 λ/2", ha="center", va="top", fontsize=7.8, color=MUTED)
# 링크 범위 표시
ax.plot([18 / lam, 44 / lam], [-1.45, -1.45], color=INK, lw=1.0)
for x in (18 / lam, 44 / lam):
    ax.plot([x, x], [-1.55, -1.35], color=INK, lw=1.0)
ax.text((18 + 44) / 2 / lam, -1.5, f"링크 범위 18~44 cm  (폭 26 cm ≥ λ/2)", ha="center", va="top", fontsize=7.4, color=INK)
ax.text(r0 - 0.08, -0.28, "C/λ", ha="right", va="top", fontsize=8.5, color=INK)
ax.text(r0 - 0.08, -0.62, f"λ = {lam:.0f} cm", ha="right", va="top", fontsize=7.2, color=MUTED)
ax.text(r0 - 0.1, 2.42, "정지선은 λ/2 마다 서 있고, 통과 대역 중심은 그 사이 한가운데다.  →  어느 정지선에서든 가장 가까운 통과 대역까지 λ/4",
        ha="left", va="top", fontsize=9, color=INK)

# ───────────── 아래: 박자 그림 ─────────────
ax2 = fig.add_subplot(gs[1]); ax2.set_axis_off()
L = 2.6  # 보여 줄 길이 [λ]
x = np.linspace(0, L, 800)
A = 0.18
z = A * np.sin(2 * np.pi * (x - 0.25))        # x = 0.25, 1.25, 2.25 에서 마루... 실제로는 x=0.5,1.5,2.5 가 마루
# 마루: sin(2π(x-0.25)) = 1 → x - 0.25 = 0.25 → x = 0.5, 1.5, 2.5
def row(y0, C_lam, color, title, note):
    ax2.fill_between(x, y0 - 0.5, y0 + z, color=SAND, lw=0)
    ax2.plot(x, y0 + z, color=MUTED, lw=1.0)
    xf = 2.0                                   # 앞 로버: 골 바닥 (sin(2π(x-0.25)) = -1 → x = 1.0, 2.0)
    xr = xf - C_lam                            # 뒤 로버
    H = 0.46                                   # 바퀴 중심에서 몸통(링크)까지 높이: 마루에 걸리지 않게
    zf = A * np.sin(2 * np.pi * (xf - 0.25)); zr = A * np.sin(2 * np.pi * (xr - 0.25))
    for xx, zz, lab in ((xf, zf, "앞"), (xr, zr, "뒤")):
        ax2.plot(xx, y0 + zz + 0.09, "o", ms=15, mfc=color, mec="white", mew=1.4, zorder=5)
        ax2.text(xx, y0 + zz + 0.09, lab, ha="center", va="center", fontsize=7.2, color="white", zorder=6, fontweight="bold")
        ax2.plot([xx, xx], [y0 + zz + 0.09, y0 + zz + H], color=color, lw=2.0, zorder=4)
    ax2.plot([xr, xf], [y0 + zr + H, y0 + zf + H], color=color, lw=3.0, zorder=4, solid_capstyle="round")
    # 앞에 놓인 오르막 표시
    ax2.annotate("", xy=(xf + 0.42, y0 + A * 0.9 + 0.05), xytext=(xf + 0.08, y0 - A + 0.05),
                 arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, ls=(0, (3, 2)), shrinkA=0, shrinkB=0))
    ax2.text(0.0, y0 + 0.62, title, ha="left", va="bottom", fontsize=9, color=color, fontweight="bold")
    ax2.text(L, y0 + 0.56, note, ha="right", va="bottom", fontsize=7.8, color=INK, linespacing=1.4)
row(1.45, 1.0, ORANGE, f"정지: C = λ ({lam:.0f} cm)", "두 로버가 같은 박자로 골에 내려가 함께 오르막을 만난다\n→ 무게중심이 바닥까지 떨어지고 지형 경사를 그대로 오른다 (문턱 초과)")
row(0.0, 1.25, BLUE, f"탈출: C = λ + λ/4 ({1.25*lam:.0f} cm)", "앞 로버가 골 바닥일 때 뒤 로버는 4분의 1박 뒤 비탈에서 몸통을 받친다\n→ 무게중심이 덜 떨어지고 오르막이 완만해진다")
ax2.set_xlim(-0.05, L + 0.05); ax2.set_ylim(-0.55, 2.35)
ax2.text(0.0, -0.5, "같은 자리에서 링크만 λ/4 늘린 것. 앞 로버 위치는 같다. 점선 화살표: 앞에 놓인 오르막.", ha="left", va="top", fontsize=7.8, color=MUTED)

fig.suptitle("왜 λ/4 인가: 정지선과 통과 대역, 그리고 박자", x=0.05, ha="left", fontsize=11.5, color=INK, fontweight="bold", y=0.975)
fig.savefig(f"{OUT}/fig_quarter_escape.png", facecolor="white")
print("saved", f"{OUT}/fig_quarter_escape.png")
