"""
제출본 그림 4개 (PNG 300 dpi, 폭 16 cm).
  fig1_geometry.png  강체 받침 기하와 무게중심 경로 (λ = 25 cm, 높이 5 cm 사인)
  fig2_comb.png      462회 전수 탐색 통과 지도 (results/cstar_amp5_T15.csv)
  fig3_main.png      1D·2D 시험 지형 평균 주행 거리
  fig4_friction.png  마찰에 따른 주행 거리
    python make_paper_figs.py   → figures/paper/
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
# 한글 글꼴: 리눅스 Noto, 윈도우 맑은 고딕, 맥 Apple SD Gothic 중 있는 것
_names = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((n for n in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "AppleGothic"] if n in _names), "DejaVu Sans")
print("font:", KFONT)
plt.rcParams.update({
    "font.family": KFONT, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b", "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False, "savefig.dpi": 300, "figure.facecolor": "white",
})
INK2, MUTED, GRID = "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, LBLUE = "#2a78d6", "#eb6834", "#86b6ef"
W = 16 / 2.54
OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)

# ---------------- 강체 받침 모형 (barrier.py 와 같은 식) ----------------
R_W, D = 0.035, 0.09
LAM, A = 0.25, 0.025
k = 2 * np.pi / LAM
z = lambda x: A * np.sin(k * x)
_u = np.linspace(-R_W, R_W, 121); _v = np.sqrt(R_W**2 - _u**2)
def h(x):  # 바퀴 중심 높이 (반경 r 오프셋 곡선)
    return np.max(z(x + _u) + _v)
def support(x0, C):
    ax = np.array([x0 - D/2, x0 + D/2, x0 + C - D/2, x0 + C + D/2]); hh = np.array([h(x) for x in ax])
    xc = x0 + C/2; best = (-np.inf, None)
    for i in range(4):
        for j in range(i+1, 4):
            if not (ax[i] <= xc <= ax[j]): continue
            line = hh[i] + (ax - ax[i]) / (ax[j] - ax[i]) * (hh[j] - hh[i])
            if np.all(hh <= line + 1e-9):
                hc = hh[i] + (xc - ax[i]) / (ax[j] - ax[i]) * (hh[j] - hh[i])
                if hc > best[0]: best = (hc, (i, j))
    return ax, hh, best[0], best[1]
def com_path(C, xs):
    return np.array([support(x, C)[2] for x in xs])
def single_path(xs):
    return np.array([(h(x - D/2) + h(x + D/2)) / 2 for x in xs])
def max_climb(xs, hc):  # 진행 방향 -x: 오르막 = -dh/dx
    g = np.gradient(hc, xs); return np.degrees(np.arctan(max(np.max(-g), 0)))

def fig1():
    fig = plt.figure(figsize=(W, 4.3))
    gtop = fig.add_gridspec(1, 2, left=0.03, right=0.98, top=0.93, bottom=0.62, wspace=0.08)
    gbot = fig.add_gridspec(1, 1, left=0.08, right=0.70, top=0.47, bottom=0.11)
    xs = np.linspace(0, 2 * LAM, 401)
    paths = {25: com_path(0.25, xs), 18: com_path(0.18, xs)}
    single = single_path(xs)
    for col, (C, color, tag) in enumerate([(25, ORANGE, "(a) C = 25 cm = λ : 네 바퀴축이 같은 위상"), (18, BLUE, r"(b) C = 18 cm $\approx$ 0.72λ : 위상이 흩어짐")]):
        ax = fig.add_subplot(gtop[0, col])
        hc = paths[C]; g = -np.gradient(hc, xs); x0 = xs[np.argmax(g)]
        axes_x, hh, hcom, (i, j) = support(x0, C / 100)
        xt = np.linspace(x0 - 0.08, x0 + C/100 + 0.08, 400)
        ax.fill_between(xt * 100, z(xt) * 100, -4, color="#e9e8e3", lw=0)
        ax.plot(xt * 100, z(xt) * 100, color=MUTED, lw=1)
        bx = np.array([axes_x[0] - 0.02, axes_x[3] + 0.02])
        by = hh[i] + (bx - axes_x[i]) / (axes_x[j] - axes_x[i]) * (hh[j] - hh[i])
        ax.plot(bx * 100, by * 100, color=color, lw=2.2, solid_capstyle="round")
        for m in range(4):
            on = abs(hh[m] - (hh[i] + (axes_x[m] - axes_x[i]) / (axes_x[j] - axes_x[i]) * (hh[j] - hh[i]))) < 1e-6
            ax.add_patch(Circle((axes_x[m] * 100, hh[m] * 100), R_W * 100, fill=on, fc=color if on else "none",
                                ec=color, lw=1.2, ls="-" if on else (0, (2, 1.5)), alpha=0.9 if on else 1))
        xc = x0 + C / 200
        ax.plot(xc * 100, hcom * 100, marker="o", ms=5, mfc="white", mec="#0b0b0b", mew=1.2, zorder=5)
        ax.set_aspect("equal"); ax.set_ylim(-4, 9.5); ax.set_xlim(xt[0] * 100, xt[-1] * 100)
        ax.set_xticks([]); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
        ax.set_title(tag, loc="left", fontsize=8.5, color="#0b0b0b")
    fig.text(0.5, 0.555, "채운 원: 몸통을 받치는 바퀴 중심   점선 원: 뜬 바퀴   흰 점: 무게중심   직선: 몸통", ha="center", fontsize=7, color=INK2)
    ax = fig.add_subplot(gbot[0, 0])
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.plot(xs * 100, single * 100 - single.mean() * 100, color=MUTED, lw=1.4, ls=(0, (4, 2)))
    for C, color in [(25, ORANGE), (18, BLUE)]:
        hc = paths[C]; ax.plot(xs * 100, (hc - hc.mean()) * 100, color=color, lw=2)
    lab = [(paths[25], ORANGE, f"쌍 C = 25 cm: 최대 오르막 {max_climb(xs, paths[25]):.0f}° (정지)"),
           (paths[18], BLUE, f"쌍 C = 18 cm: {max_climb(xs, paths[18]):.0f}° (통과)"),
           (single, MUTED, f"로버 한 대: {max_climb(xs, single):.0f}°")]
    for n, (p, c, t) in enumerate(lab):
        ax.text(1.01, 0.88 - n * 0.3, t, transform=ax.transAxes, color=INK2, fontsize=7.5, va="center")
        ax.plot([0.985, 1.005], [0.88 - n * 0.3] * 2, transform=ax.transAxes, color=c, lw=2 if c != MUTED else 1.4,
                ls="-" if c != MUTED else (0, (4, 2)), clip_on=False)
    ax.set_xlabel(r"앞 로버 위치 $x_0$ [cm]   (지형 λ = 25 cm, 높이 5 cm, 문턱 30°)")
    ax.set_ylabel("무게중심 높이 [cm]")
    ax.set_title(r"(c) 무게중심 경로 $h_{\mathrm{COM}}(x_0)$", loc="left", fontsize=8.5)
    ax.set_xlim(0, 50)
    fig.savefig(f"{OUT}/fig1_geometry.png"); plt.close(fig)

def fig2():
    rows = list(csv.DictReader(open("results/cstar_amp5_T15.csv")))
    lams = sorted({round(float(r["lam"]) * 100) for r in rows}); Cs = sorted({round(float(r["C"]) * 100) for r in rows})
    M = np.full((len(Cs), len(lams)), np.nan)
    for r in rows:
        M[Cs.index(round(float(r["C"]) * 100)), lams.index(round(float(r["lam"]) * 100))] = float(r["dist"])
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f3ef", "#cde2fb", "#6da7ec", "#1c5cab"])
    fig, ax = plt.subplots(figsize=(W, 3.0))
    le = np.array(lams + [lams[-1] + 1]) - 0.5; ce = np.array(Cs + [Cs[-1] + 2]) - 1
    pm = ax.pcolormesh(le, ce, M, cmap=cmap, vmin=0, vmax=200, shading="flat", edgecolors="white", linewidth=0.3)
    L = np.linspace(8, 40, 200)
    for ratio, ls, lw in [(1.0, "-", 1.5), (2.0, "-", 1.5), (1.5, (0, (3, 2)), 1.2), (2.5, (0, (3, 2)), 1.2)]:
        ax.plot(L, ratio * L, color=ORANGE if ratio in (1.0, 2.0) else "#0b0b0b", ls=ls, lw=lw)
    bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    for ratio, lam_at, txt in [(2.5, 17.2, "C = 2.5λ"), (2.0, 21.4, "C = 2λ"), (1.5, 28.6, "C = 1.5λ"), (1.0, 39.0, "C = λ")]:
        ax.text(lam_at, ratio * lam_at, txt, fontsize=7, color=ORANGE if ratio in (1.0, 2.0) else "#0b0b0b",
                ha="right", va="bottom", bbox=bb)
    ax.text(0.0, 1.03, "실선(주황): 정수배, 강체 모형의 정지 길이   점선(검정): 반정수배, 점질량 모형이 통과로 예측하는 길이",
            transform=ax.transAxes, fontsize=7, color=INK2)
    ax.set_xlim(7.5, 40.5); ax.set_ylim(17, 45)
    ax.set_xlabel("지형 파장 λ [cm]"); ax.set_ylabel("링크 길이 C [cm]")
    cb = fig.colorbar(pm, ax=ax, pad=0.12, fraction=0.035); cb.set_label("15 s 주행 거리 [cm]", fontsize=7.5)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.subplots_adjust(left=0.08, right=0.92, top=0.9, bottom=0.16)
    fig.savefig(f"{OUT}/fig2_comb.png"); plt.close(fig)

def fig3():
    groups = ["1D 시험 지형 50개\n(seed 7000~7049)", "2D 시험 지형 50개\n(seed 3000~3049, 학습에 없음)"]
    names = ["무작위 고정 C", "최선 고정 C", "3차 정책", "최종 정책", "오라클 고정 C"]
    vals = [[61.7, 75.0, 122.0, 128.8, 137.4], [26.4, 28.2, 71.9, 87.4, 54.4]]
    colors = ["#e1e0d9", "#c3c2b7", LBLUE, BLUE, "white"]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    bw = 0.15
    for g, vs in enumerate(vals):
        for n, v in enumerate(vs):
            x = g + (n - 2) * (bw + 0.02)
            ax.bar(x, v, bw, color=colors[n], edgecolor=MUTED if n == 4 else "none", lw=1.0,
                   hatch="////" if n == 4 else None)
            ax.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
    for n, nm in enumerate(names):
        ax.bar(0, 0, color=colors[n], edgecolor=MUTED if n == 4 else "none", hatch="////" if n == 4 else None, label=nm)
    ax.legend(ncol=5, frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1.2, columnspacing=1.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(groups); ax.tick_params(axis="x", length=0)
    ax.set_ylabel("평균 주행 거리 [cm], 15 s"); ax.set_ylim(0, 155)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.2)
    fig.savefig(f"{OUT}/fig3_main.png"); plt.close(fig)

def fig4():
    mu = [0.5, 0.7, 1.2]; x = [0, 1, 2]
    series = [("적응 링크 쌍 (최종 정책)", [103.1, 107.9, 126.6], BLUE, "-", "o"),
              ("로버 한 대", [45.0, 101.3, 157.9], ORANGE, "-", "s"),
              ("오라클 고정 C", [96.1, 123.8, 137.4], MUTED, (0, (4, 2)), "^"),
              ("최선 고정 C", [40.7, 59.2, 75.0], MUTED, "-", "D")]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    for nm, vs, c, ls, mk in series:
        ax.plot(x, vs, color=c, ls=ls, lw=2 if c != MUTED else 1.4, marker=mk, ms=6, mfc=c if c != MUTED else "white", mec=c, mew=1.4)
        ax.text(2.08, vs[-1], nm, color=INK2, fontsize=7.5, va="center")
    for xi, v in zip(x, [100, 76, 30]):
        ax.text(xi, 6, f"한 대 영구 정지 {v}%", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(["μ = 0.5", "μ = 0.7\n(레골리스 수준)", "μ = 1.2\n(학습 값)"])
    ax.set_xlim(-0.25, 2.9); ax.set_ylim(0, 170)
    ax.set_ylabel("평균 주행 거리 [cm], 1D, 15 s"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.2)
    fig.savefig(f"{OUT}/fig4_friction.png"); plt.close(fig)

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("saved:", sorted(os.listdir(OUT)))