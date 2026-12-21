"""
그림 A 를 둘로 나눈다 (MUJOCO_GL=egl).
  figA1_terrain.png  3.2절: 세 지형 렌더(사인 / 1D FBM / 2D FBM) + 단면(가로·세로 같은 축척)
  figA2_traj.png     4.6절: 2D FBM 위에서 본 15 s 궤적 (쌍, 한 대 조향 없음, 한 대 방향 유지)
    python make_split_figs.py
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import os
import sys
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")   # 윈도우·맥은 glfw
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import make_sim_figs as S          # 글꼴·색·load_trace
import make_flow_figs as F          # render, label
import rover_model as R, terrain_random as TR

plt.rcParams["font.family"] = [S.KFONT, "DejaVu Sans"]
W, INK2, MUTED, BLUE, ORANGE, AQUA = S.W, S.INK2, S.MUTED, S.BLUE, S.ORANGE, S.AQUA
OUT = S.OUT


def figA1(seed1d=7000, seed2d=3016):
    fig = plt.figure(figsize=(W, 3.25))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.06, wspace=0.03,
                          left=0.01, right=0.99, top=0.99, bottom=0.12)
    items = [("sine", 0, "(a) 사인 (λ 20 cm, 높이 5 cm)"), ("fbm", seed1d, "(b) 1D FBM (좌우 균일)"),
             ("fbm2d", seed2d, "(c) 2D FBM (좌우로도 변함)")]
    for j, (ter, seed, ttl) in enumerate(items):
        ax = fig.add_subplot(gs[0, j])
        img, _ = F.render(ter, seed, 3.0, az=125, el=-20, dist=0.78, w=760, h=520)
        ax.imshow(img); ax.set_axis_off(); F.label(ax, ttl)
    ax = fig.add_subplot(gs[1, :])
    xs = np.linspace(0, 1.5, 1500)
    ax.plot(xs * 100, 2.5 * np.sin(2 * np.pi * xs / 0.20) + 8, color=INK2, lw=1.1)
    row, elev = TR.fbm_row(seed=seed1d, lam0=0.25, rms_deg=22.0)
    xr = np.linspace(-R.HF_LX, R.HF_LX, R.HF_NX); zr = row * elev
    sel = (xr <= 0.0) & (xr >= -1.5)
    ax.plot((-xr[sel]) * 100, (zr[sel] - zr[sel].mean()) * 100 - 5, color=INK2, lw=1.1)
    ax.text(0, 11.6, "(d) 단면  사인 (λ 20 cm, 높이 5 cm)", ha="left", fontsize=7.6, color=INK2)
    ax.text(0, 2.2, r"1D FBM ($\lambda_0$ 25 cm, RMS 경사 22°)", ha="left", fontsize=7.6, color=INK2)
    ax.plot([5, 46], [-13.8, -13.8], color=BLUE, lw=2.2, solid_capstyle="round")
    ax.text(50, -13.8, "쌍 길이 (C + d = 41 cm, C = 32 cm)", ha="left", va="center", fontsize=7.2, color=INK2)
    ax.set_xlim(0, 150); ax.set_ylim(-15, 14); ax.set_aspect("equal")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("주행 방향 거리 [cm]  (가로·세로 같은 축척)")
    fig.savefig(f"{OUT}/figA1_terrain.png", facecolor="white"); plt.close(fig)


def figA2(seed2d=3016, t_show=15.0):
    fig, ax = plt.subplots(figsize=(W, 2.6))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.17)
    ny = 400
    Z, elev2 = TR.fbm2d_field(seed=seed2d, rms_deg=22.0, ny=ny, lam0=0.25)
    xx = np.linspace(-R.HF_LX, R.HF_LX, R.HF_NX); yy = np.linspace(-R.HF_LY, R.HF_LY, ny)
    cs = (xx <= 0.25) & (xx >= -3.4)
    cmap = LinearSegmentedColormap.from_list("g", ["#6f6e69", "#f4f3ef"])
    ax.imshow(Z[:, cs] * elev2 * 100, extent=[-xx[cs][0], -xx[cs][-1], yy[0], yy[-1]], origin="lower",
              cmap=cmap, aspect="equal", interpolation="bilinear")
    ax.axhspan(0.5, 0.6, color="white", alpha=0.55, lw=0); ax.axhspan(-0.6, -0.5, color="white", alpha=0.55, lw=0)
    ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2))); ax.axhline(-0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    lines = [("stall4", BLUE, "-", "적응 링크 쌍 (최종 정책)"), ("single", ORANGE, "-", "로버 한 대, 조향 없음"),
             ("single_steer", AQUA, (0, (4, 2)), "로버 한 대, 방향 유지")]
    for kind, c, ls, lab in lines:
        t, x, y, _, distc, outc = S.load_trace(kind, seed2d)
        k = t <= t_show + 1e-6
        ax.plot(-x[k], y[k], color="white", lw=3.6, solid_capstyle="round")
        ax.plot(-x[k], y[k], color=c, lw=1.9, ls=ls, solid_capstyle="round", label=lab)
        for ts in range(5, int(t_show) + 1, 5):
            i = np.searchsorted(t, ts)
            if i < len(t) and t[i] <= t_show + 1e-6:
                ax.plot(-x[i], y[i], "o", ms=3.2, color=c, mec="white", mew=0.6)
        e = np.where(k)[0][-1]
        end_mark = "X" if (kind == "single" and outc == "off_course" and t[e] < t_show) else "o"
        ax.plot(-x[e], y[e], marker=end_mark, ms=7, color=c, mec="white", mew=0.8)
        ax.text(-x[e] + 0.04, y[e] + (0.07 if kind != "single_steer" else -0.12), f"{distc[e]:.0f} cm", fontsize=7, color=INK2)
    ax.set_xlim(-0.25, 3.4); ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel("주행 방향 거리 [m]"); ax.set_ylabel("옆 위치 y [m]")
    ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=3, bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    fig.savefig(f"{OUT}/figA2_traj.png", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    figA1(); print("A1 ok")
    figA2(); print("A2 ok")
