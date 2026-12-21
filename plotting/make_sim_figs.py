"""
시뮬레이션 그림 (그림 A: 환경과 지형, 그림 B: 정지와 탈출 연속 사진).  MUJOCO_GL=egl 필요(리눅스).
  먼저 궤적:  python sim_traces.py --seeds 3016 --T 60 ; python sim_traces.py --seeds 3000 --T 60 --kinds stall4,spec
  python make_sim_figs.py            → figures/paper/figA_setup.png, figB_escape.png
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import os
import sys
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")   # 윈도우·맥은 glfw
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
_names = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((n for n in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo"] if n in _names), "DejaVu Sans")
plt.rcParams.update({
    "font.family": KFONT, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False, "savefig.dpi": 300,
})
INK2, MUTED, GRID = "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, LBLUE = "#2a78d6", "#eb6834", "#1baf7a", "#86b6ef"
W = 16 / 2.54
OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)

import lunar_env as L, rover_model as R, terrain_random as TR
from stable_baselines3 import PPO
MODELS = {"stall4": "models/ppo_stall4_best.zip", "spec": "models/ppo_spec_best.zip"}


def frames_at(kind, seed, times, az=135, el=-28, dist=0.85, w=900, h=560):
    """정책을 seed 지형에서 돌리며 지정 시각마다 렌더. 반환 [(t, img, dist_cm, C_cm)]."""
    fl = L.flags_from_model(MODELS[kind]); model = PPO.load(MODELS[kind], device="cpu")
    env = L.LunarLinkEnv(terrain="fbm2d", seeds=[seed], rms_range=(22, 22), C0=0.32, T=max(times) + 0.1, **fl)
    obs, _ = env.reset(seed=seed)
    m, d, rig = env.m, env.d, env.rig
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    m.vis.map.znear = 0.01
    rend = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    out, todo, info = [], sorted(times), {"dist_cm": 0.0, "C_cm": 32.0}
    def snap(t):
        xc = 0.5 * (d.xpos[rig.bid_A] + d.xpos[rig.bid_B])
        cam.lookat[:] = [xc[0], xc[1], xc[2] - 0.02]
        rend.update_scene(d, camera=cam)
        out.append((t, rend.render().copy(), info["dist_cm"], info["C_cm"]))
    if todo and todo[0] <= 0:
        snap(0.0); todo.pop(0)
    done = False
    while todo and not done:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act); done = term or trunc
        t = d.time - env.t0
        if t >= todo[0] - 1e-6:
            snap(todo[0]); todo.pop(0)
    rend.close()
    return out


def load_trace(kind, seed):
    z = np.load(f"results/traces/{kind}_{seed}.npz", allow_pickle=True)
    r = z["rec"]; t = r[:, 0]
    if kind in MODELS:
        x, y = 0.5 * (r[:, 1] + r[:, 3]), 0.5 * (r[:, 2] + r[:, 4])
    else:
        x, y = r[:, 1], r[:, 2]
    return t, x, y, r[:, 5], r[:, 6], str(z["outcome"])


def figA(seed2d=3016, seed1d=7000, t_show=15.0):
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], width_ratios=[1.05, 1], hspace=0.3, wspace=0.12,
                          left=0.09, right=0.98, top=0.95, bottom=0.09)
    # (a) 렌더
    img = frames_at("stall4", seed2d, [3.0], az=145, el=-22, dist=0.7, w=1000, h=640)[0][1]
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img); ax.set_axis_off()
    ax.set_title("(a) MuJoCo 로버 쌍 (2D 지형 위, 링크 길이 C를 주행 중 조절)", loc="left", fontsize=8.2)
    # (b) 사인과 1D FBM 단면
    ax = fig.add_subplot(gs[0, 1])
    xs = np.linspace(0, 1.5, 1500)
    ax.plot(xs * 100, 2.5 * np.sin(2 * np.pi * xs / 0.20) + 10, color=INK2, lw=1.1)
    row, elev = TR.fbm_row(seed=seed1d, lam0=0.25, rms_deg=22.0)
    xr = np.linspace(-R.HF_LX, R.HF_LX, R.HF_NX); zr = row * elev
    sel = (xr <= 0.0) & (xr >= -1.5)
    ax.plot((-xr[sel]) * 100, (zr[sel] - zr[sel].mean()) * 100 - 9, color=INK2, lw=1.1)
    ax.text(0, 14.5, "사인 (λ 20 cm, 높이 5 cm)", ha="left", fontsize=7.4, color=INK2)
    ax.text(0, 0.0, r"1D FBM ($\lambda_0$ 25 cm, RMS 경사 22°)", ha="left", fontsize=7.4, color=INK2)
    ax.plot([5, 46], [-19.5, -19.5], color=BLUE, lw=2.2, solid_capstyle="round")
    ax.text(25.5, -18.6, "쌍 길이 (C + d = 41 cm)", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xlim(0, 150); ax.set_ylim(-21, 19); ax.set_aspect("equal")
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("주행 방향 거리 [cm]  (가로·세로 같은 축척)")
    ax.set_title("(b) 지형 단면", loc="left", fontsize=8.2)
    # (c) 2D FBM 위에서 본 높이 지도와 궤적
    ax = fig.add_subplot(gs[1, :])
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
        t, x, y, _, distc, outc = load_trace(kind, seed2d)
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
    ax.set_title(f"(c) 2D FBM 지형(seed {seed2d}) 위에서 본 높이 지도와 15 s 궤적 (점: 5 s 간격, X: 코스 이탈, 점선: |y| = 0.5 m)", loc="left", fontsize=8.2)
    ax.legend(loc="upper right", fontsize=7, frameon=True, framealpha=0.9, edgecolor="none", ncol=3, bbox_to_anchor=(1.0, 1.0))
    fig.savefig(f"{OUT}/figA_setup.png"); plt.close(fig)


def figB(seed=3000, times=(30.0, 60.0)):
    fr = {k: frames_at(k, seed, list(times), az=140, el=-24, dist=0.75, w=760, h=470) for k in ["spec", "stall4"]}
    fig = plt.figure(figsize=(W, 6.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.32, wspace=0.04, left=0.08, right=0.98, top=0.96, bottom=0.07)
    names = {"spec": "3차 정책", "stall4": "최종 정책"}
    for r, k in enumerate(["spec", "stall4"]):
        for c, (t, img, dc, Cc) in enumerate(fr[k]):
            ax = fig.add_subplot(gs[r, c]); ax.imshow(img); ax.set_axis_off()
            ax.text(0.015, 0.97, f"{names[k]}  t = {t:.0f} s   주행 {dc:.0f} cm   C = {Cc:.0f} cm", transform=ax.transAxes,
                    va="top", fontsize=7.3, color="white", bbox=dict(boxstyle="round,pad=0.25", fc="#0b0b0b", ec="none", alpha=0.6))
    sub = gs[2, :].subgridspec(1, 2, wspace=0.28)
    ax1 = fig.add_subplot(sub[0, 0]); ax2 = fig.add_subplot(sub[0, 1])
    for k, c in [("spec", ORANGE), ("stall4", BLUE)]:
        t, x, y, C, distc, _ = load_trace(k, seed)
        ax1.plot(t, distc, color=c, lw=1.8, label=names[k]); ax2.plot(t, C * 100, color=c, lw=1.3, label=names[k])
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0, 60); ax.set_xlabel("시간 [s]")
        for t in times: ax.axvline(t, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    ax1.set_ylabel("주행 거리 [cm]"); ax2.set_ylabel("링크 길이 C [cm]"); ax2.set_ylim(16, 46)
    ax2.axhspan(43.5, 46, color="#f9ece7", lw=0); ax2.text(1, 44.6, "상한 44 cm", fontsize=6.8, color=INK2, va="center")
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.savefig(f"{OUT}/figB_escape.png"); plt.close(fig)


if __name__ == "__main__":
    figA(); figB()
    print("saved figA_setup.png, figB_escape.png")
