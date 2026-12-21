"""
흐름용 그림 세 장 (MUJOCO_GL=egl 필요, 리눅스).
  figF_flow.png      연구 흐름도 (서론): 이론 → 사인 검증 → 스펙트럼으로 λ 읽기 → FBM → 정책은 λ를 읽는가 → 장벽 반응·탈출
  figT_terrains.png  세 지형 렌더 (사인 λ20 / 1D FBM / 2D FBM), 같은 카메라
  figS_sine.png      사인 λ = 20 cm에서 고정 C = 26 cm(통과) 대 30 cm(정지, 점질량 모형은 통과로 예측)
    python make_flow_figs.py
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
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
_names = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((n for n in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo"] if n in _names), "DejaVu Sans")
plt.rcParams.update({"font.family": [KFONT, "DejaVu Sans"], "font.size": 8.5, "axes.unicode_minus": False, "savefig.dpi": 300})
INK, INK2, MUTED = "#1f1e1c", "#52514e", "#898781"
BLUE, ORANGE, GREEN, GRAYF = "#2a78d6", "#eb6834", "#1baf7a", "#f4f3ef"
W = 16 / 2.54
OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- 흐름도
def fig_flow():
    fig, ax = plt.subplots(figsize=(W, 3.55))
    ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")

    def box(x, y, w, h, title, body, verdict=None, vcol=BLUE, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec="#c3c2b7", lw=0.8))
        ax.text(x + 1.2, y + h - 1.6, title, ha="left", va="top", fontsize=8.3, weight="bold", color=INK)
        ax.text(x + 1.2, y + h - 6.0, body, ha="left", va="top", fontsize=7.0, color=INK2, linespacing=1.35)
        if verdict:
            ax.text(x + 1.2, y + 1.4, verdict, ha="left", va="bottom", fontsize=7.4, weight="bold", color=vcol)

    def arrow(x0, y0, x1, y1, txt=None, dy=1.4):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, shrinkA=0, shrinkB=0))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, ha="center", va="bottom", fontsize=6.6, color=MUTED)

    # 윗줄: 가설이 성립하는 영역
    bw, bh, y1 = 30.5, 24, 32
    box(0.5, y1, bw, bh, "① 이론 (2절)", "점질량: 통과 C/λ = 1/2 + n\n강체 받침: 정지 C/λ = n/2\n→ 통과는 C/λ 하나로 정해진다",
        "가설: λ를 알면 C를 고른다", INK2)
    box(34.75, y1, bw, bh, "② 사인 지형 검증 (4.1절)", "MuJoCo 고정 C 전수 탐색 462회\n세 중력 15/15 일치\n점질량 예측 C = 1.5λ는 정지",
        "강체 모형 성립 ✓", GREEN)
    box(69, y1, bw, bh, "③ λ를 몸으로 읽는다 (4.2절)", "IMU 피치 → 거리 축 푸리에 변환\n→ 추정 λ → 통과 C 표\n사인: 오차 0.5 cm, 최적의 72%",
        "협대역에서는 작동 ✓", GREEN)
    arrow(31.5, y1 + bh / 2, 34.2, y1 + bh / 2)
    arrow(65.8, y1 + bh / 2, 68.5, y1 + bh / 2)

    # 아랫줄: 실제 지형에서 무엇이 바뀌나
    y2, bh2 = 1.0, 25
    box(69, y2, bw, bh2, "④ 실제 지형은 중첩 (4.2절)", "1D·2D FBM (4옥타브)\n추정기 격차 회수 38%\n추정 λ 유효 26/50 지형",
        "읽을 λ가 하나가 아니다 ✗", ORANGE)
    box(34.75, y2, bw, bh2, "⑤ 정책은 λ를 읽는가 (4.4절)", "PPO, 관측 = 피치 이력 + 스펙트럼\n추정 λ를 직접 줘도 이득 없음(5차)\n발밑 오르막만 낮춘다(18° 대 25°)",
        "λ가 아니라 국소 장벽에 반응", BLUE)
    box(0.5, y2, bw, bh2, "⑥ 결과 (4.3·4.5·4.6절)", "고정 C보다 1D +54, 2D +59 cm\n정지의 96%를 스스로 탈출\n60 s에서 한 대보다 89 cm 이상",
        "적응 링크 = 장벽 반응 + 탈출", BLUE)
    arrow(84.25, y1 - 0.6, 84.25, y2 + bh2 + 0.6)
    arrow(68.5, y2 + bh2 / 2, 65.8, y2 + bh2 / 2)
    arrow(34.2, y2 + bh2 / 2, 31.5, y2 + bh2 / 2)
    fig.savefig(f"{OUT}/figF_flow.png", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 렌더
def render(terrain, seed, t_show, C_fixed=None, lam=0.20, az=125, el=-20, dist=0.8, w=900, h=560):
    """C_fixed 가 있으면 그 길이로 고정, 없으면 최종 정책. 반환 (img, dist_cm)."""
    import lunar_env as L
    from stable_baselines3 import PPO
    path = "models/ppo_stall4_best.zip"
    fl = L.flags_from_model(path)
    kw = dict(fixed_lam=lam, fixed_amp=0.05) if terrain == "sine" else dict(rms_range=(22, 22))
    env = L.LunarLinkEnv(terrain=terrain, seeds=[seed], C0=C_fixed if C_fixed else 0.32, T=t_show + 0.1, **kw, **fl)
    obs, _ = env.reset(seed=seed)
    model = None if C_fixed else PPO.load(path, device="cpu")
    m, d, rig = env.m, env.d, env.rig
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    m.vis.map.znear = 0.01
    a_fix = None
    if C_fixed:
        a_fix = np.array([2 * (C_fixed - env.cmin) / (env.cmax - env.cmin) - 1], np.float32)
    info, done = {"dist_cm": 0.0}, False
    while not done and d.time - env.t0 < t_show - 1e-6:
        act = a_fix if C_fixed else model.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(act); done = term or trunc
    rend = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    xc = 0.5 * (d.xpos[rig.bid_A] + d.xpos[rig.bid_B])
    cam.lookat[:] = [xc[0], xc[1], xc[2] - 0.02]
    rend.update_scene(d, camera=cam)
    img = rend.render().copy(); rend.close()
    return img, info["dist_cm"]


def label(ax, txt, sub=None):
    ax.text(0.015, 0.975, txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color="white",
            bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.55))
    if sub:
        ax.text(0.015, 0.03, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, color="white",
                bbox=dict(boxstyle="square,pad=0.25", fc="black", ec="none", alpha=0.55))


def fig_terrains():
    items = [("sine", 0, "(a) 사인 (λ = 20 cm, 높이 5 cm)"), ("fbm", 7000, "(b) 1D FBM (좌우 균일)"),
             ("fbm2d", 3016, "(c) 2D FBM (좌우로도 변함)")]
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.75))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.03)
    for ax, (ter, seed, ttl) in zip(axs, items):
        img, _ = render(ter, seed, 3.0, az=125, el=-20, dist=0.78, w=760, h=520)
        ax.imshow(img); ax.set_axis_off(); label(ax, ttl)
    fig.savefig(f"{OUT}/figT_terrains.png", facecolor="white"); plt.close(fig)


def fig_sine():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.35))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01, wspace=0.03)
    for ax, (C, ttl) in zip(axs, [(0.26, "C = 26 cm (C/λ = 1.3)  강체 모형: 통과"),
                                  (0.30, "C = 30 cm (C/λ = 1.5)  점질량 모형: 통과")]):
        img, dcm = render("sine", 0, 10.0, C_fixed=C, lam=0.20, az=95, el=-12, dist=0.75, w=900, h=520)
        ax.imshow(img); ax.set_axis_off()
        res = "통과" if dcm > 20 else "정지"
        label(ax, ttl, f"λ = 20 cm, 10 s 주행 {dcm:.0f} cm → 실제 {res}")
        print(f"C={C*100:.0f} cm: {dcm:.1f} cm")
    fig.savefig(f"{OUT}/figS_sine.png", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    fig_flow(); print("flow ok")
    fig_terrains(); print("terrains ok")
    fig_sine(); print("sine ok")
