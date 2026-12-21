"""
랜덤 지형 생성기 — 멱법칙(1/k^beta) 스펙트럼의 다중 사인파 중첩.

평가용 지형. 학습은 구간별 단일 사인파로 하고, 이 지형은 "학습 때 본 적 없는" 일반 지형으로 쓴다.

    python terrain_random.py                       # 지형 5개 미리보기 -> figures/random_terrain.png
    python terrain_random.py --seed 3 --view       # seed 3 지형을 MuJoCo 뷰어로 (C=26cm)
    python terrain_random.py --seed 3 --view --C 0.30
    python terrain_random.py --screens             # 지형 4개 렌더 이미지 -> figures/random_terrain_3d.png

설계
  - 모드 n개의 파장을 lam_min~lam_max 에서 로그 균등 추출, 위상은 균등 추출.
  - 진폭 a_n ∝ lam_n^(beta/2)  (파워 스펙트럼 S(k) ∝ k^-beta, beta=2 가 거친 자연 지형의 흔한 값)
    → 긴 파장일수록 큰 요철. beta=2 면 a_n ∝ lam_n.
  - 전체를 목표 거칠기로 정규화: RMS 경사가 target_rms_slope [deg] 가 되도록 스케일.
    (이게 난이도 손잡이. 단일 모드 기준 지형의 RMS 경사는 약 27도)
"""
import argparse
import numpy as np
import rover_model as R

p = argparse.ArgumentParser()
p.add_argument("--seed",   type=int,   default=0)
p.add_argument("--n",      type=int,   default=10,  help="모드 수")
p.add_argument("--lmin",   type=float, default=0.12, help="최단 파장 [m]")
p.add_argument("--lmax",   type=float, default=0.40, help="최장 파장 [m]")
p.add_argument("--beta",   type=float, default=2.0,  help="스펙트럼 지수 S(k) ~ k^-beta")
p.add_argument("--rms",    type=float, default=20.0, help="목표 RMS 경사 [deg]")
p.add_argument("--C",      type=float, default=0.26, help="뷰어/렌더용 연결 길이 [m]")
p.add_argument("--view",   action="store_true", help="MuJoCo 뷰어 실행")
p.add_argument("--screens", action="store_true", help="렌더 이미지 저장")
a, _ = p.parse_known_args()   # import 시 다른 스크립트의 인자를 무시


def random_modes(seed, n=None, lmin=None, lmax=None, beta=None, rms_deg=None):
    """멱법칙 스펙트럼 랜덤 지형의 modes 리스트 [(lam, amp_pp, phase), ...]"""
    n       = n       if n       is not None else a.n
    lmin    = lmin    if lmin    is not None else a.lmin
    lmax    = lmax    if lmax    is not None else a.lmax
    beta    = beta    if beta    is not None else a.beta
    rms_deg = rms_deg if rms_deg is not None else a.rms

    rng  = np.random.default_rng(seed)
    lams = np.exp(rng.uniform(np.log(lmin), np.log(lmax), n))   # 로그 균등
    phis = rng.uniform(0, 2 * np.pi, n)
    amps = lams ** (beta / 2)                                    # a_n ∝ lam^(beta/2)
    amps = amps * rng.uniform(0.7, 1.3, n)                       # 모드별 요동

    # RMS 경사로 정규화: 사인 진폭 A_n = amp_n/2, 경사 기여 RMS = sqrt(sum (A_n k_n)^2 / 2)
    A  = amps / 2
    k  = 2 * np.pi / lams
    rms_now = np.sqrt(np.sum((A * k) ** 2) / 2)
    scale   = np.tan(np.radians(rms_deg)) / rms_now
    amps    = amps * scale
    return [(float(l), float(am), float(ph)) for l, am, ph in zip(lams, amps, phis)]


# ---- 강체 모델 (통과 가능성 판정용) ----
D_WB, R_W = 2 * R.WX, R.WR
_xx = np.linspace(-R_W, R_W, 121)
_yy = np.sqrt(R_W ** 2 - _xx ** 2)

def _wheel_h(xc, modes):
    return np.max(R.terrain_z(xc + _xx, modes) + _yy)

def _body_h(x0, C, modes):
    ax = np.array([x0 - D_WB/2, x0 + D_WB/2, x0 + C - D_WB/2, x0 + C + D_WB/2])
    h  = np.array([_wheel_h(x, modes) for x in ax])
    xc = x0 + C/2; best = -np.inf
    for i in range(4):
        for j in range(i + 1, 4):
            if not (ax[i] <= xc <= ax[j]): continue
            line = h[i] + (ax - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i])
            if np.all(h <= line + 1e-9):
                best = max(best, h[i] + (xc - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i]))
    return best

def rigid_climb(C, modes, span=1.2, n=240):
    """진행 방향 -x 기준 COM 궤적의 최대 오르막 [deg]. 비주기 지형이라 구간 평균용으로 span 사용."""
    xs = np.linspace(0, span, n + 1)
    hs = np.array([_body_h(x, C, modes) for x in xs])
    g  = np.gradient(hs, xs)
    return np.degrees(np.arctan(max(np.max(-g), 0.0)))

def best_C(modes, Cs=np.arange(0.16, 0.441, 0.01)):
    """강체 모델이 예측하는 최적 C 와 그때의 오르막 (oracle)"""
    cl = np.array([rigid_climb(C, modes) for C in Cs])
    i  = int(np.argmin(cl))
    return float(Cs[i]), float(cl[i]), Cs, cl


def terrain_stats(modes):
    xs = np.linspace(0, 2.0, 8000)
    z  = R.terrain_z(xs, modes)
    s  = np.degrees(np.arctan(np.gradient(z, xs)))
    return dict(pp=(z.max() - z.min()) * 100, rms_slope=float(np.sqrt(np.mean(s ** 2))),
                max_slope=float(np.max(np.abs(s))))


if __name__ == "__main__":
    if a.view:
        import time, mujoco, mujoco.viewer
        modes = random_modes(a.seed)
        st = terrain_stats(modes); Cb, clb, _, _ = best_C(modes)
        print(f"seed={a.seed}  모드 {len(modes)}개  높이차 {st['pp']:.1f}cm  "
              f"RMS경사 {st['rms_slope']:.1f}°  최대경사 {st['max_slope']:.1f}°")
        print(f"강체 모델 예측: 최적 C = {Cb*100:.0f} cm (오르막 {clb:.1f}°),  "
              f"현재 C = {a.C*100:.0f} cm (오르막 {rigid_climb(a.C, modes):.1f}°)  "
              f"→ {'통과 예상' if rigid_climb(a.C, modes) < 30 else '정지 예상'}")
        m, d = R.make(a.C, modes=modes)
        with mujoco.viewer.launch_passive(m, d) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.75, 90, -18
            x0, t0, trep = None, None, 0.0
            while viewer.is_running():
                for _ in range(3):
                    if d.time < 1.0: d.ctrl[:] = 0
                    else:
                        if x0 is None: x0, t0 = R.com_x(d), d.time
                        d.ctrl[:] = R.DRIVE
                    mujoco.mj_step(m, d)
                viewer.cam.lookat[:] = [R.com_x(d), 0.0, 0.04]
                viewer.sync()
                if x0 is not None and d.time - trep > 2.0:
                    trep = d.time; dx = R.com_x(d) - x0
                    print(f"t={d.time:5.1f}s  dx={dx*100:+7.2f}cm  v={dx/(d.time-t0)*100:+6.2f}cm/s")
                time.sleep(m.opt.timestep)
        raise SystemExit

    # ---- 미리보기 그림 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for cand in ["NanumGothic", "Malgun Gothic", "Noto Sans CJK KR"]:
        if any(cand in f.name for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = cand; break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    INK, INK2, TER = "#0b0b0b", "#52514e", "#b9b0a3"
    BLUE, RED = "#2a78d6", "#e34948"
    import os
    os.makedirs("figures", exist_ok=True)

    NS = 5
    fig, axs = plt.subplots(NS, 2, figsize=(10, 2.0 * NS),
                            gridspec_kw={"width_ratios": [2.3, 1], "hspace": 0.55, "wspace": 0.18})
    xs = np.linspace(0, 1.6, 3000)
    for s in range(NS):
        modes = random_modes(s)
        st = terrain_stats(modes)
        Cb, clb, Cs, cl = best_C(modes)
        z = R.terrain_z(xs, modes) * 100
        z = z - z.mean()
        ax = axs[s, 0]
        ax.fill_between(xs * 100, z.min() - 2, z, color=TER, lw=0)
        ax.plot(xs * 100, z, color=INK, lw=1)
        ax.set_ylim(z.min() - 2, z.max() + 2); ax.set_aspect("equal")
        ax.set_ylabel(f"seed {s}\nz [cm]", fontsize=9)
        ax.set_title(f"높이차 {st['pp']:.1f} cm · RMS 경사 {st['rms_slope']:.0f}° · 최대 경사 {st['max_slope']:.0f}°",
                     loc="left", fontsize=9)
        if s == NS - 1: ax.set_xlabel("x [cm]")
        ax2 = axs[s, 1]
        ax2.plot(Cs * 100, cl, color=INK, lw=1.6)
        ax2.axhline(30, color=INK2, lw=1, ls="--")
        ok = clb < 30
        ax2.plot(Cb * 100, clb, "o", color=BLUE if ok else RED, ms=7, mec="white", mew=0.8, zorder=3)
        ax2.text(0.02, 0.88, f"최적 C = {Cb*100:.0f} cm → {clb:.0f}°  " + ("통과 가능" if ok else "통과 불가"),
                 transform=ax2.transAxes, fontsize=8.5, color=BLUE if ok else RED)
        ax2.set_ylim(min(15, clb - 4), max(45, cl.max() + 3)); ax2.grid(axis="y", lw=0.5)
        ax2.set_ylabel("오르막 [°]", fontsize=9)
        if s == NS - 1: ax2.set_xlabel("연결 길이 C [cm]")
    fig.suptitle("멱법칙 스펙트럼 랜덤 지형 (모드 10개, λ 12~40 cm, β=2) — 왼쪽: 지형 단면, 오른쪽: 강체 모델이 본 C 의존성",
                 x=0.01, ha="left", fontsize=10.5, y=0.995)
    fig.savefig("figures/random_terrain.png", dpi=200, bbox_inches="tight", facecolor="white")
    print("saved figures/random_terrain.png")

    print(f"\n{'seed':>4} {'높이차[cm]':>9} {'RMS경사':>7} {'최대경사':>8} {'최적C[cm]':>9} {'그때오르막':>9}  판정")
    for s in range(12):
        modes = random_modes(s); st = terrain_stats(modes); Cb, clb, _, _ = best_C(modes)
        print(f"{s:4d} {st['pp']:9.1f} {st['rms_slope']:7.1f} {st['max_slope']:8.1f} "
              f"{Cb*100:9.0f} {clb:9.1f}  {'통과 가능' if clb < 30 else '통과 불가'}")
