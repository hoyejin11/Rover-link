"""
IMU 피치각으로 지형 스펙트럼을 추정할 수 있는가 — 측정 스크립트.

핵심 아이디어
  로버는 지형을 직접 보지 않는다. 대신 몸이 흔들린다. 그 흔들림(피치각)에 지형 정보가 담겨 있다면,
  고유수용감각만으로 지형의 파장 구성을 알아낼 수 있다.
  주의: 지형을 사인 합으로 만들면 "푸리에로 근사했다"가 순환논법이 되므로, 여기서는
  사인을 쓰지 않는 FBM(격자 난수 + smoothstep) 지형을 쓴다.

측정 원리
  1) 주행하며 피치각 P(t) 와 위치 x(t) 를 기록
  2) P 를 시간이 아니라 '주행 거리' 축으로 리샘플  -> 공간 신호 P(x)
     (속도가 변해도 공간 파장이 왜곡되지 않는다. 시간축 FFT 였다면 속도를 알아야 한다.)
  3) FFT -> 공간 스펙트럼. 실제 지형 스펙트럼과 비교

결과 해석
  (IMU 스펙트럼) ~ (지형 스펙트럼) x |H(λ)|²
  H 는 로버의 감지 전달함수. 바퀴 반경 r, 축간거리 d, 연결 길이 C 가 정하는 저역통과 필터.
  긴 파장은 잘 보이고, 짧은 파장(λ < 2r, λ ~ d)은 걸러져서 안 보인다.

사용법
    python imu_spectrum.py                      # seed 0,2,3,4,6 비교 그림
    python imu_spectrum.py --seeds 0 2          # 지정한 seed 만
    python imu_spectrum.py --C 0.34 --rms 20    # 연결 길이 / 난이도 바꾸기
    python imu_spectrum.py --tf                 # 전달함수 H(λ) 직접 측정 (단일 사인 지형)

주의: 지형은 x = ±4 m 범위만 있다. 로버가 -x 로 가므로 400 cm 넘게 주행하면
      지형 끝에서 떨어진다. 그래서 T_END 를 25초 이하로 둔다.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os
import numpy as np
import mujoco
import rover_model as R
import terrain_random as T

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[0, 2, 3, 4, 6])
p.add_argument("--C",     type=float, default=0.26, help="연결 길이 [m]")
p.add_argument("--rms",   type=float, default=16.0, help="지형 RMS 경사 [deg]. 낮을수록 쉬움")
p.add_argument("--T",     type=float, default=25.0, help="주행 시간 [s] (400cm 제한 때문에 25초 이하)")
p.add_argument("--lammin", type=float, default=6.0,  help="분석 최소 파장 [cm]")
p.add_argument("--lammax", type=float, default=70.0, help="분석 최대 파장 [cm]")
p.add_argument("--tf",    action="store_true", help="전달함수 H(λ) 측정 모드")
p.add_argument("--out",   type=str, default="figures")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

MAX_TRAVEL = 3.5          # [m] 지형 끝(4m)에 여유를 두고


# ------------------------------------------------------------------ 주행 + 기록
def drive_and_log(m, d, T_END, dt_log=0.005):
    """착지 후 전진하며 (x, pitch) 기록. 지형 끝에 닿기 전에 멈춘다."""
    while d.time < 1.0:                       # 착지 안정화
        mujoco.mj_step(m, d)
    x_start = R.com_x(d)
    X, P = [], []
    last = -9.0
    while d.time < T_END:
        d.ctrl[:] = R.DRIVE
        mujoco.mj_step(m, d)
        if abs(R.com_x(d) - x_start) > MAX_TRAVEL:
            break                             # 지형 밖으로 나가기 전에 중단
        if d.time - last > dt_log:
            last = d.time
            Rm = d.body("rover_A").xmat.reshape(3, 3)
            # 피치각: 몸통 x축이 수평면과 이루는 각 (IMU 가 직접 주는 값)
            P.append(np.degrees(np.arcsin(np.clip(-Rm[2, 0], -1, 1))))
            X.append(R.com_x(d))
    return np.array(X), np.array(P)


def spatial_spectrum(X, P, n=4096):
    """피치각을 '주행 거리' 축으로 리샘플한 뒤 FFT -> (파장[cm], 파워)"""
    o = np.argsort(X)
    Xs, Ps = X[o], P[o]
    xu = np.linspace(Xs[0], Xs[-1], n)
    Pi = np.interp(xu, Xs, Ps)
    Pi = Pi - Pi.mean()
    dx = xu[1] - xu[0]
    F = np.abs(np.fft.rfft(Pi * np.hanning(n))) ** 2
    k = 2 * np.pi * np.fft.rfftfreq(n, dx)
    lam = np.full_like(k, np.inf)
    lam[1:] = 2 * np.pi / k[1:]
    return lam * 100, F, xu


def terrain_spectrum(xu, seed, rms_deg):
    """같은 구간의 실제 지형 스펙트럼 (비교 기준)"""
    z = T.fbm_z(xu, seed=seed, rms_deg=rms_deg)
    z = z - z.mean()
    return np.abs(np.fft.rfft(z * np.hanning(len(xu)))) ** 2


def measure_one(seed):
    m, d = T.make_fbm(a.C, seed=seed, rms_deg=a.rms)
    X, P = drive_and_log(m, d, a.T)
    dist = abs(X[-1] - X[0]) * 100 if len(X) > 1 else 0.0
    if dist < 3 * a.lammin:
        return None, dist, 0.0
    # 분석 상한은 주행 거리의 1/3 로 제한한다.
    # 주행 거리보다 긴 파장은 한 주기도 안 겪었으므로 측정할 수 없다 (측정 불가 대역).
    lam_hi = min(a.lammax, dist / 3.0)
    lam, F, xu = spatial_spectrum(X, P)
    G = terrain_spectrum(xu, seed, a.rms)
    return (lam, F, G, dist, float(np.std(P))), dist, lam_hi


# ------------------------------------------------------------------ 전달함수 측정
def transfer_function():
    """단일 사인 지형에서 '지형 경사 RMS 대비 로버 피치 RMS' = H(λ) 를 잰다."""
    print(f"전달함수 H(λ) — C={a.C*100:.0f}cm, 축간거리 d={2*R.WX*100:.0f}cm, 바퀴지름 2r={2*R.WR*100:.0f}cm")
    print(f"{'λ[cm]':>7} {'지형경사RMS':>11} {'피치RMS':>9} {'H':>7} {'주행[cm]':>9}")
    rows = []
    for lam in (0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.26, 0.34, 0.44, 0.60):
        A = np.tan(np.radians(10)) * lam / (2 * np.pi)   # 지형 RMS 경사 10° 고정 (쉬운 지형)
        ts = np.degrees(np.arctan(A * 2 * np.pi / lam)) / np.sqrt(2)
        m, d = R.make(a.C, modes=[(lam, 2 * A, 0.0)])
        X, P = drive_and_log(m, d, 20.0, dt_log=0.01)
        dist = abs(X[-1] - X[0]) * 100 if len(X) > 1 else 0.0
        if dist < 3 * lam * 100:
            print(f"{lam*100:7.0f} {ts:11.1f} {'--':>9} {'--':>7} {dist:9.0f}  (주행 부족)")
            continue
        pr = float(np.std(P))
        print(f"{lam*100:7.0f} {ts:11.1f} {pr:9.2f} {pr/ts:7.2f} {dist:9.0f}", flush=True)
        rows.append((lam * 100, ts, pr, pr / ts))
    if not rows:
        return
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _font(plt)
    L = np.array([r[0] for r in rows]); H = np.array([r[3] for r in rows])
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.semilogx(L, H, "o-", color="#eb6834", lw=1.8, ms=7, mec="white", mew=0.8)
    ax.axvline(2 * R.WR * 100, color="#9a9892", lw=1, ls=":")
    ax.axvline(2 * R.WX * 100, color="#9a9892", lw=1, ls="--")
    ax.text(2*R.WR*100*1.04, H.max()*0.95, f"바퀴 지름 {2*R.WR*100:.0f}cm", fontsize=8, color="#52514e", rotation=90, va="top")
    ax.text(2*R.WX*100*1.04, H.max()*0.95, f"축간거리 {2*R.WX*100:.0f}cm",  fontsize=8, color="#52514e", rotation=90, va="top")
    ax.set_xlabel("지형 파장 λ [cm]"); ax.set_ylabel("H = 피치 RMS / 지형 경사 RMS")
    ax.set_title("로버의 감지 전달함수 — 짧은 파장은 안 보인다", loc="left")
    ax.grid(axis="y", lw=0.5)
    fig.savefig(f"{a.out}/imu_transfer_function.png", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nsaved {a.out}/imu_transfer_function.png")


# ------------------------------------------------------------------ 그림
def _font(plt):
    from matplotlib import font_manager as fm
    for c in ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR"]:
        if any(c in f.name for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = c; break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})


def main():
    from scipy.stats import spearmanr
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _font(plt)
    INK, ORANGE, MUTED = "#0b0b0b", "#eb6834", "#9a9892"

    results = []
    for s in a.seeds:
        r, dist, lam_hi = measure_one(s)
        if r is None:
            print(f"seed {s}: 주행 {dist:.0f}cm — 너무 짧아 제외"); continue
        lam, F, G, dist, prms = r
        sel = (lam > a.lammin) & (lam < lam_hi)
        rho = spearmanr(np.log(F[sel] + 1e-30), np.log(G[sel] + 1e-30)).statistic
        print(f"seed {s}: 주행 {dist:4.0f}cm  분석대역 {a.lammin:.0f}~{lam_hi:.0f}cm  "
              f"피치RMS {prms:4.1f}°  로그상관 ρ={rho:+.2f}", flush=True)
        results.append((s, lam, F, G, dist, rho, sel, lam_hi))
    if not results:
        print("유효한 결과 없음 — --rms 를 낮추거나 --T 를 늘려보세요"); return

    results.sort(key=lambda t: -t[5])
    use = results[:2]
    fig, axs = plt.subplots(1, len(use), figsize=(4.9 * len(use), 3.6), squeeze=False)
    for ax, (s, lam, F, G, dist, rho, sel, lam_hi) in zip(axs[0], use):
        L = lam[sel]
        ax.loglog(L, G[sel] / G[sel].max(), color=INK,    lw=1.8, label="실제 지형 스펙트럼")
        ax.loglog(L, F[sel] / F[sel].max(), color=ORANGE, lw=1.6, label="IMU 피치각에서 추정")
        ax.axvline(2 * R.WR * 100, color=MUTED, lw=1, ls=":")
        ax.axvline(2 * R.WX * 100, color=MUTED, lw=1, ls="--")
        ax.text(2*R.WR*100*1.04, 1.4, f"바퀴 지름 {2*R.WR*100:.0f}cm", fontsize=7.5, color=MUTED, rotation=90, va="top")
        ax.text(2*R.WX*100*1.04, 1.4, f"축간거리 {2*R.WX*100:.0f}cm",  fontsize=7.5, color=MUTED, rotation=90, va="top")
        ax.set_xlabel("파장 λ [cm]"); ax.set_ylim(1e-4, 3)
        ax.set_title(f"FBM seed {s} · 주행 {dist:.0f}cm · 대역 {a.lammin:.0f}~{lam_hi:.0f}cm · ρ={rho:+.2f}", loc="left", fontsize=9.5)
    axs[0][0].set_ylabel("정규화 파워")
    axs[0][0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("IMU 피치각만으로 지형 스펙트럼 추정 — 지형은 사인이 아닌 FBM 으로 생성",
                 x=0.01, ha="left", fontsize=10.5, y=1.03)
    fig.savefig(f"{a.out}/imu_spectrum.png", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nsaved {a.out}/imu_spectrum.png")


if __name__ == "__main__":
    transfer_function() if a.tf else main()
