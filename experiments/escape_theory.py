r"""정지 사건마다 "이론이 말하는 최소 이동"과 "그 자리의 파장 λ_local"을 재서 실측 |ΔC| 와 비교한다.

    python escape_theory.py --events figures\poster\escape_events.csv --rollout results\rollout_1d_T60.csv --out figures\poster
    (저장소 루트에서. rover_model.py, terrain_random.py 를 import 하므로 fbm_potential.py 와 같은 자리)

방법 (fbm_potential.py 의 강체 장벽 모델 그대로)
  1. 정지 사건의 시작 시각 t_on 에서 앞 로버 위치 x0 와 링크 길이 C_onset 을 롤아웃 CSV 에서 읽는다.
     world x0 = −C0/2 − xA/100  (앞 로버 A 는 −C0/2 에서 출발해 −x 로 전진)
  2. 그 자리 x0 에서 C 를 18~44 cm 로 훑으며 강체 COM 높이의 오르막 B(x0, C) [deg] 를 계산한다
     (앞쪽 w cm 창의 최대 오르막). B > thresh 면 정지 대역, 아니면 통과 대역.
  3. 사건마다 세 값을 만든다.
       pred_shift  : C_onset 에서 가장 가까운 통과 C 까지의 거리 (이론의 최소 이동)
       lam_local   : C 축 위 정지 대역 중심 간격 × 2 (사인 지형이면 정확히 λ). 대역이 하나뿐이면 NaN
       absdC       : 실측 |C_escape − C_onset| (escape_events.csv)
  4. 산점도 (a) absdC vs pred_shift  (b) absdC vs lam_local/4  (c) lam_local 분포, 그리고 요약 출력.

주의: 1D 지형만 다룬다 (2D 는 두 로버의 y 가 달라 단면이 두 개 필요). --mode 2d 는 거부한다.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os
import numpy as np, pandas as pd
import matplotlib
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "malgun" in f.lower():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "savefig.dpi": 200})
ORANGE, BLUE, GREY, INK = "#8E44AD", "#2F6FB3", "#8A8F99", "#1A1F2B"

ap = argparse.ArgumentParser()
ap.add_argument("--events", required=True, help="analyze_escapes.py 의 escape_events.csv")
ap.add_argument("--rollout", required=True, help="log_rollouts.py 의 정책 롤아웃 CSV (1D)")
ap.add_argument("--mode", default="1d")
ap.add_argument("--C0", type=float, default=32.0, help="롤아웃 출발 링크 길이 [cm]")
ap.add_argument("--rms", type=float, default=22.0)
ap.add_argument("--lam0", type=float, default=0.25)
ap.add_argument("--thresh", type=float, default=30.0, help="강체 모델 정지 문턱 [deg]")
ap.add_argument("--window", type=float, default=0.03, help="오르막을 보는 전방 창 [m] (정지 판정은 발밑이므로 작게)")
ap.add_argument("--cstep", type=float, default=0.005, help="C 격자 [m]")
ap.add_argument("--xshift", type=float, default=0.0, help="앞 로버 world x 보정 [cm] (좌표 규약 확인용)")
ap.add_argument("--scan", action="store_true", help="xshift 를 -10~10 cm 로 훑어 모델 정지 일치율이 가장 높은 값을 고른다")
ap.add_argument("--out", default="figures/poster")
a = ap.parse_args()
if a.mode.lower() != "1d":
    raise SystemExit("1D 지형만 지원합니다 (--mode 1d)")
os.makedirs(a.out, exist_ok=True)

import rover_model as R
import terrain_random as TR

D_WB, R_W = 2 * R.WX, R.WR
XS = np.linspace(-R.HF_LX, R.HF_LX, R.HF_NX)
DX = XS[1] - XS[0]
CS = np.arange(0.18, 0.44 + 1e-9, a.cstep)


def wheel_center_curve(z):
    ss = np.arange(-R_W, R_W + 1e-9, DX)
    yy = np.sqrt(np.maximum(R_W ** 2 - ss ** 2, 0.0))
    out = np.full_like(z, -np.inf)
    for s, y in zip(ss, yy):
        out = np.maximum(out, np.interp(XS + s, XS, z) + y)
    return out


def body_height(hw, C):
    x0 = XS
    ax = [x0 - D_WB / 2, x0 + D_WB / 2, x0 + C - D_WB / 2, x0 + C + D_WB / 2]
    h = [np.interp(xa, XS, hw) for xa in ax]
    xc = x0 + C / 2
    best = np.full_like(x0, -np.inf)
    for i, j in [(0, 2), (0, 3), (1, 2), (1, 3)]:
        best = np.maximum(best, h[i] + (xc - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i]))
    return best


def climb_deg(hb):
    g = np.gradient(hb, XS)
    return np.degrees(np.arctan(np.maximum(-g, 0.0)))


def ahead_max(c, w):
    n = int(round(w / DX))
    pad = np.concatenate([np.full(n, c[0]), c])
    return np.lib.stride_tricks.sliding_window_view(pad, n + 1).max(axis=1)


def barrier_map(z, window):
    hw = wheel_center_curve(z)
    CL = np.array([climb_deg(body_height(hw, C)) for C in CS])            # [len(CS), len(XS)]
    return np.array([ahead_max(cl, window) for cl in CL])


def bands(stall_bool):
    """True 구간들의 (시작 idx, 끝 idx)"""
    out, i = [], 0
    while i < len(stall_bool):
        if stall_bool[i]:
            j = i
            while j + 1 < len(stall_bool) and stall_bool[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out


ev = pd.read_csv(a.events)
ev = ev[(ev.run == "적응 정책") & (ev["mode"].astype(str).str.lower() == "1d")].copy()
ro = pd.read_csv(a.rollout)
Z = {int(sd): TR.fbm_z(XS, seed=int(sd), lam0=a.lam0, rms_deg=a.rms) for sd in sorted(ev.seed.unique())}
# 사건별 (seed, 시작 x 인덱스 기준값, C 인덱스) 미리 계산
_on = []
for _, e in ev.iterrows():
    g = ro[ro.seed == e.seed]; r_on = g.iloc[(g.t - e.t_on).abs().argmin()]
    _on.append((int(e.seed), -a.C0 / 100 / 2 - r_on.xA / 100, int(np.argmin(np.abs(CS - e.C_onset / 100)))))


def build(window):
    return {sd: barrier_map(z, window) for sd, z in Z.items()}


def stall_agreement(Bc, shift_cm):
    """xshift 를 줬을 때 '시작 자리가 모델 정지'인 비율 (좌표 규약·창 폭 점검용)"""
    hit = []
    for sd, x0, ic in _on:
        ix = int(np.clip(np.searchsorted(XS, x0 + shift_cm / 100), 0, len(XS) - 1))
        hit.append(Bc[sd][ic, ix] > a.thresh)
    return float(np.mean(hit))


if a.scan:
    best = (None, None, -1.0)
    for w in (0.03, 0.06, 0.10, 0.15, 0.20):
        Bc = build(w)
        sc = {sh: stall_agreement(Bc, sh) for sh in range(-10, 11, 1)}
        sh = max(sc, key=sc.get)
        print(f"창 {w * 100:4.0f} cm: 최적 xshift {sh:+d} cm, 모델 정지 일치율 {100 * sc[sh]:.0f}%   "
              f"(xshift 0: {100 * sc[0]:.0f}%)")
        if sc[sh] > best[2]:
            best = (w, sh, sc[sh])
    a.window, a.xshift = best[0], float(best[1])
    print(f"→ 창 {a.window * 100:.0f} cm, xshift {a.xshift:+.0f} cm 사용")
Bcache = build(a.window)

rows = []
for k, e in ev.iterrows():
    seed = int(e.seed)
    B = Bcache[seed]
    g = ro[ro.seed == seed]
    r_on = g.iloc[(g.t - e.t_on).abs().argmin()]
    x0 = -a.C0 / 100 / 2 - r_on.xA / 100 + a.xshift / 100      # world x of front rover A
    ix = int(np.clip(np.searchsorted(XS, x0), 0, len(XS) - 1))
    prof = B[:, ix]                                            # B(x0, C) over C
    stall = prof > a.thresh
    ic = int(np.argmin(np.abs(CS - e.C_onset / 100)))
    model_stall_at_onset = bool(stall[ic])
    passing = np.nonzero(~stall)[0]
    if len(passing) == 0:
        pred_shift, pred_dir = np.nan, 0
    else:
        j = passing[np.argmin(np.abs(passing - ic))]
        pred_shift = abs(CS[j] - CS[ic]) * 100
        pred_dir = int(np.sign(CS[j] - CS[ic]))
    bd = bands(stall)
    centers = [CS[(i + j) // 2] for i, j in bd]
    lam_local = float(np.median(np.diff(centers)) * 2 * 100) if len(centers) >= 2 else np.nan
    # 탈출 시점 위치에서 C_escape 가 통과 대역인가
    r_off = g.iloc[(g.t - e.t_off).abs().argmin()]
    x1 = -a.C0 / 100 / 2 - r_off.xA / 100 + a.xshift / 100
    ix1 = int(np.clip(np.searchsorted(XS, x1), 0, len(XS) - 1))
    ie = int(np.argmin(np.abs(CS - e.C_escape / 100)))
    model_pass_at_escape = bool(B[ie, ix1] <= a.thresh)
    rows.append(dict(seed=seed, t_on=e.t_on, C_onset=e.C_onset, C_escape=e.C_escape, absdC=e.absdC, dC_net=e.dC_net,
                     escaped=bool(e.escaped), B_onset=float(prof[ic]), model_stall_at_onset=model_stall_at_onset,
                     pred_shift=pred_shift, pred_dir=pred_dir, meas_dir=int(np.sign(e.dC_net)) if abs(e.dC_net) > 0.5 else 0,
                     lam_local=lam_local, n_stall_bands=len(bd), model_pass_at_escape=model_pass_at_escape))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "escape_theory_1D.csv"), index=False)
ok = df[df.escaped]
print(f"정지 사건 {len(df)}건 (탈출 {len(ok)}건)")
print(f"시작 자리 B 중앙값 {df.B_onset.median():.1f}°  (문턱 {a.thresh:.0f}°)")
print(f"모델이 '정지'라고 보는 시작 자리 비율       : {100 * df.model_stall_at_onset.mean():.0f}%  ← 아래 통계는 이 사건들만")
base = np.mean([(Bcache[sd][:, int(np.clip(np.searchsorted(XS, x0 + a.xshift / 100), 0, len(XS) - 1))] <= a.thresh).mean() for sd, x0, _ in _on])
print(f"탈출 시점의 C_escape 가 모델 통과 대역인 비율 : {100 * ok.model_pass_at_escape.mean():.0f}%  (기준: 그 자리들에서 C 전체 중 통과 대역 비율 {100 * base:.0f}%)")
ok = ok[ok.model_stall_at_onset]
v = ok.dropna(subset=["pred_shift"])
print(f"예측 최소 이동 중앙값 {v.pred_shift.median():.1f} cm  vs  실측 |ΔC| 중앙값 {v.absdC.median():.1f} cm")
print(f"실측이 예측의 ±2 cm 안: {100 * ((v.absdC - v.pred_shift).abs() <= 2).mean():.0f}%,  실측 ≥ 예측 : {100 * (v.absdC >= v.pred_shift - 0.5).mean():.0f}%")
d = v[(v.pred_dir != 0) & (v.meas_dir != 0)]
print(f"방향 일치 (가까운 통과 C 쪽으로 움직였나): {100 * (d.pred_dir == d.meas_dir).mean():.0f}%  ({len(d)}건)")
L = ok.dropna(subset=["lam_local"])
print(f"λ_local 정의 가능 {len(L)}/{len(ok)}건, λ_local 중앙값 {L.lam_local.median():.1f} cm → λ_local/4 = {L.lam_local.median() / 4:.1f} cm")
if len(L):
    print(f"|ΔC| / (λ_local/4) 중앙값 {(L.absdC / (L.lam_local / 4)).median():.2f}")

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
fig.subplots_adjust(wspace=0.32)
lim = 27
ax[0].plot([0, lim], [0, lim], color=GREY, lw=1, ls="--", label="실측 = 예측")
ax[0].scatter(v.pred_shift, v.absdC, s=14, color=BLUE, alpha=0.6)
ax[0].set_xlabel("이론: 가장 가까운 통과 C까지 [cm]"); ax[0].set_ylabel("실측: 탈출까지 |ΔC| [cm]")
ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim); ax[0].legend(frameon=False, fontsize=9.5)
ax[0].set_title(f"(a) 사건 {len(v)}건, ±2 cm 일치 {100 * ((v.absdC - v.pred_shift).abs() <= 2).mean():.0f}%", loc="left", fontsize=11)
if len(L):
    ax[1].plot([0, lim], [0, lim], color=GREY, lw=1, ls="--")
    ax[1].scatter(L.lam_local / 4, L.absdC, s=14, color=ORANGE, alpha=0.6)
    ax[1].axvline(a.lam0 * 100 / 4, color=INK, lw=1, ls=":", label=f"λ₀/4 = {a.lam0 * 25:.2f} cm")
    ax[1].legend(frameon=False, fontsize=9.5)
ax[1].set_xlabel("그 자리의 λ_local/4 [cm]"); ax[1].set_ylabel("실측 |ΔC| [cm]")
ax[1].set_xlim(0, lim); ax[1].set_ylim(0, lim)
ax[1].set_title(f"(b) λ_local 정의 가능 {len(L)}건", loc="left", fontsize=11)
if len(L):
    ax[2].hist(L.lam_local, bins=np.arange(0, 60, 2), color=ORANGE, alpha=0.85, edgecolor="white")
    ax[2].axvline(a.lam0 * 100, color=INK, lw=1.2, ls=":", label=f"λ₀ = {a.lam0 * 100:.0f} cm")
    ax[2].legend(frameon=False, fontsize=9.5)
ax[2].set_xlabel("정지 자리에서 쌍이 느끼는 파장 λ_local [cm]"); ax[2].set_ylabel("사건 수")
ax[2].set_title("(c) 정지 대역 간격 × 2", loc="left", fontsize=11)
for x in ax:
    x.grid(alpha=0.3); x.set_axisbelow(True)
fig.savefig(os.path.join(a.out, "fig_escape_theory_1D.png"), facecolor="white", bbox_inches="tight")
print("saved", os.path.join(a.out, "fig_escape_theory_1D.png"), "and escape_theory_1D.csv")
