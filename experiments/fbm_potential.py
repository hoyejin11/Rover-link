"""
FBM 지형에서  IMU 스펙트럼 → 장벽(포텐셜) 지도 → C  연결 분석.   (§15 보조 분석)

사인 지형에서 세운 그림(지형 스펙트럼 → 두 로버 합 포텐셜의 장벽 → 통과하는 C)이
광대역 FBM 지형에서도 성립하는지, 그리고 RL 이 고른 C(t) 가 그 그림으로 설명되는지 본다.

세 질문
  1. 감지   FBM 위를 달리며 IMU 피치각을 "주행 거리 축"으로 FFT 하면 지형 스펙트럼이 보이는가?
  2. 이론   지형 z(x) 만으로(시뮬레이션 없이) 강체 장벽 모델이 "고정 C 별 주행 거리"를 예측하는가?
            → 측정값(results/baseline_fbm_*.csv) 과 비교.  맞으면 oracle C 도 지도에서 읽힌다.
  3. 제어   RL 의 C(t) 는 장벽 지도 B(x, C) 의 골짜기를 따라가는가?  고정 C 와 비교.

강체 장벽 모델 (barrier.py 의 [rigid] 와 같은 것)
  네 축 x0−d/2, x0+d/2, x0+C−d/2, x0+C+d/2 에 반경 r 바퀴가 얹힐 때의 바퀴 중심 높이 곡선을 구하고,
  강체 몸통은 그 네 점의 위쪽 볼록껍질에 얹힌다. COM 높이 h(x0; C) 의 오르막 경사가 문턱(30°)을
  넘는 지점에서 모터가 진다.  B(x0, C) = 앞으로 w cm 안의 최대 오르막 경사.

    python fbm_potential.py models/ppo_spec_best.zip --spec --C0 32
    python fbm_potential.py models/ppo_spec_best.zip --spec --C0 32 --seeds 2000:2010 --show 2002
    python fbm_potential.py models/ppo_spec_best.zip --spec --C0 32 --no_rollout      # 이론 vs 측정만
    python fbm_potential.py models/ppo_spec_best.zip --spec --C0 32 --thresh_sweep    # 문턱 민감도 포함

읽는 법 ([2] 표)
    B@RL / B@고정 / B@최선 : 각 경로 위에서 앞 15 cm 의 최대 오르막 평균 [deg]. 낮을수록 쉬운 길.
    RL<고정                : RL 의 C 가 고정 C 보다 장벽이 낮거나 같았던 시간 비율
    RL~최선                : RL 의 C 가 지도 최솟값 ±4 cm 안에 있던 시간 비율 (앞을 못 보는 반응형이면 낮게 나옴)
    C_rl / C_or / C_map    : RL 평균 C / 측정 oracle 고정 C / 지도가 고른 고정 C

출력
    results/potential_<model>_<lo>-<hi>.csv        seed 별 요약
    figures/potential_detail_<seed>.png            한 seed: 지형 / 장벽 지도 + RL C(x) / IMU vs 지형 스펙트럼 / 예측 vs 측정
    figures/potential_summary.png                  전체: 예측 vs 측정, RL C vs oracle C, 장벽 비교, σ_eff(C)
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("model", nargs="?", default=None)
p.add_argument("--seeds",   type=str,   default="2000:2050")
p.add_argument("--rms",     type=float, default=22.0)
p.add_argument("--lam0",    type=float, default=0.25)
p.add_argument("--T",       type=float, default=15.0)
p.add_argument("--hist",    type=int,   default=40)
p.add_argument("--C0",      type=float, default=32.0, help="RL 출발 C [cm]")
p.add_argument("--spec",    action="store_true")
p.add_argument("--fixed_ref", type=float, default=32.0, help="비교용 고정 C [cm] (합격선)")
p.add_argument("--thresh",  type=float, default=30.0, help="강체 모델 정지 문턱 [deg]")
p.add_argument("--window",  type=float, default=0.15, help="장벽 지도의 전방 창 [m]")
p.add_argument("--baseline", type=str,  default=None, help="고정 C 측정 CSV. 생략 시 results/baseline_fbm_rms{rms}_{lo}-{hi}.csv")
p.add_argument("--show",    type=int,   default=None, help="상세 그림을 그릴 seed (기본: 첫 seed)")
p.add_argument("--jobs",    type=int,   default=None)
p.add_argument("--no_rollout", action="store_true", help="시뮬레이션 없이 이론 vs 측정만")
p.add_argument("--thresh_sweep", action="store_true", help="문턱 24~36° 에서 이론 vs 측정 일치도를 함께 출력")
p.add_argument("--rebuild", action="store_true", help="궤적 캐시(results/traj_*.npz)를 무시하고 다시 롤아웃")
a = p.parse_args()

LO, HI = (int(x) for x in a.seeds.split(":"))
SEEDS = list(range(LO, HI))
CS_MAP = np.arange(0.18, 0.4401, 0.01)                 # 장벽 지도용 1 cm 격자
CS_MEAS = [0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44]
MAX_DIST_CM = 230.0                                    # 15 s 에 갈 수 있는 상한 (측정 최대 ≈ 221)

import rover_model as R
import terrain_random as TR

D_WB, R_W = 2 * R.WX, R.WR                             # 축간거리 9 cm, 바퀴 반경 3.5 cm
XS = np.linspace(-R.HF_LX, R.HF_LX, R.HF_NX)           # hfield 격자 (2 mm)
DX = XS[1] - XS[0]


# ====================== 이론: 지형 → 장벽 지도 ======================
def terrain_z(seed):
    """lunar_env 가 쓰는 것과 같은 지형 (fbm_row 는 이것을 0~1 로 정규화할 뿐)"""
    return TR.fbm_z(XS, seed=seed, lam0=a.lam0, rms_deg=a.rms)


def wheel_center_curve(z):
    """반경 R_W 바퀴가 각 x 에 얹힐 때 바퀴 중심 높이 (지형의 offset curve)"""
    ss = np.arange(-R_W, R_W + 1e-9, DX)
    yy = np.sqrt(np.maximum(R_W ** 2 - ss ** 2, 0.0))
    out = np.full_like(z, -np.inf)
    for s, y in zip(ss, yy):
        out = np.maximum(out, np.interp(XS + s, XS, z) + y)
    return out


def body_height(hw, C):
    """강체 COM 높이 h(x0; C), x0 = 앞 로버(A) 중심. 네 축 위쪽 볼록껍질을 COM 위치에서 평가."""
    x0 = XS
    ax = [x0 - D_WB / 2, x0 + D_WB / 2, x0 + C - D_WB / 2, x0 + C + D_WB / 2]
    h = [np.interp(xa, XS, hw) for xa in ax]
    xc = x0 + C / 2
    best = np.full_like(x0, -np.inf)
    for i, j in [(0, 2), (0, 3), (1, 2), (1, 3)]:   # xc 를 사이에 두는 쌍 (C > d 이므로 항상)
        line = h[i] + (xc - ax[i]) / (ax[j] - ax[i]) * (h[j] - h[i])
        best = np.maximum(best, line)
    return best


def climb_deg(hb):
    """오르막 경사 [deg]. 진행 방향 −x → dh/dx0 < 0 가 오르막. 내리막은 0."""
    g = np.gradient(hb, XS)
    return np.degrees(np.arctan(np.maximum(-g, 0.0)))


def ahead_max(c, w):
    """B(x0) = x0 에서 앞으로(−x) w 안의 최대값"""
    n = int(round(w / DX))
    pad = np.concatenate([np.full(n, c[0]), c])
    win = np.lib.stride_tricks.sliding_window_view(pad, n + 1)   # win[i] = pad[i : i+n+1] = c[i-n : i+1]
    return win.max(axis=1)


def barrier_map(z):
    """B[k, i] = C_k 에서 x0 = XS[i] 의 전방 최대 오르막 [deg].  climb 도 같이 반환."""
    hw = wheel_center_curve(z)
    B = np.zeros((len(CS_MAP), len(XS))); CL = np.zeros_like(B)
    for k, C in enumerate(CS_MAP):
        cl = climb_deg(body_height(hw, C))
        CL[k] = cl
        B[k] = ahead_max(cl, a.window)
    return B, CL


def predicted_dist_cm(CL, C, thresh):
    """고정 C 로 x0 = −C/2 에서 출발해 −x 로 갈 때, 오르막이 문턱을 처음 넘는 지점까지의 거리"""
    k = int(np.argmin(np.abs(CS_MAP - C)))
    x_start = -C / 2
    i0 = int(np.searchsorted(XS, x_start))
    ahead = CL[k, :i0][::-1]                            # x0 에서 앞쪽으로
    hit = np.nonzero(ahead > thresh)[0]
    if len(hit) == 0:
        return MAX_DIST_CM
    return float(min(hit[0] * DX * 100, MAX_DIST_CM))


# ====================== 스펙트럼 ======================
def dist_spectrum(xpos, sig, dx=0.01, lam_lo=0.06, lam_hi=0.80):
    """거리축 신호 → 파장별 파워. xpos 증가 방향으로 정렬해 균일 리샘플 후 FFT."""
    order = np.argsort(xpos); x, s = np.asarray(xpos)[order], np.asarray(sig)[order]
    span = x[-1] - x[0]
    if span < 0.3:
        return None, None
    n = int(span / dx)
    xg = np.linspace(x[0], x[-1], n)
    sg = np.interp(xg, x, s); sg = sg - sg.mean(); sg = sg * np.hanning(n)
    P = np.abs(np.fft.rfft(sg)) ** 2
    f = np.fft.rfftfreq(n, d=span / (n - 1))
    m = f > 0
    lam = 1.0 / f[m]; P = P[m]
    sel = (lam >= lam_lo) & (lam <= lam_hi)
    return lam[sel], P[sel]


def sigma_eff(lam, Pz, C):
    """점질량 두 로버 포텐셜의 유효 경사 거칠기:  σ²(C) = Σ k² P_z(λ) cos²(πC/λ)"""
    k = 2 * np.pi / lam
    return np.sqrt(np.sum(k ** 2 * Pz * np.cos(np.pi * C / lam) ** 2))


# ====================== 시뮬레이션 ======================
_FL = None
def _env(seed, C0):
    """모델의 관측 플래그(spec / stall_obs / cstar_obs / act_margin)를 모델 파일에서 자동으로 읽어 환경을 만든다.
    --spec 를 따로 안 줘도 되고, 4차 이후 모델(207·210차원)도 그대로 된다."""
    global _FL
    import lunar_env as L
    if _FL is None:
        _FL = L.flags_from_model(a.model, a.hist)
        if a.spec:
            _FL["spec"] = True
    env = L.LunarLinkEnv(terrain="fbm", seeds=[seed], rms_range=(a.rms, a.rms), lam0=a.lam0,
                         T=a.T, hist=a.hist, C0=C0, **_FL)
    env.reset(seed=seed)
    return env


def _log_rollout(env, act_fn):
    import rover_dyn as D
    obs, _ = env.reset()
    t, xc, pitch, C = [], [], [], []
    done, info = False, {}
    while not done:
        obs, _, term, trunc, info = env.step(act_fn(obs))
        done = term or trunc
        t.append(env.d.time - env.t0); xc.append(D.com_x(env.d, env.rig))
        pitch.append(D.pitch_deg(env.d, env.rig)); C.append(D.get_C(env.d, env.rig))
    return dict(t=np.array(t), xc=np.array(xc), pitch=np.array(pitch), C=np.array(C),
                dist=info["episode_dist_cm"])


_model = None
def rollout_job(seed):
    global _model
    if _model is None:
        from stable_baselines3 import PPO
        _model = PPO.load(a.model, device="cpu")
    env = _env(seed, a.C0 / 100)
    rl = _log_rollout(env, lambda o: _model.predict(o, deterministic=True)[0])
    env = _env(seed, a.fixed_ref / 100)
    af = np.array([2 * (a.fixed_ref / 100 - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)
    fx = _log_rollout(env, lambda o: af)
    return seed, rl, fx


# ====================== 걸림/탈출 분석 ======================
def path_climb(CL, traj, win=0.03):
    """궤적 위 각 시점의 '현재' 오르막 요구 [deg] (앞 win 안 최대; 기본 3 cm = 거의 현재)"""
    x0 = traj["xc"] - traj["C"] / 2
    ii = np.clip(np.searchsorted(XS, x0), 0, len(XS) - 1)
    kk = np.clip(np.round((traj["C"] - CS_MAP[0]) / 0.01).astype(int), 0, len(CS_MAP) - 1)
    n = int(round(win / DX))
    out = np.empty(len(ii))
    for j, (k, i) in enumerate(zip(kk, ii)):
        out[j] = CL[k, max(0, i - n):i + 1].max()
    return out


def stall_episodes(traj, climb, thresh, dt):
    """climb > thresh 인 구간들. 각 구간에 대해 (체류시간, 진입 C, 이탈 C, 구간 중 전진거리, 탈출여부, 반응지연)"""
    inside = climb > thresh
    eps = []
    i = 0; n = len(inside)
    while i < n:
        if not inside[i]:
            i += 1; continue
        j = i
        while j < n and inside[j]:
            j += 1
        # 구간 [i, j)
        dwell = (j - i) * dt
        C_in, C_out = traj["C"][i], traj["C"][min(j, n - 1)]
        prog = (traj["xc"][i] - traj["xc"][min(j, n - 1)]) * 100
        escaped = j < n                                  # 에피소드 끝 전에 빠져나왔는가
        # 반응 지연: 진입 후 C 가 1 cm 이상 달라지기까지
        lag = np.nan
        dC = np.abs(traj["C"][i:] - C_in)
        hit = np.nonzero(dC > 0.01)[0]
        if len(hit):
            lag = hit[0] * dt
        eps.append(dict(dwell=dwell, C_in=C_in, C_out=C_out, dC=abs(C_out - C_in) * 100,
                        prog=prog, escaped=escaped, lag=lag, t_in=i * dt))
        i = j
    return eps


# ====================== 메인 ======================
if __name__ == "__main__":
    import multiprocessing as mp
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    t0 = time.time()

    # ---- 측정 (고정 C 베이스라인) ----
    bfn = a.baseline or f"results/baseline_fbm_rms{a.rms:.0f}_{LO}-{HI}.csv"
    meas = {}
    if os.path.exists(bfn):
        with open(bfn, newline="") as f:
            for r in csv.DictReader(f):
                meas[int(r["seed"])] = {C: float(r[f"C{C*100:.0f}"]) for C in CS_MEAS if f"C{C*100:.0f}" in r}
        CS_CMP = [C for C in CS_MEAS if all(C in me for me in meas.values())]   # CSV 에 있는 C 만 비교
        print(f"고정 C 측정값: {bfn} ({len(meas)} seed, C {len(CS_CMP)}개)")
    else:
        CS_CMP = []
        print(f"[경고] {bfn} 없음 → 이론 vs 측정 비교 생략 (eval_policy.py 를 먼저 돌리면 생깁니다)")

    # ---- 이론: 장벽 지도 ----
    print(f"장벽 지도 계산: {len(SEEDS)} seed × {len(CS_MAP)} C ...", flush=True)
    maps = {}
    for s in SEEDS:
        z = terrain_z(s)
        B, CL = barrier_map(z)
        maps[s] = dict(z=z, B=B, CL=CL,
                       pred={C: predicted_dist_cm(CL, C, a.thresh) for C in CS_MEAS})
    print(f"  완료 ({time.time()-t0:.0f}s)")

    # ---- 시뮬레이션 ----
    roll = {}
    tag = os.path.basename(a.model).replace(".zip", "") if a.model else "theory"
    tfn = f"results/traj_{tag}_{LO}-{HI}_C0{a.C0:.0f}_ref{a.fixed_ref:.0f}.npz"
    if not a.no_rollout:
        if a.model is None:
            raise SystemExit("모델 경로가 필요합니다 (또는 --no_rollout)")
        if os.path.exists(tfn) and not a.rebuild:
            Z = np.load(tfn, allow_pickle=True)
            roll = Z["roll"].item()
            print(f"궤적 캐시 사용: {tfn} ({len(roll)} seed)")
        else:
            jobs = a.jobs or max(1, mp.cpu_count())
            print(f"롤아웃: RL + 고정 {a.fixed_ref:.0f} cm, {len(SEEDS)} seed ...", flush=True)
            with mp.Pool(jobs) as pool:
                for s, rl, fx in pool.imap_unordered(rollout_job, SEEDS):
                    roll[s] = dict(rl=rl, fx=fx)
            np.savez_compressed(tfn, roll=np.array(roll, dtype=object))
            print(f"  완료 ({time.time()-t0:.0f}s)  궤적 저장: {tfn}")

    # ================= 1. 이론 vs 측정 =================
    rows = []
    pred_all, meas_all = [], []
    for s in SEEDS:
        pr = maps[s]["pred"]
        rec = dict(seed=s, pred_bestC=max(pr, key=pr.get) * 100, pred_dist_at_ref=pr[a.fixed_ref / 100])
        if s in meas:
            me = meas[s]
            rec["meas_bestC"] = max(CS_CMP, key=lambda C: me[C]) * 100
            rec["meas_oracle"] = max(me[C] for C in CS_CMP)
            pr_cmp = {C: pr[C] for C in CS_CMP}
            rec["meas_at_pred_bestC"] = me[max(pr_cmp, key=pr_cmp.get)]
            rec["meas_at_ref"] = me.get(a.fixed_ref / 100, np.nan)
            for C in CS_CMP:
                pred_all.append(pr[C]); meas_all.append(me[C])
        rows.append(rec)

    from scipy import stats
    if meas:
        pred_all, meas_all = np.array(pred_all), np.array(meas_all)
        rho, pv = stats.spearmanr(pred_all, meas_all)
        # 통과/정지 분류 정확도 (측정 40 cm 미만 = 정지)
        acc = np.mean((pred_all < 40) == (meas_all < 40)) * 100
        # 예측 최선 C 로 달렸을 때 실제 거리 / oracle
        rec_frac = np.mean([r["meas_at_pred_bestC"] for r in rows if "meas_at_pred_bestC" in r]) / \
                   np.mean([r["meas_oracle"] for r in rows if "meas_oracle" in r]) * 100
        print(f"\n[1] 이론(강체 장벽, 문턱 {a.thresh:.0f}°) vs 측정(MuJoCo)  —  {len(pred_all)} (seed, C) 쌍")
        print(f"    주행 거리 순위상관 ρ = {rho:+.2f} (p = {pv:.1e})   통과/정지 분류 일치 {acc:.0f}%")
        if a.thresh_sweep:
            print("    문턱 민감도 (문턱 30° 는 사인 지형 통과/정지 자료에서 독립적으로 보정한 값):")
            for th in [24, 26, 27, 28, 30, 32, 34, 36]:
                pa = np.array([predicted_dist_cm(maps[s]["CL"], C, th) for s in SEEDS if s in meas for C in CS_CMP])
                r_, _ = stats.spearmanr(pa, meas_all); ac_ = np.mean((pa < 40) == (meas_all < 40)) * 100
                print(f"      {th:2d}°: ρ = {r_:+.2f}, 분류 일치 {ac_:.0f}%")
        refs = [r['meas_at_ref'] for r in rows if 'meas_at_ref' in r and not np.isnan(r['meas_at_ref'])]
        ref_frac = (np.mean(refs) / np.mean([r['meas_oracle'] for r in rows if 'meas_oracle' in r]) * 100) if refs else float('nan')
        print(f"    지도가 고른 C 로 실제 달린 거리 = oracle 의 {rec_frac:.0f}%   (합격선 C={a.fixed_ref:.0f} 은 {ref_frac:.0f}%)")

    # ================= 2. RL 과 장벽 지도 =================
    summ = {}
    if roll:
        print(f"\n[2] RL 의 C(t) 와 장벽 지도   (전방 {a.window*100:.0f} cm 최대 오르막, deg)")
        print(f"{'seed':>5} | {'RL주행':>6} {'고정주행':>7} | {'B@RL':>6} {'B@고정':>6} {'B@최선':>6} | "
              f"{'RL<고정':>6} {'RL~최선':>7} | {'C_rl':>5} {'C_or':>5} {'C_map':>5}")
        print("-" * 96)
        agg = dict(b_rl=[], b_fx=[], b_best=[], frac_better=[], frac_near=[], c_rl=[], c_or=[], c_map=[],
                   spec_corr=[])
        for s in SEEDS:
            B, CL = maps[s]["B"], maps[s]["CL"]
            rl = roll[s]["rl"]
            x0 = rl["xc"] - rl["C"] / 2
            ii = np.clip(np.searchsorted(XS, x0), 0, len(XS) - 1)
            kk = np.clip(np.round((rl["C"] - CS_MAP[0]) / 0.01).astype(int), 0, len(CS_MAP) - 1)
            kref = int(np.argmin(np.abs(CS_MAP - a.fixed_ref / 100)))
            b_rl = B[kk, ii]; b_fx = B[kref, ii]; b_best = B[:, ii].min(axis=0)
            c_best = CS_MAP[B[:, ii].argmin(axis=0)]
            frac_better = np.mean(b_rl <= b_fx) * 100
            frac_near = np.mean(np.abs(rl["C"] - c_best) <= 0.04) * 100
            # IMU 스펙트럼 vs 지형 스펙트럼 (같은 구간)
            lam_i, P_i = dist_spectrum(-rl["xc"], rl["pitch"])
            sc = np.nan
            if lam_i is not None and rl["dist"] >= 80:         # 80 cm 는 가야 10~50 cm 대역 스펙트럼이 의미 있음
                xa, xb = rl["xc"].min(), rl["xc"].max()
                m = (XS >= xa) & (XS <= xb)
                lam_t, P_t = dist_spectrum(-XS[m], maps[s]["z"][m])
                if lam_t is not None:
                    band = (lam_i >= 0.10) & (lam_i <= 0.50)
                    Pt_i = np.interp(lam_i[band], lam_t[::-1], P_t[::-1])
                    sc = stats.spearmanr(np.log(P_i[band] + 1e-12), np.log(Pt_i + 1e-12))[0]
                    band2 = (lam_i >= 0.15) & (lam_i <= 0.50)
                    Pt_i2 = np.interp(lam_i[band2], lam_t[::-1], P_t[::-1])
                    sc2 = stats.spearmanr(np.log(P_i[band2] + 1e-12), np.log(Pt_i2 + 1e-12))[0]
                    agg.setdefault("spec_corr15", []).append(sc2)
            c_or = rows[SEEDS.index(s)].get("meas_bestC", np.nan)
            c_map = rows[SEEDS.index(s)]["pred_bestC"]
            print(f"{s:>5} | {rl['dist']:6.0f} {roll[s]['fx']['dist']:7.0f} | {b_rl.mean():6.1f} {b_fx.mean():6.1f} "
                  f"{b_best.mean():6.1f} | {frac_better:5.0f}% {frac_near:6.0f}% | "
                  f"{rl['C'].mean()*100:5.1f} {c_or:5.0f} {c_map:5.0f}")
            for k_, v_ in [("b_rl", b_rl.mean()), ("b_fx", b_fx.mean()), ("b_best", b_best.mean()),
                           ("frac_better", frac_better), ("frac_near", frac_near),
                           ("c_rl", rl["C"].mean() * 100), ("c_or", c_or), ("c_map", c_map), ("spec_corr", sc)]:
                agg[k_].append(v_)
            rows[SEEDS.index(s)].update(rl_dist=rl["dist"], fx_dist=roll[s]["fx"]["dist"],
                                        B_rl=b_rl.mean(), B_fx=b_fx.mean(), B_best=b_best.mean(),
                                        frac_better=frac_better, frac_near=frac_near,
                                        rl_C_mean=rl["C"].mean() * 100, spec_corr=sc)
        print("-" * 96)
        A = {k: np.array(v, dtype=float) for k, v in agg.items()}
        print(f"평균 | RL 주행 {np.mean([roll[s]['rl']['dist'] for s in SEEDS]):.0f}  고정 {np.mean([roll[s]['fx']['dist'] for s in SEEDS]):.0f} | "
              f"전방 장벽: RL 경로 {A['b_rl'].mean():.1f}°, 고정 {a.fixed_ref:.0f} 경로 {A['b_fx'].mean():.1f}°, "
              f"지도 최솟값 {A['b_best'].mean():.1f}°")
        print(f"     | RL 의 C 가 고정 C 보다 장벽이 낮거나 같은 시간 비율 {A['frac_better'].mean():.0f}%, "
              f"지도 최솟값 ±4 cm 안에 있는 비율 {A['frac_near'].mean():.0f}%")
        ok = ~np.isnan(A["c_or"])
        if ok.sum() > 3:
            r1 = stats.spearmanr(A["c_rl"][ok], A["c_or"][ok])[0]
            r2 = stats.spearmanr(A["c_map"][ok], A["c_or"][ok])[0]
            print(f"     | seed 별 C: RL 평균 vs oracle 고정 ρ = {r1:+.2f},  지도 예측 vs oracle 고정 ρ = {r2:+.2f}")
        scs = A["spec_corr"][~np.isnan(A["spec_corr"])]
        if len(scs):
            print(f"[3] 감지: IMU 거리축 스펙트럼 vs 지형 스펙트럼 (10~50 cm 대역, 80 cm 이상 간 {len(scs)} seed) "
                  f"로그파워 순위상관 평균 {scs.mean():+.2f} (seed 별 {scs.min():+.2f} ~ {scs.max():+.2f})")
            if "spec_corr15" in agg:
                s15 = np.array(agg["spec_corr15"], dtype=float); s15 = s15[~np.isnan(s15)]
                print(f"    바퀴 지름(7 cm)의 2배 이상인 15~50 cm 대역만 보면 평균 {s15.mean():+.2f}  (짧은 파장은 바퀴가 걸러냄)")
        summ = A

    # ================= 2b. 걸림과 탈출 =================
    stall = {}
    if roll:
        dt = a.T / len(roll[SEEDS[0]]["rl"]["t"]) if len(roll[SEEDS[0]]["rl"]["t"]) else 0.05
        dt = 0.05
        agg2 = dict(b0_rl=[], b0_fx=[], in_rl=[], in_fx=[], n_rl=0, n_fx=0, esc_rl=0, esc_fx=0,
                    dwell_rl=[], dwell_fx=[], dC_esc=[], dC_stay=[], lag=[], v_in_rl=[], v_in_fx=[],
                    move_lower=[], move_lower_stuck=[], n_moves=0)
        for s in SEEDS:
            CL = maps[s]["CL"]
            for who in ("rl", "fx"):
                tr = roll[s][who]
                cl = path_climb(CL, tr)
                eps = stall_episodes(tr, cl, a.thresh, dt)
                agg2[f"b0_{who}"].append(cl.mean())
                agg2[f"in_{who}"].append(np.mean(cl > a.thresh) * 100)
                agg2[f"n_{who}"] += len(eps)
                agg2[f"esc_{who}"] += sum(e["escaped"] for e in eps)
                agg2[f"dwell_{who}"] += [e["dwell"] for e in eps]
                if (cl > a.thresh).any():
                    v = np.diff(-tr["xc"]) / dt * 100
                    agg2[f"v_in_{who}"].append(v[(cl > a.thresh)[1:]].mean())
                if who == "rl":
                    # 순간순간 맞춤의 직접 검사: C 를 바꾼 순간, 같은 자리에서 새 C 의 오르막 요구가 옛 C 보다 낮은가
                    x0 = tr["xc"] - tr["C"] / 2
                    ii = np.clip(np.searchsorted(XS, x0), 0, len(XS) - 1)
                    kk = np.clip(np.round((tr["C"] - CS_MAP[0]) / 0.01).astype(int), 0, len(CS_MAP) - 1)
                    n3 = int(round(0.03 / DX))
                    for t_ in range(1, len(ii)):
                        if abs(tr["C"][t_] - tr["C"][t_ - 1]) < 0.002:        # 0.2 cm 미만은 '안 움직임'
                            continue
                        i_ = ii[t_]; lo_ = max(0, i_ - n3)
                        b_new = CL[kk[t_], lo_:i_ + 1].max(); b_old = CL[kk[t_ - 1], lo_:i_ + 1].max()
                        if abs(b_new - b_old) < 0.5:                             # 차이 없으면 판정 제외
                            continue
                        agg2["n_moves"] += 1
                        agg2["move_lower"].append(b_new < b_old)
                        if cl[t_ - 1] > a.thresh:
                            agg2["move_lower_stuck"].append(b_new < b_old)
                    agg2["dC_esc"] += [e["dC"] for e in eps if e["escaped"]]
                    agg2["dC_stay"] += [e["dC"] for e in eps if not e["escaped"]]
                    agg2["lag"] += [e["lag"] for e in eps if not np.isnan(e["lag"])]
                rows[SEEDS.index(s)].update({f"B0_{who}": cl.mean(), f"stall_frac_{who}": np.mean(cl > a.thresh) * 100,
                                             f"n_stall_{who}": len(eps),
                                             f"n_escape_{who}": sum(e["escaped"] for e in eps)})
        A2 = {k: (np.array(v, dtype=float) if isinstance(v, list) else v) for k, v in agg2.items()}
        print(f"\n[2b] 걸림과 탈출   (현재 위치의 오르막 요구 = 앞 3 cm 최대, 문턱 {a.thresh:.0f}°)")
        print(f"     현재 오르막 요구 평균: RL {A2['b0_rl'].mean():.1f}°  고정 {A2['b0_fx'].mean():.1f}°")
        print(f"     문턱 넘는 구간에 있던 시간 비율: RL {A2['in_rl'].mean():.0f}%  고정 {A2['in_fx'].mean():.0f}%")
        print(f"     문턱 넘는 구간 진입 횟수 / 그중 끝나기 전에 빠져나온 횟수: "
              f"RL {A2['n_rl']} / {A2['esc_rl']} ({A2['esc_rl']/max(A2['n_rl'],1)*100:.0f}%)   "
              f"고정 {A2['n_fx']} / {A2['esc_fx']} ({A2['esc_fx']/max(A2['n_fx'],1)*100:.0f}%)")
        print(f"     구간 체류 시간 중앙값: RL {np.median(A2['dwell_rl']) if len(A2['dwell_rl']) else np.nan:.2f} s  "
              f"고정 {np.median(A2['dwell_fx']) if len(A2['dwell_fx']) else np.nan:.2f} s")
        if len(A2["v_in_rl"]) and len(A2["v_in_fx"]):
            print(f"     구간 안에서의 전진 속도: RL {A2['v_in_rl'].mean():.1f} cm/s  고정 {A2['v_in_fx'].mean():.1f} cm/s")
        if len(A2["dC_esc"]):
            print(f"     RL 이 빠져나온 구간에서 바꾼 C: 평균 {A2['dC_esc'].mean():.1f} cm"
                  + (f",  못 빠져나온 구간: {A2['dC_stay'].mean():.1f} cm" if len(A2["dC_stay"]) else ""))
        if len(A2["lag"]):
            print(f"     진입 후 C 가 1 cm 이상 움직이기까지 지연 중앙값 {np.median(A2['lag']):.2f} s  (반응형이면 0 보다 뚜렷이 큼)")
        if len(A2["move_lower"]):
            print(f"     [순간순간 맞춤 검사] RL 이 C 를 바꾼 순간, 같은 자리에서 새 C 의 오르막 요구가 옛 C 보다 낮았던 비율: "
                  f"전체 {A2['move_lower'].mean()*100:.0f}% ({len(A2['move_lower'])}회)"
                  + (f",  걸린 상태에서 {A2['move_lower_stuck'].mean()*100:.0f}% ({len(A2['move_lower_stuck'])}회)" if len(A2["move_lower_stuck"]) else "")
                  + "   (무작위면 50%)")
        stall = A2

    # ---- σ_eff(C): 광대역이면 평평하다 ----
    sig_curves = []
    for s in SEEDS:
        lam_t, P_t = dist_spectrum(-XS, maps[s]["z"], lam_lo=0.08, lam_hi=0.60)
        cur = np.array([sigma_eff(lam_t, P_t, C) for C in CS_MAP]); sig_curves.append(cur / cur.mean())
    sig_curves = np.array(sig_curves)
    ratio = sig_curves.max(axis=1) / sig_curves.min(axis=1)
    print(f"\n[4] 점질량 포텐셜의 유효 거칠기 σ_eff(C): FBM 에서 C 에 따른 최대/최소 비 = "
          f"{ratio.mean():.2f} (seed 별 {ratio.min():.2f}~{ratio.max():.2f}).  단일 사인에서는 ∞ (cos 영점).")
    print("    → 광대역 지형은 어떤 C 도 전체적으로 유리하지 않다. 지도 전체가 아니라 '바로 앞 장벽'이 C 를 정한다.")

    # ---- 저장 ----
    fn = f"results/potential_{tag}_{LO}-{HI}.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "seed", k))
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\n저장: {fn}   ({time.time()-t0:.0f}s)")

    # ================= 그림 =================
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _save(path, **kw):
        """Windows 에서 뷰어가 파일을 잠그고 있으면(OSError 22/13) 번호를 붙여 저장"""
        base, ext = os.path.splitext(path)
        for k in range(0, 20):
            fn_ = path if k == 0 else f"{base}_{k}{ext}"
            try:
                plt.savefig(fn_, **kw); print(f"그림: {fn_}" + ("" if k == 0 else f"   (원래 파일이 열려 있어 번호를 붙였습니다)"))
                return
            except OSError:
                continue
        print(f"[경고] {path} 저장 실패 (파일이 잠겨 있음)")

    show = a.show if a.show is not None else SEEDS[0]
    if show in maps:
        z, B = maps[show]["z"], maps[show]["B"]
        fig = plt.figure(figsize=(12, 8.5))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 2.2, 1.6], hspace=0.45, wspace=0.3)
        ax0 = fig.add_subplot(gs[0, :]); ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
        ax2 = fig.add_subplot(gs[2, 0]); ax3 = fig.add_subplot(gs[2, 1])
        # 주행 구간: COM 0 에서 -x 로
        xr = (-2.4, 0.3)
        m = (XS >= xr[0]) & (XS <= xr[1])
        ax0.plot(XS[m] * 100, z[m] * 100, color="0.3", lw=1)
        ax0.set_ylabel("terrain z [cm]"); ax0.set_title(f"seed {show}: terrain (travel → −x)")
        ax0.grid(alpha=0.3)
        im = ax1.imshow(B[:, m], aspect="auto", origin="lower", cmap="magma_r", vmin=0, vmax=60,
                        extent=[XS[m][0] * 100, XS[m][-1] * 100, CS_MAP[0] * 100 - 0.5, CS_MAP[-1] * 100 + 0.5])
        ax1.contour(XS[m] * 100, CS_MAP * 100, B[:, m], levels=[a.thresh], colors="w", linewidths=0.8)
        if show in roll:
            rl = roll[show]["rl"]; fx = roll[show]["fx"]
            x0 = rl["xc"] - rl["C"] / 2
            ax1.plot(x0 * 100, rl["C"] * 100, color="cyan", lw=2, label=f"RL C(x)  ({rl['dist']:.0f} cm)")
            x0f = fx["xc"] - fx["C"] / 2
            ax1.plot(x0f * 100, fx["C"] * 100, color="lime", lw=2, ls="--",
                     label=f"fixed C={a.fixed_ref:.0f}  ({fx['dist']:.0f} cm)")
            ax1.legend(loc="upper left", fontsize=8)
        ax1.set_ylabel("link length C [cm]"); ax1.set_xlabel("front rover x0 [cm]")
        ax1.set_title(f"barrier map B(x0, C): max climb ahead ({a.window*100:.0f} cm)  [white = {a.thresh:.0f}° threshold]")
        cb = fig.colorbar(im, ax=ax1, pad=0.01); cb.set_label("deg")
        # IMU vs 지형 스펙트럼
        if show in roll:
            rl = roll[show]["rl"]
            lam_i, P_i = dist_spectrum(-rl["xc"], rl["pitch"])
            xa, xb = rl["xc"].min(), rl["xc"].max(); mm = (XS >= xa) & (XS <= xb)
            lam_t, P_t = dist_spectrum(-XS[mm], z[mm])
            if lam_i is not None and lam_t is not None:
                ax2.loglog(lam_t * 100, P_t / P_t.max(), color="0.3", label="terrain z(x)")
                ax2.loglog(lam_i * 100, P_i / P_i.max(), color="C0", label="IMU pitch (distance axis)")
                ax2.axvspan(6, 2 * R_W * 100, color="0.9", label="< wheel diameter")
                ax2.set_xlabel("wavelength λ [cm]"); ax2.set_ylabel("normalized power")
                ax2.set_title("sensing: IMU spectrum vs terrain spectrum"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3, which="both")
        # 예측 vs 측정 (이 seed)
        pr = maps[show]["pred"]
        cs_cm = np.array(CS_MEAS) * 100
        ax3.bar(cs_cm - 0.45, [pr[C] for C in CS_MEAS], width=0.9, color="C3", alpha=0.7, label="theory (rigid barrier)")
        if show in meas:
            ax3.bar(np.array(CS_CMP) * 100 + 0.45, [meas[show][C] for C in CS_CMP], width=0.9, color="0.4", alpha=0.8, label="measured (MuJoCo)")
        if show in roll:
            ax3.axhline(roll[show]["rl"]["dist"], color="cyan", lw=2, label="RL (adaptive C)")
        ax3.set_xlabel("fixed C [cm]"); ax3.set_ylabel("distance [cm]"); ax3.set_title("fixed-C distance: theory vs measured")
        ax3.legend(fontsize=8); ax3.grid(alpha=0.3, axis="y")
        _save(f"figures/potential_detail_{show}.png", dpi=170, bbox_inches="tight")

    # 요약 그림
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    if meas:
        ax[0, 0].scatter(pred_all, meas_all, s=12, alpha=0.5, color="C3")
        ax[0, 0].plot([0, 230], [0, 230], "k--", lw=0.8)
        ax[0, 0].set_xlabel("theory: distance to first climb > threshold [cm]"); ax[0, 0].set_ylabel("measured distance [cm]")
        ax[0, 0].set_title(f"fixed C: theory vs MuJoCo (ρ = {rho:+.2f}, {len(pred_all)} pairs)"); ax[0, 0].grid(alpha=0.3)
    if summ:
        A = summ; ok = ~np.isnan(A["c_or"])
        ax[0, 1].scatter(A["c_or"][ok], A["c_rl"][ok], s=28, color="C0", label="RL mean C")
        ax[0, 1].scatter(A["c_or"][ok], A["c_map"][ok], s=28, color="C3", marker="s", alpha=0.7, label="barrier-map best C")
        ax[0, 1].plot([18, 44], [18, 44], "k--", lw=0.8)
        ax[0, 1].set_xlabel("oracle fixed C [cm] (measured)"); ax[0, 1].set_ylabel("C [cm]")
        ax[0, 1].set_title("per-seed C: RL and map vs oracle"); ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=0.3)
        if stall:
            A2 = stall
            labels = ["time in stall\nregion [%]", "escape rate\n[%]", "speed inside\n[cm/s]"]
            fx_v = [A2["in_fx"].mean(), A2["esc_fx"] / max(A2["n_fx"], 1) * 100, A2["v_in_fx"].mean() if len(A2["v_in_fx"]) else 0]
            rl_v = [A2["in_rl"].mean(), A2["esc_rl"] / max(A2["n_rl"], 1) * 100, A2["v_in_rl"].mean() if len(A2["v_in_rl"]) else 0]
            xx_ = np.arange(3)
            ax[1, 0].bar(xx_ - 0.18, fx_v, width=0.36, color="0.5", label=f"fixed {a.fixed_ref:.0f}")
            ax[1, 0].bar(xx_ + 0.18, rl_v, width=0.36, color="C0", label="RL C(t)")
            ax[1, 0].set_xticks(xx_); ax[1, 0].set_xticklabels(labels, fontsize=9)
            ax[1, 0].set_title(f"stall regions (climb > {a.thresh:.0f}°): getting stuck vs getting out")
            ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=0.3, axis="y")
        else:
            vals = [A["b_fx"].mean(), A["b_rl"].mean(), A["b_best"].mean()]
            errs = [A["b_fx"].std(), A["b_rl"].std(), A["b_best"].std()]
            ax[1, 0].bar([f"fixed {a.fixed_ref:.0f}", "RL C(t)", "map minimum"], vals, yerr=errs, capsize=4,
                         color=["0.5", "C0", "C3"], alpha=0.85)
            ax[1, 0].axhline(a.thresh, color="k", ls="--", lw=0.8)
            ax[1, 0].set_ylabel(f"mean climb ahead ({a.window*100:.0f} cm) [deg]")
            ax[1, 0].set_title("barrier along the path (lower is easier)"); ax[1, 0].grid(alpha=0.3, axis="y")
    for cur in sig_curves:
        ax[1, 1].plot(CS_MAP * 100, cur, color="C0", alpha=0.25, lw=1)
    lam_s = 0.20
    sine = np.abs(np.cos(np.pi * CS_MAP / lam_s)); sine = sine / sine.mean()
    ax[1, 1].plot(CS_MAP * 100, sine, color="C3", lw=2.5, label="single sine λ = 20 cm")
    ax[1, 1].plot([], [], color="C0", alpha=0.6, label=f"FBM seeds (n={len(sig_curves)})")
    ax[1, 1].set_xlabel("link length C [cm]"); ax[1, 1].set_ylabel("σ_eff(C) / mean")
    ax[1, 1].set_title("effective roughness of the pair potential vs C"); ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3)
    plt.tight_layout()
    _save("figures/potential_summary.png", dpi=170)
