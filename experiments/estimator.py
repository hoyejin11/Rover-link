"""
명시적 추정기:  IMU 피치 → 거리축 FFT → 고조파 합 → λ̂ → C*(λ̂) 표 → 목표 C.   (§5 보완관계 실험)

RL 과 역할을 나눠 보는 2×2 실험이다.
    사인(협대역)  : 추정기가 이겨야 한다  (λ 를 읽고 C* 로 바로 간다)
    FBM (광대역)  : RL 이 이긴다          (λ 가 없고, 발밑 장벽에 반응해야 한다)

추정 원리
    피치 스펙트럼에는 λ 와 λ/2(네 바퀴 접지 인계 고조파) 두 선이 선다. λ = 16~22 cm 에서는
    기본파가 거의 0 이고 λ/2 만 남아 "가중 평균 파장"은 단조가 아니다. 그래서 고조파 합
    S(λc) = P(λc) + P(λc/2) 을 λc ≥ 12 cm 후보에서 최대화한다 (음높이 검출과 같은 꼴).
    신뢰도 conf = 두 선 주변 대역 파워 / 전체 파워.  작으면 광대역(FBM) → 게이트.

C*(λ) 표
    results/cstar_amp5_T15.csv (고정 C 전수 탐색, λ 1 cm 격자 8~40 cm). 빠진 격자 λ 는 채운다 (처음 한 번, 수 분).
    통과 창이 C 로 2~4 cm 폭이고 λ 1 cm 당 1~2 cm 씩 움직여서 2 cm 격자로는 모자란다.
    시험은 표에 없는 반 cm λ(13.5, 15.5, ...) 에서 한다. 추정기는 가장 가까운 격자 λ 의 C* 를 쓴다.

    python estimator.py --calib                         # 격자 λ 에서 λ̂ 정확도 + conf 분포 (사인 vs FBM)
    python estimator.py --sine                          # 홀수 λ × 출발 C 5개, 추정기 vs C* 고정 (+ --rl 모델이면 RL 도)
    python estimator.py --fbm                           # FBM 50 seed, 추정기(게이트 on/off) vs 합격선/oracle (+ RL CSV 있으면 같이)
    python estimator.py --sine --fbm --rl models/ppo_spec_best.zip --spec     # 전부 + 2×2 표
    python estimator.py --fbm --multi 3                                      # 다중 파장 모드: 지배 파장 3개의 창 표를 가중 평균 (광대역 가설 시험)

출력: results/estimator_*.csv, figures/estimator_lambda.png, figures/estimator_2x2.png, figures/estimator_trace_*.png
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--calib", action="store_true")
p.add_argument("--sine",  action="store_true")
p.add_argument("--fbm",   action="store_true")
p.add_argument("--rl",    type=str, default=None, help="RL 모델 (.zip). 주면 같은 조건에서 RL 도 돌려 나란히 비교")
p.add_argument("--spec",  action="store_true", help="RL 모델이 --spec 으로 학습됐으면")
p.add_argument("--hist",  type=int, default=40)
p.add_argument("--lams_test", type=str, default="0.135,0.155,0.175,0.195,0.215,0.235,0.255,0.275,0.315")
p.add_argument("--c0s",   type=str, default="20,24,28,32,36")
p.add_argument("--amp",   type=float, default=0.05)
p.add_argument("--seeds", type=str, default="2000:2050")
p.add_argument("--rms",   type=float, default=22.0)
p.add_argument("--lam0",  type=float, default=0.25)
p.add_argument("--T",     type=float, default=15.0)
p.add_argument("--fixed", type=str,   default="18,20,22,24,26,28,30,32,34,36,38,40,42,44")
p.add_argument("--gate",  type=float, default=None, help="conf 게이트 문턱. 생략 시 --calib 결과(사인/FBM 중간)로 자동, 없으면 0.25")
p.add_argument("--warmup", type=float, default=2.5, help="추정 시작 전 주행 시간 [s]")
p.add_argument("--jobs",  type=int, default=None)
p.add_argument("--rebuild", action="store_true")
p.add_argument("--multi", type=int, default=0,
               help="다중 파장 모드: IMU 스펙트럼의 지배 파장 K 개를 뽑아 창 표를 가중 평균해 C 를 고른다 (광대역 지형용 가설 시험). 0 = 단일 λ")
p.add_argument("--grid",  type=str, default=None, help="C* 표의 λ 격자 [m], 쉼표 구분. 기본 0.08~0.40 2 cm 간격")
a = p.parse_args()

LAMS_TEST = [float(x) for x in a.lams_test.split(",")]
C0S = [float(x) / 100 for x in a.c0s.split(",")]
FIXED = [float(x) / 100 for x in a.fixed.split(",")]
LO, HI = (int(x) for x in a.seeds.split(":")); SEEDS = list(range(LO, HI))
GRID = [round(0.08 + 0.01 * i, 3) for i in range(33)] if a.grid is None else [float(x) for x in a.grid.split(",")]   # 8 ~ 40 cm, 1 cm 격자
CSTAR_FN = f"results/cstar_amp{a.amp*100:.0f}_T{a.T:.0f}.csv"


# ============================ 추정기 (spectral.py) ============================
from spectral import estimate_lambda, estimate_lambda_multi, best_C_multi, LAM_MIN, LAM_CEIL


# ============================ C* 표 ============================
def load_cstar():
    tab = {}
    if os.path.exists(CSTAR_FN):
        with open(CSTAR_FN, newline="") as fh:
            for r in csv.DictReader(fh):
                tab.setdefault(round(float(r["lam"]), 3), {})[round(float(r["C"]), 3)] = float(r["dist"])
    return tab


def save_cstar(tab):
    with open(CSTAR_FN, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["lam", "C", "dist"])
        for l in sorted(tab):
            for C in sorted(tab[l]):
                w.writerow([l, C, tab[l][C]])


def cstar_job(args):
    lam, C = args
    import lunar_env as L
    env = L.LunarLinkEnv(terrain="sine", fixed_lam=lam, fixed_amp=a.amp, T=a.T, hist=a.hist, C0=C)
    env.reset(seed=0); env.reset()
    return lam, C, env.rollout_fixed(C)


def ensure_cstar(tab, lams, pool):
    need = [(round(l, 3), round(C, 3)) for l in lams for C in FIXED if round(C, 3) not in tab.get(round(l, 3), {})]
    if need:
        print(f"C* 전수 탐색 {len(need)} 회 (λ {sorted(set(l for l, _ in need))}) ...", flush=True)
        for lam, C, dist in pool.imap_unordered(cstar_job, need):
            tab.setdefault(round(lam, 3), {})[round(C, 3)] = dist
        save_cstar(tab)
    return tab


def probe_order(tab, pass_cm=100.0):
    """탐침 순서: 격자 λ 전체에서 통과(주행 > pass_cm)하는 λ 개수가 많은 C 부터. 유효 추정이 없을 때 쓴다."""
    Cs = sorted({C for d in tab.values() for C in d})
    cover = {C: sum(1 for d in tab.values() if d.get(C, 0) > pass_cm) for C in Cs}
    return sorted(Cs, key=lambda C: -cover[C])


def windows_for(tab, lam):
    """격자에서 가장 가까운 λ 의 C 후보를 주행 거리 내림차순으로"""
    g = min(tab, key=lambda l: abs(l - lam))
    d = tab[g]
    return sorted(d, key=lambda C: -d[C]), g


# ============================ 닫힌 루프 주행 ============================
def _env(kind, lam=None, seed=None, C0=0.32):
    import lunar_env as L
    if kind == "sine":
        env = L.LunarLinkEnv(terrain="sine", fixed_lam=lam, fixed_amp=a.amp, T=a.T, hist=a.hist, C0=C0,
                             spec=True, spec_buf=200)
    else:
        env = L.LunarLinkEnv(terrain="fbm", seeds=[seed], rms_range=(a.rms, a.rms), lam0=a.lam0,
                             T=a.T, hist=a.hist, C0=C0, spec=True, spec_buf=200)
    env.reset(seed=seed if seed is not None else 0); env.reset()
    return env


def run_estimator(env, tab, gate, gated=True, trace=False):
    """추정기 제어기 한 에피소드.
    규칙
      1. 0.25 s 마다 λ̂, conf 계산. conf ≥ gate 이고 λ̂ < 44 cm 이면 '유효'. (gated=False 면 conf 무시)
      2. 유효 추정이 있으면 최근 5개 중앙값 λ̂ 의 격자 C* 로 목표를 둔다. 걸리면(1.5 s 무진행) 그 λ 의 다음 창으로.
      3. 유효 추정이 없는데 걸려 있으면 "많은 λ 에서 통과하는 C" 순서로 1.5 s 씩 시도한다 (신호를 만들기 위한 탐침).
         유효 판정: λ̂ < 44 cm 이고 (conf ≥ gate, 또는 연속 두 추정이 1 cm 안에서 일치하고 conf ≥ 0.6 gate).
      4. 그 외(광대역이라 게이트에 막힘, 움직이는 중)에는 C 를 유지한다.
         → FBM 에서는 "고정 C + 걸리면 훑기" 로 동작한다. 출력에 추정 채택 비율을 같이 찍어 그 사실을 드러낸다.
    """
    cmin, cmax = env.cmin, env.cmax
    act_of = lambda C: np.array([2 * (np.clip(C, cmin, cmax) - cmin) / (cmax - cmin) - 1], dtype=np.float32)
    target = float(env.C0_fixed)
    done, info, k = False, {}, 0
    lam_valid, conf_all, n_est, used = [], [], 0, 0
    win_idx, last_x, last_t_prog, cur_lam = 0, None, 0.0, None
    probe_seq = probe_order(tab); probe_i, probe_arrived, prev_lh = None, None, None
    tr = dict(t=[], C=[], target=[], lam=[], conf=[], dist=[])
    while not done:
        obs, _, term, trunc, info = env.step(act_of(target)); done = term or trunc; k += 1
        t = env.d.time - env.t0
        if last_x is None or info["dist_cm"] - last_x > 1.0:
            last_x = info["dist_cm"]; last_t_prog = t
        stalled = (t - last_t_prog) > 1.5
        if k % 5 == 0 and t >= a.warmup and len(env._xbuf) > 20:
            if a.multi > 0:
                lam_w, cf, span = estimate_lambda_multi(env._xbuf, env._pbuf, K=a.multi)
                lh = lam_w[0][0] if lam_w else np.nan
            else:
                lh, cf, span = estimate_lambda(env._xbuf, env._pbuf)
            if not np.isnan(lh):
                n_est += 1; conf_all.append(cf)
                stable = (prev_lh is not None) and abs(lh - prev_lh) <= 0.01
                valid = (lh < LAM_CEIL) and ((cf >= gate) or (not gated) or (stable and cf >= 0.6 * gate))
                prev_lh = lh
                if valid:
                    lam_valid.append(lh); used += 1
                    if a.multi > 0:
                        # 천장(≥44) 성분은 "범위 밖 파장" 이라 버리고 나머지를 재정규화
                        lw = [(l, w) for l, w in lam_w if l < LAM_CEIL]
                        if lw:
                            ws = sum(w for _, w in lw); lw = [(l, w / ws) for l, w in lw]
                            cands, _ = best_C_multi(tab, lw)
                            key = round(sum(l * w for l, w in lw), 3)
                        else:
                            cands, key = None, None
                        if cands:
                            if cur_lam is None or abs(key - cur_lam) > 0.01:
                                cur_lam, win_idx = key, 0
                            if stalled:
                                win_idx = (win_idx + 1) % min(3, len(cands)); last_t_prog = t
                            target = cands[win_idx]
                    else:
                        lam_med = float(np.median(lam_valid[-5:]))
                        cands, g = windows_for(tab, lam_med)
                        if cur_lam is None or abs(g - cur_lam) > 1e-6:
                            cur_lam, win_idx = g, 0
                        if stalled:
                            win_idx = (win_idx + 1) % min(3, len(cands)); last_t_prog = t
                        target = cands[win_idx]
        # 유효 추정이 없는데 걸려 있으면: 신호가 없으니 C 를 끝에서 끝으로 훑는다 (탐침).
        # 한쪽 끝에 닿고도 1.5 s 더 안 움직이면 반대쪽 끝으로.
        if not lam_valid and stalled:
            if probe_i is None:
                probe_i, probe_arrived = 0, None
            at_c = abs(info["C_cm"] / 100 - probe_seq[probe_i]) < 0.005
            if at_c and probe_arrived is None:
                probe_arrived = t
            if at_c and probe_arrived is not None and t - probe_arrived > 1.5:
                probe_i = (probe_i + 1) % len(probe_seq); probe_arrived = None; last_t_prog = t
            target = probe_seq[probe_i]
        elif lam_valid:
            probe_i = None
        if trace:
            tr["t"].append(t); tr["C"].append(info["C_cm"]); tr["target"].append(target * 100)
            tr["lam"].append(lam_valid[-1] * 100 if lam_valid else np.nan)
            tr["conf"].append(conf_all[-1] if conf_all else np.nan); tr["dist"].append(info["dist_cm"])
    return dict(dist=info["episode_dist_cm"], C_mean=info["C_mean_cm"], C_std=info["C_std_cm"],
                lam_hat=float(np.median(lam_valid)) if lam_valid else np.nan,
                conf=float(np.median(conf_all)) if conf_all else 0.0,
                used_frac=used / max(n_est, 1), trace=tr if trace else None)


_model = None
def run_rl(env):
    global _model
    if _model is None:
        from stable_baselines3 import PPO
        _model = PPO.load(a.rl, device="cpu")
    # RL 은 자기 관측 크기에 맞는 환경이 필요: 모델에서 플래그를 읽어 다시 만든다
    import lunar_env as L
    fl = L.flags_from_obs_dim(_model.observation_space.shape[0], a.hist)
    fl["act_margin"] = float(max(float(_model.action_space.high[0]) - 1.0, 0.0))
    ti = env.terrain_info
    if ti["kind"] == "sine":
        e = L.LunarLinkEnv(terrain="sine", fixed_lam=ti["lam"], fixed_amp=a.amp, T=a.T, hist=a.hist,
                           C0=env.C0_fixed, **fl)
        e.reset(seed=0); obs, _ = e.reset()
    else:
        e = L.LunarLinkEnv(terrain="fbm", seeds=[ti["seed"]], rms_range=(a.rms, a.rms), lam0=a.lam0,
                           T=a.T, hist=a.hist, C0=env.C0_fixed, **fl)
        e.reset(seed=ti["seed"]); obs, _ = e.reset()
    done, info = False, {}
    while not done:
        act, _ = _model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = e.step(act); done = term or trunc
    return info["episode_dist_cm"]


# ---- 작업 함수 (multiprocessing) ----
_TAB, _GATE = None, None
def _init(tab, gate):
    global _TAB, _GATE
    _TAB, _GATE = tab, gate


def calib_job(args):
    kind, lam, seed = args
    if kind == "sine":
        cands, _ = windows_for(_TAB, lam); C = cands[0]
        env = _env("sine", lam=lam, C0=C)
    else:
        env = _env("fbm", seed=seed, C0=0.32)
    cmin, cmax = env.cmin, env.cmax
    act = np.array([2 * (env.C0_fixed - cmin) / (cmax - cmin) - 1], dtype=np.float32)
    done, info, k, ests = False, {}, 0, []
    while not done:
        _, _, term, trunc, info = env.step(act); done = term or trunc; k += 1
        if k % 5 == 0 and len(env._xbuf) > 20 and (env.d.time - env.t0) >= a.warmup:
            lh, cf, span = estimate_lambda(env._xbuf, env._pbuf)
            if not np.isnan(lh):
                ests.append((lh, cf))
    if not ests:
        return dict(kind=kind, lam=lam, seed=seed, dist=info["episode_dist_cm"], lam_hat=np.nan, conf=0.0, n=0,
                    within15=np.nan, stable_frac=np.nan)
    arr = np.array(ests)
    stable = [abs(arr[i, 0] - arr[i - 1, 0]) <= 0.01 and arr[i, 0] < LAM_CEIL for i in range(1, len(arr))]
    return dict(kind=kind, lam=lam, seed=seed, dist=info["episode_dist_cm"],
                lam_hat=float(np.median(arr[:, 0])), conf=float(np.median(arr[:, 1])), n=len(ests),
                within15=float(np.mean(np.abs(arr[:, 0] - lam) <= 0.015)) if kind == "sine" else np.nan,
                stable_frac=float(np.mean(stable)) if stable else np.nan)


def sine_job(args):
    lam, C0, trace = args
    env = _env("sine", lam=lam, C0=C0)
    r = run_estimator(env, _TAB, _GATE, gated=True, trace=trace)
    out = dict(lam=lam, C0=C0, est_dist=r["dist"], est_C_mean=r["C_mean"], est_C_std=r["C_std"],
               lam_hat=r["lam_hat"], conf=r["conf"], used_frac=r["used_frac"])
    if a.rl:
        out["rl_dist"] = run_rl(_env("sine", lam=lam, C0=C0))
    return out, r["trace"]


def fbm_job(args):
    seed, trace = args
    env = _env("fbm", seed=seed, C0=0.32)
    rg = run_estimator(env, _TAB, _GATE, gated=True, trace=trace)
    env = _env("fbm", seed=seed, C0=0.32)
    ru = run_estimator(env, _TAB, _GATE, gated=False)
    out = dict(seed=seed, est_gated=rg["dist"], est_ungated=ru["dist"], conf=rg["conf"],
               used_frac_gated=rg["used_frac"], lam_hat=ru["lam_hat"])
    if a.rl:
        out["rl_dist"] = run_rl(_env("fbm", seed=seed, C0=0.32))
    return out, rg["trace"]


# ============================ 메인 ============================
if __name__ == "__main__":
    import multiprocessing as mp
    from scipy import stats
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    t0 = time.time()
    jobs = a.jobs or max(1, mp.cpu_count())
    tab = load_cstar()

    with mp.Pool(jobs) as pool:
        tab = ensure_cstar(tab, GRID, pool)                                   # 격자 표 완성
        if a.sine:
            tab = ensure_cstar(tab, LAMS_TEST, pool)                          # 홀수 λ 의 C* (비교용, 추정기는 안 씀)
    tab_grid = {l: d for l, d in tab.items() if any(abs(l - g) < 1e-6 for g in GRID)}   # 추정기에 주는 표 (격자만)

    # ---------- 보정: λ̂ 정확도와 conf 분포 ----------
    gate = a.gate
    cfn = "results/estimator_calib.csv"
    if a.calib or (gate is None and not os.path.exists(cfn)):
        work = [("sine", l, None) for l in GRID if l >= LAM_MIN and round(l * 100) % 2 == 0] + [("fbm", None, s) for s in SEEDS[:20]]
        print(f"보정: 사인 {sum(1 for w in work if w[0]=='sine')} λ + FBM {sum(1 for w in work if w[0]=='fbm')} seed ...", flush=True)
        with mp.Pool(jobs, initializer=_init, initargs=(tab_grid, 0.0)) as pool:
            rows = pool.map(calib_job, work)
        with open(cfn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"저장: {cfn}")
    if os.path.exists(cfn):
        rows = list(csv.DictReader(open(cfn, newline="")))
        sine_rows = [r for r in rows if r["kind"] == "sine" and float(r["dist"]) > 40]
        fbm_rows = [r for r in rows if r["kind"] == "fbm" and float(r["dist"]) > 40]
        if sine_rows:
            err = np.array([abs(float(r["lam_hat"]) - float(r["lam"])) for r in sine_rows]) * 100
            print(f"\n[보정] 사인 격자 λ ({len(sine_rows)}개): |λ̂−λ| 중앙값 {np.median(err):.1f} cm, 최대 {err.max():.1f} cm, "
                  f"1.5 cm 안 {np.mean(err <= 1.5)*100:.0f}%")
            print("       " + "  ".join(f"{float(r['lam'])*100:.0f}→{float(r['lam_hat'])*100:.1f}" for r in sine_rows))
            cs = np.array([float(r["conf"]) for r in sine_rows]); cf = np.array([float(r["conf"]) for r in fbm_rows]) if fbm_rows else np.array([np.nan])
            print(f"       conf: 사인 {np.median(cs):.2f} ({cs.min():.2f}~{cs.max():.2f})   FBM {np.nanmedian(cf):.2f} ({np.nanmin(cf):.2f}~{np.nanmax(cf):.2f})")
            if gate is None and fbm_rows:
                gate = float(np.nanpercentile(cf, 90) + 0.02)               # FBM 의 90% 가 차단되는 선
                print(f"       → 게이트 문턱 자동: {gate:.2f}  (사인 통과 {np.mean(cs >= gate)*100:.0f}%, FBM 차단 {np.nanmean(cf < gate)*100:.0f}%)")
                print("       사인 λ 별 통과: " + "  ".join(f"{float(r['lam'])*100:.0f}:{'O' if float(r['conf'])>=gate else 'X'}" for r in sine_rows))
                print("       (λ ≥ 28 cm 는 15 s 창에 2~3 주기뿐이라 conf 가 낮다. 그 구간은 C* 지형이 평평해 차단돼도 손실이 작다)")
            sf_s = np.array([float(r["stable_frac"]) for r in sine_rows if r["stable_frac"] not in ("", "nan")])
            sf_f = np.array([float(r["stable_frac"]) for r in fbm_rows if r["stable_frac"] not in ("", "nan")])
            if len(sf_s) and len(sf_f):
                print(f"       연속 추정 안정(1 cm 안, λ̂ < 44 cm) 비율: 사인 {sf_s.mean()*100:.0f}%   FBM {sf_f.mean()*100:.0f}%   "
                      f"(낮은 conf 에서의 보조 판정에 쓰임. FBM 값이 높으면 오인 위험)")
    if gate is None:
        gate = 0.25
    print(f"게이트 문턱 conf ≥ {gate:.2f}")

    results = {}
    # ---------- 사인 (표에 없는 λ) ----------
    if a.sine:
        work = [(l, C0, (C0 == C0S[len(C0S) // 2])) for l in LAMS_TEST for C0 in C0S]
        print(f"\n사인 시험: {len(LAMS_TEST)} λ × {len(C0S)} 출발 C ...", flush=True)
        with mp.Pool(jobs, initializer=_init, initargs=(tab_grid, gate)) as pool:
            out = pool.map(sine_job, work)
        rows = [o for o, _ in out]; traces = {(o["lam"], o["C0"]): tr for o, tr in out if tr is not None}
        fn = f"results/estimator_sine{'_multi%d' % a.multi if a.multi else ''}.csv"
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"\n{'λ[cm]':>6} | {'C*':>4} {'C*주행':>6} | {'추정기':>6} {'±':>4} {'비율':>5} | {'λ̂':>5} {'conf':>5} {'사용':>4}"
              + (f" | {'RL':>6} {'비율':>5}" if a.rl else ""))
        print("-" * (70 + (16 if a.rl else 0)))
        ratio_est, ratio_rl, lam_err = [], [], []
        for l in LAMS_TEST:
            rs = [r for r in rows if abs(r["lam"] - l) < 1e-6]
            g = round(l, 3); d = tab[g]; Cs = max(d, key=d.get); ds = d[Cs]
            e = np.array([r["est_dist"] for r in rs]); lh = np.nanmedian([r["lam_hat"] for r in rs]) * 100
            cf = np.median([r["conf"] for r in rs]); uf = np.mean([r["used_frac"] for r in rs])
            ratio_est.append(e.mean() / ds); lam_err.append(abs(lh - l * 100))
            line = f"{l*100:6.0f} | {Cs*100:4.0f} {ds:6.0f} | {e.mean():6.0f} {e.std():4.0f} {e.mean()/ds*100:4.0f}% | {lh:5.1f} {cf:5.2f} {uf*100:3.0f}%"
            if a.rl:
                rr = np.array([r["rl_dist"] for r in rs]); ratio_rl.append(rr.mean() / ds)
                line += f" | {rr.mean():6.0f} {rr.mean()/ds*100:4.0f}%"
            print(line)
        print("-" * (70 + (16 if a.rl else 0)))
        print(f"사인 평균: 추정기 = C* 의 {np.mean(ratio_est)*100:.0f}%" + (f",  RL = {np.mean(ratio_rl)*100:.0f}%" if a.rl else "")
              + f"   |λ̂−λ| 중앙값 {np.median(lam_err):.1f} cm")
        results["sine"] = dict(est=np.mean(ratio_est), rl=np.mean(ratio_rl) if a.rl else np.nan)
        print(f"저장: {fn}")
        # trace 그림
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        pick = [l for l in LAMS_TEST if l in (0.155, 0.215, 0.275)] or LAMS_TEST[:3]
        fig, ax = plt.subplots(1, len(pick), figsize=(4.2 * len(pick), 3.4), sharey=True)
        ax = np.atleast_1d(ax)
        for axi, l in zip(ax, pick):
            tr = traces[(l, C0S[len(C0S) // 2])]; g = round(l, 3); d = tab[g]; Cs = max(d, key=d.get)
            axi.plot(tr["t"], tr["C"], color="C0", lw=2, label="C (estimator)")
            axi.plot(tr["t"], tr["target"], color="C0", lw=0.8, ls=":", label="target")
            axi.axhline(Cs * 100, color="0.4", ls="--", label="C* (fixed search)")
            lv = np.array(tr["lam"], dtype=float); lv = lv[~np.isnan(lv)]
            axi.set_title(f"λ = {l*100:.1f} cm, λ̂ = {np.median(lv) if len(lv) else float('nan'):.1f} cm"); axi.set_xlabel("t [s]"); axi.grid(alpha=0.3)
        ax[0].set_ylabel("link length C [cm]"); ax[0].legend(fontsize=8)
        plt.tight_layout(); plt.savefig("figures/estimator_trace_sine.png", dpi=170); print("그림: figures/estimator_trace_sine.png")

    # ---------- FBM ----------
    if a.fbm:
        bfn = f"results/baseline_fbm_rms{a.rms:.0f}_{LO}-{HI}.csv"
        base = {}
        if os.path.exists(bfn):
            for r in csv.DictReader(open(bfn, newline="")):
                base[int(r["seed"])] = {k: float(v) for k, v in r.items()}
        else:
            print(f"[경고] {bfn} 없음: eval_policy.py 를 먼저 돌리면 생깁니다. 합격선/oracle 비교 생략")
        rl_csv = None
        if not a.rl:
            cands = [f for f in os.listdir("results") if f.startswith("eval_") and f.endswith(f"_fbm_{LO}-{HI}_C032.csv")]
            pref = [f for f in cands if "spec_best" in f] or cands        # 3차(spec) 결과를 우선
            if pref:
                rl_csv = "results/" + sorted(pref)[-1]
        work = [(s, s == SEEDS[2]) for s in SEEDS]
        print(f"\nFBM 시험: {len(SEEDS)} seed × (게이트 on, off" + (", RL" if a.rl else "") + ") ...", flush=True)
        with mp.Pool(jobs, initializer=_init, initargs=(tab_grid, gate)) as pool:
            out = pool.map(fbm_job, work)
        rows = [o for o, _ in out]
        fn = f"results/estimator_fbm{'_multi%d' % a.multi if a.multi else ''}.csv"
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        eg = np.array([r["est_gated"] for r in rows]); eu = np.array([r["est_ungated"] for r in rows])
        cf = np.array([r["conf"] for r in rows]); uf = np.array([r["used_frac_gated"] for r in rows])
        print(f"\nFBM 추정기: 게이트 on {eg.mean():.1f} cm (추정 채택 비율 {uf.mean()*100:.0f}%),  게이트 off {eu.mean():.1f} cm,  conf 중앙값 {np.median(cf):.2f}")
        rl = None
        if a.rl:
            rl = np.array([r["rl_dist"] for r in rows])
        elif rl_csv:
            rr = {int(r["seed"]): float(r["rl"]) for r in csv.DictReader(open(rl_csv, newline=""))}
            if all(s in rr for s in SEEDS):
                rl = np.array([rr[s] for s in SEEDS]); print(f"RL 수치: {rl_csv}")
        if base:
            keys = [f"C{C*100:.0f}" for C in FIXED if f"C{C*100:.0f}" in base[SEEDS[0]]]
            best_key = max(keys, key=lambda k: np.mean([base[s][k] for s in SEEDS]))
            fixd = np.array([base[s][best_key] for s in SEEDS]); orac = np.array([max(base[s][k] for k in keys) for s in SEEDS])
            rng = np.random.default_rng(0)
            def ci(x):
                bs = [np.mean(rng.choice(x, len(x))) for _ in range(2000)]; return np.percentile(bs, [2.5, 97.5])
            print(f"      합격선(최선 고정 {best_key[1:]}) {fixd.mean():.1f}   oracle {orac.mean():.1f}")
            for name, arr in [("추정기(게이트)", eg), ("추정기(게이트 없음)", eu)] + ([("RL", rl)] if rl is not None else []):
                lo_, hi_ = ci(arr - fixd)
                print(f"      {name:>12}: {arr.mean():6.1f} cm   − 합격선 {np.mean(arr-fixd):+.1f} [{lo_:+.1f}, {hi_:+.1f}]   oracle 회수율 {np.mean(arr-fixd)/np.mean(orac-fixd)*100:.0f}%")
            results["fbm"] = dict(est=np.mean(eg - fixd) / np.mean(orac - fixd), rl=(np.mean(rl - fixd) / np.mean(orac - fixd)) if rl is not None else np.nan,
                                  est_abs=eg.mean(), rl_abs=rl.mean() if rl is not None else np.nan, fixd=fixd.mean(), orac=orac.mean())
        print(f"저장: {fn}")

    # ---------- 2×2 ----------
    if "sine" in results and "fbm" in results:
        s, f = results["sine"], results["fbm"]
        print("\n================ 2×2 ================")
        print(f"{'':>14} | {'사인 (C* 대비 주행)':>20} | {'FBM (oracle 여유폭 회수율)':>24}")
        print(f"{'추정기':>14} | {s['est']*100:19.0f}% | {f['est']*100:23.0f}%")
        print(f"{'RL':>14} | {s['rl']*100:19.0f}% | {f['rl']*100:23.0f}%")
        print("대각선(추정기↑사인, RL↑FBM)이면 보완관계. 추정기가 FBM 에서도 이기면 '추정기가 그냥 낫다'.")
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.8))
        xx = np.arange(2); w_ = 0.36
        ax.bar(xx - w_/2, [s["est"]*100, f["est"]*100], w_, color="C3", label="explicit estimator (FFT → λ̂ → C*)")
        ax.bar(xx + w_/2, [s["rl"]*100, f["rl"]*100], w_, color="C0", label="RL policy")
        ax.set_xticks(xx); ax.set_xticklabels(["sine (held-out λ)\n% of fixed-C optimum", "FBM (50 seeds)\n% of oracle gain recovered"])
        ax.axhline(100, color="k", lw=0.8, ls="--"); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
        ax.set_title("narrowband vs broadband: who wins where")
        plt.tight_layout(); plt.savefig("figures/estimator_2x2.png", dpi=170); print("그림: figures/estimator_2x2.png")
    print(f"\n({time.time()-t0:.0f}s)")
