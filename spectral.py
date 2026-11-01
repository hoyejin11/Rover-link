"""
스펙트럼 지각 공용 모듈 — estimator.py 와 lunar_env.py(--cstar_obs) 가 같이 쓴다.

estimate_lambda : 거리축 피치 → 고조파 합 S(λ)=P(λ)+P(λ/2) 최대 → λ̂, conf
load_cstar      : results/cstar_amp5_T15.csv (고정 C 전수 탐색) → {λ: {C: 주행거리}}
windows_for     : λ̂ 에 가장 가까운 격자 λ 의 C 후보를 주행거리 내림차순으로
"""
import os, csv
import numpy as np

LAM_MIN = 0.12            # 사전 조건: 지형 파장 ≥ 12 cm
LAM_CEIL = 0.44           # 이 위로 붙으면 "범위 안 파장 없음" (광대역)


def estimate_lambda(x, pitch, span_use=0.7, nfft=2048, dx=0.005):
    """거리축 피치 → (λ̂ [m], conf, span [m]).  유효하지 않으면 (nan, 0, span)."""
    x = np.asarray(x, dtype=float); pitch = np.asarray(pitch, dtype=float)
    if len(x) < 16:
        return np.nan, 0.0, 0.0
    order = np.argsort(x); x, pitch = x[order], pitch[order]
    m = x >= x[-1] - span_use; x, pitch = x[m], pitch[m]
    span = x[-1] - x[0]
    if span < 0.25:
        return np.nan, 0.0, span
    n = int(span / dx)
    xg = np.linspace(x[0], x[-1], n)
    pg = np.interp(xg, x, pitch); pg = pg - pg.mean(); pg = pg * np.hanning(n)
    P = np.abs(np.fft.rfft(pg, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, d=dx)
    Pf = lambda lam: np.interp(1.0 / lam, f, P)
    cand = np.arange(LAM_MIN, 0.46, 0.005)
    S = np.array([Pf(l) + Pf(l / 2) for l in cand])
    lam_hat = float(cand[int(np.argmax(S))])
    tot = P[(f >= 1 / 0.60) & (f <= 1 / 0.06)].sum() + 1e-12
    def band(l):
        return P[(f >= 1 / (l * 1.08)) & (f <= 1 / (l * 0.92))].sum()
    conf = (band(lam_hat) + band(lam_hat / 2)) / tot
    return lam_hat, float(conf), span


def load_cstar(fn="results/cstar_amp5_T15.csv", grid_only=True):
    tab = {}
    if not os.path.exists(fn):
        return tab
    with open(fn, newline="") as fh:
        for r in csv.DictReader(fh):
            l = round(float(r["lam"]), 3)
            if grid_only and abs(l * 100 - round(l * 100)) > 1e-6:      # 반 cm 시험 λ 는 제외
                continue
            tab.setdefault(l, {})[round(float(r["C"]), 3)] = float(r["dist"])
    return tab


def windows_for(tab, lam):
    g = min(tab, key=lambda l: abs(l - lam))
    d = tab[g]
    return sorted(d, key=lambda C: -d[C]), g


def estimate_lambda_multi(x, pitch, K=3, span_use=0.7, nfft=2048, dx=0.005, min_sep=0.02):
    """지배 파장 K 개와 가중치.  반환: [(λ_k, w_k), ...] (w 합 1), conf(최대 봉우리 기준), span.
    고조파 합 S(λc) 의 국소 최대를 세기 순으로 고른다 (서로 min_sep 이상 떨어진 것만)."""
    x = np.asarray(x, dtype=float); pitch = np.asarray(pitch, dtype=float)
    if len(x) < 16:
        return [], 0.0, 0.0
    order = np.argsort(x); x, pitch = x[order], pitch[order]
    m = x >= x[-1] - span_use; x, pitch = x[m], pitch[m]
    span = x[-1] - x[0]
    if span < 0.25:
        return [], 0.0, span
    n = int(span / dx)
    xg = np.linspace(x[0], x[-1], n)
    pg = np.interp(xg, x, pitch); pg = pg - pg.mean(); pg = pg * np.hanning(n)
    P = np.abs(np.fft.rfft(pg, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, d=dx)
    Pf = lambda lam: np.interp(1.0 / lam, f, P)
    cand = np.arange(LAM_MIN, 0.46, 0.005)
    S = np.array([Pf(l) + Pf(l / 2) for l in cand])
    peaks = [i for i in range(1, len(S) - 1) if S[i] >= S[i - 1] and S[i] >= S[i + 1]]
    peaks = sorted(peaks, key=lambda i: -S[i])
    chosen = []
    for i in peaks:
        if all(abs(cand[i] - cand[j]) >= min_sep for j in chosen):
            chosen.append(i)
        if len(chosen) >= K:
            break
    if not chosen:
        return [], 0.0, span
    w = np.array([S[i] for i in chosen]); w = w / w.sum()
    tot = P[(f >= 1 / 0.60) & (f <= 1 / 0.06)].sum() + 1e-12
    l0 = cand[chosen[0]]
    def band(l):
        return P[(f >= 1 / (l * 1.08)) & (f <= 1 / (l * 0.92))].sum()
    conf = (band(l0) + band(l0 / 2)) / tot
    return [(float(cand[i]), float(wk)) for i, wk in zip(chosen, w)], float(conf), span


def best_C_multi(tab, lam_w, Cs=None):
    """여러 λ 의 창 표를 가중 평균해 모든 지배 파장에서 동시에 잘 가는 C.  score(C) = Σ w_k · dist(λ_k, C)"""
    if Cs is None:
        Cs = sorted({C for d in tab.values() for C in d})
    score = {}
    for C in Cs:
        sc = 0.0
        for lam, w in lam_w:
            g = min(tab, key=lambda l: abs(l - lam))
            sc += w * tab[g].get(C, 0.0)
        score[C] = sc
    return sorted(Cs, key=lambda C: -score[C]), score


def choose_window(tab, lam, C_now, exclude=(), pass_cm=100.0, stall_cm=50.0, lam_tol=0.01, Cs=None):
    """현재 C 에서 '가장 가깝고 가는 길에 정지 값이 없는' 통과 창을 고른다.
    - 후보: λ̂ 와 λ̂±lam_tol 의 격자 λ 모두에서 주행 > pass_cm 인 C (λ 추정 오차에 강건).
      그런 C 가 없으면 λ̂ 격자에서만 통과하는 C.
    - 비용: |C − C_now| + 4 cm × (경로 위 2 cm 격자점 중 주행 < stall_cm 인 개수).  정지 값을 지나면 멈추기 때문.
    - exclude: 이미 걸렸던 창 (±1 cm) 은 제외.
    반환: (C 목표, 후보 목록 비용순)
    """
    if Cs is None:
        Cs = sorted({C for d in tab.values() for C in d})
    grids = sorted(tab)
    g0 = min(grids, key=lambda l: abs(l - lam))
    neigh = [g for g in grids if abs(g - lam) <= lam_tol + 1e-9] or [g0]
    def ok_all(C):
        return all(tab[g].get(C, 0.0) > pass_cm for g in neigh)
    cands = [C for C in Cs if ok_all(C)] or [C for C in Cs if tab[g0].get(C, 0.0) > pass_cm]
    cands = [C for C in cands if all(abs(C - e) > 0.011 for e in exclude)] or cands
    if not cands:
        return None, []
    def cost(C):
        lo, hi = sorted((C_now, C))
        between = [c for c in Cs if lo + 1e-9 < c < hi - 1e-9]
        n_stall = sum(1 for c in between if tab[g0].get(c, 0.0) < stall_cm)
        return abs(C - C_now) + 0.04 * n_stall
    order = sorted(cands, key=cost)
    return order[0], order
