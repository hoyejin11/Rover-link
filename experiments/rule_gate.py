"""
룰베이스 관문 — C 를 바꾸는 게 실제로 이득인가, 그 이득이 λ 를 아는 데서 오는가.

PPO 를 돌리기 전에 반드시 통과해야 하는 관문입니다. 두 가지를 가릅니다.

  질문 1. C 가변의 이득이 존재하는가?
          최선의 전역 고정 C(= 합격선)보다 멀리 가는 전략이 있는가.
          없으면 RL 도 소용없고, 연구 주장 자체를 바꿔야 합니다.

  질문 2. 그 이득이 λ 의존적인가, 아니면 그냥 흔들어서 생기는가?
          단순 진동(λ 를 모름)이 λ 를 아는 규칙과 비슷하게 잘하면,
          정책은 λ 를 읽을 동기가 없고 응답 곡선이 평평해집니다.
          그러면 보상의 ΔC 페널티를 키우거나 평가 지형을 바꿔야 합니다.

지형 난이도를 λ 전체에서 같게 맞춥니다 (amp = λ/4 → 최대 경사 38.1° 고정).
그래야 λ 효과와 난이도 효과가 섞이지 않습니다.

    python rule_gate.py                 # 기본: 6개 파장
    python rule_gate.py --T 25          # 더 길게
    python rule_gate.py --jobs 1
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time, itertools
import numpy as np
import mujoco
import rover_model as R
import rover_dyn as D

G0 = 9.81

p = argparse.ArgumentParser()
p.add_argument("--T",     type=float, default=15.0, help="주행 시간 [s] (RL 에피소드와 동일)")
p.add_argument("--g",     type=float, default=G0)
p.add_argument("--lams",  type=str,   default="0.12,0.16,0.20,0.24,0.28,0.34")
p.add_argument("--slope", type=float, default=38.1, help="모든 파장에서 고정할 최대 경사 [deg]")
p.add_argument("--cmin",  type=float, default=0.18)
p.add_argument("--cmax",  type=float, default=0.44)
p.add_argument("--cstep", type=float, default=0.02)
p.add_argument("--jobs",  type=int,   default=2)
p.add_argument("--rate",  type=float, default=None,
               help="C 최대 변화율 [m/s]. 생략 시 RATE_REF*g/9.81. 0 이면 제한 없음(꼼수 허용)")
a = p.parse_args()

LAMS   = [float(x) for x in a.lams.split(",")]
GEAR   = R.GEAR * a.g / G0
T_SIM  = a.T * (G0 / a.g)
SETTLE = 1.0
# 최대 경사 tanθ = π·amp/λ  →  amp = λ·tanθ/π
AMP_K  = np.tan(np.radians(a.slope)) / np.pi
RATE   = D.rate_limit(a.g) if a.rate is None else (a.rate or None)


def rollout(lam, policy, C0):
    """policy(t, state) -> 목표 C [m].  주행 거리[cm]와 부가 지표를 돌려준다."""
    amp = lam * AMP_K
    m, d, rig = D.make_dyn(C0, modes=[(lam, amp, 0.0)], gear=GEAR, g=a.g)
    D.set_target_C(d, rig, C0)

    while d.time < SETTLE:
        mujoco.mj_step(m, d)

    x0, t0, dt = D.com_x(d, rig), d.time, m.opt.timestep
    cs, dcs, maxtilt, work = [], [], 0.0, 0.0
    lastC = C0
    while d.time < T_SIM:
        tgt = policy(d.time - t0, d, rig)
        if RATE is None:
            D.set_target_C(d, rig, tgt)
        else:
            D.step_target_C(d, rig, tgt, dt, RATE)
        D.drive(d, rig)
        mujoco.mj_step(m, d)
        work += D.link_power(d, rig) * dt
        maxtilt = max(maxtilt, D.tilt_deg(d, "rover_A"), D.tilt_deg(d, "rover_B"))
        c = D.get_C(d, rig)
        cs.append(c); dcs.append(abs(c - lastC)); lastC = c

    dist = abs(D.com_x(d, rig) - x0) * 100
    return dict(dist_cm=dist, C_mean_cm=float(np.mean(cs)) * 100,
                C_std_cm=float(np.std(cs)) * 100,
                dC_total_cm=float(np.sum(dcs)) * 100, tilt=maxtilt,
                link_W=work / (d.time - t0))


# ---- 전략들 ----

def p_fixed(C):
    return lambda t, d, rig: C


def p_wiggle(Cmid, A, f):
    return lambda t, d, rig: Cmid + A * np.sin(2 * np.pi * f * t)


def _job(args):
    kind, lam, par = args
    if kind == "fixed":
        return (kind, lam, par, rollout(lam, p_fixed(par), par))
    if kind == "wiggle":
        Cmid, A, f = par
        return (kind, lam, par, rollout(lam, p_wiggle(Cmid, A, f), Cmid))
    raise ValueError(kind)


if __name__ == "__main__":
    Cs = [round(c, 4) for c in np.arange(a.cmin, a.cmax + 1e-9, a.cstep)]
    t_start = time.time()

    # ---- 1단계: 파장별 고정 C 전수 탐색 ----
    jobs = [("fixed", lam, C) for lam in LAMS for C in Cs]
    print(f"g={a.g}  T={T_SIM:.0f}s  최대경사={a.slope}°  "
          f"파장 {len(LAMS)}개 x 고정C {len(Cs)}개 = {len(jobs)} 회")
    print(f"C 변화율 제한: " +
          (f"{RATE*100:.1f} cm/s" if RATE else "없음 (진동 추진 꼼수 허용 — 비교용)"))
    print("1단계: 고정 C 전수 탐색 ...", flush=True)

    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            fixed_res = pool.map(_job, jobs)
    else:
        fixed_res = [_job(j) for j in jobs]

    table = {}   # (lam, C) -> dist
    for _, lam, C, r in fixed_res:
        table[(lam, C)] = r["dist_cm"]

    print(f"\n{'C[cm]':>6} | " + " ".join(f"{l*100:7.0f}" for l in LAMS))
    print("-" * (9 + 8 * len(LAMS)))
    for C in Cs:
        print(f"{C*100:6.1f} | " +
              " ".join(f"{table[(l, C)]:7.1f}" for l in LAMS))
    print("-" * (9 + 8 * len(LAMS)))

    # 파장별 최적 고정 C (= oracle), 전역 최선 고정 C (= 합격선)
    best_per_lam = {l: max(Cs, key=lambda C: table[(l, C)]) for l in LAMS}
    global_best = max(Cs, key=lambda C: np.mean([table[(l, C)] for l in LAMS]))

    print(f"{'최적C':>6} | " + " ".join(f"{best_per_lam[l]*100:7.0f}" for l in LAMS))
    print(f"{'C/λ':>6} | " +
          " ".join(f"{best_per_lam[l]/l:7.2f}" for l in LAMS))
    print(f"\n전역 최선 고정 C = {global_best*100:.0f} cm  "
          f"(평균 주행 {np.mean([table[(l, global_best)] for l in LAMS]):.1f} cm)  <<< 합격선")

    # ---- 2단계: 진동 전략 ----
    print("\n2단계: 진동 전략 (λ 를 모름) ...", flush=True)
    Cmid = global_best
    wig = [(Cmid, 0.04, 0.5), (Cmid, 0.04, 1.0), (Cmid, 0.08, 1.0), (Cmid, 0.08, 2.0)]
    wjobs = [("wiggle", lam, w) for lam in LAMS for w in wig]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            wig_res = pool.map(_job, wjobs)
    else:
        wig_res = [_job(j) for j in wjobs]

    wtab, wwork = {}, {}
    for _, lam, w, r in wig_res:
        wtab[(lam, w)] = r["dist_cm"]
        wwork[(lam, w)] = r["link_W"]

    # ---- 결과표 ----
    print(f"\n{'전략':>26} | " + " ".join(f"{l*100:7.0f}" for l in LAMS) + f" | {'평균':>7}")
    print("-" * (29 + 8 * len(LAMS) + 10))

    rows = []

    def line(name, vals):
        print(f"{name:>26} | " + " ".join(f"{v:7.1f}" for v in vals) +
              f" | {np.mean(vals):7.1f}")
        rows.append(dict(strategy=name, **{f"lam{int(l*100)}": v
                                           for l, v in zip(LAMS, vals)},
                         mean_cm=float(np.mean(vals))))

    line(f"고정 C={global_best*100:.0f} (합격선)",
         [table[(l, global_best)] for l in LAMS])
    for w in wig:
        wk = np.mean([wwork[(l, w)] for l in LAMS])
        line(f"진동 ±{w[1]*100:.0f}cm @{w[2]:.1f}Hz [{wk:.2f}W]",
             [wtab[(l, w)] for l in LAMS])
    line("λ별 최적 고정 (oracle)", [table[(l, best_per_lam[l])] for l in LAMS])

    print("-" * (29 + 8 * len(LAMS) + 10))

    base = np.mean([table[(l, global_best)] for l in LAMS])
    orac = np.mean([table[(l, best_per_lam[l])] for l in LAMS])
    wbest = max(wig, key=lambda w: np.mean([wtab[(l, w)] for l in LAMS]))
    wval = np.mean([wtab[(l, wbest)] for l in LAMS])

    print(f"\n판정")
    print(f"  합격선(전역 최선 고정 C)   : {base:6.1f} cm")
    print(f"  최선의 진동 (λ 모름)       : {wval:6.1f} cm  "
          f"(±{wbest[1]*100:.0f}cm @{wbest[2]:.1f}Hz)")
    print(f"  oracle (λ별 최적 고정 C)   : {orac:6.1f} cm")
    print(f"  oracle 여유폭              : {orac - base:+6.1f} cm "
          f"({(orac/base - 1)*100:+.0f}%)")
    print()
    if orac - base < 10:
        print("  [!] 질문1 실패 — λ 를 알아도 이득이 10cm 미만입니다.")
        print("      평가 지형이 임계 난이도가 아닙니다. 경사나 T 를 조정하십시오.")
    else:
        print("  [OK] 질문1 통과 — λ 를 알면 유의미한 이득이 있습니다. RL 로 노릴 여지가 있음.")
    if wval >= base + 0.7 * (orac - base):
        print("  [!] 질문2 경고 — 단순 진동이 oracle 이득의 70% 이상을 먹습니다.")
        print("      정책이 λ 를 읽지 않고 진동만 배울 위험. ΔC 페널티를 키우거나")
        print("      응답 곡선 측정 시 평균 C 와 진폭을 분리해 보고하십시오.")
    else:
        print("  [OK] 질문2 통과 — 진동만으로는 oracle 에 못 미칩니다. λ 정보에 값이 있음.")

    print(f"\n걸린 시간: {time.time()-t_start:.0f}s")

    os.makedirs("results", exist_ok=True)
    fn = f"results/rule_gate_g{a.g:.2f}_T{a.T:.0f}.csv"
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"saved: {fn}")
