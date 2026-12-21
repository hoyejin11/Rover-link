"""
고정 C 재검증 — 가변 C 모델(rover_dyn)이 고정 C 모델(_v3 스윕)을 재현하는가.

RL 로 넘어가기 전의 관문입니다. 연결 방식을 weld 제약에서 slide 조인트로 바꿨으니,
물리가 그대로인지 확인하지 않으면 나중에 RL 결과가 이상할 때 원인을 못 찾습니다.

    python verify_fixed.py                      # 지구, lam=20cm
    python verify_fixed.py --g 1.62             # 달
    python verify_fixed.py --jobs 1             # 코어 1개로 (느리지만 메모리 적게)

측정 규약은 rover_sweep.py 와 글자 단위로 같습니다.
  정착 1.0초 → 25초(지구 기준) 주행 → 0.5초마다 제자리 판정(문턱 2mm, g 에 비례)
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os, csv, time
import numpy as np
import mujoco
import rover_model as R
import rover_dyn as D

G0 = 9.81

p = argparse.ArgumentParser()
p.add_argument("--g",     type=float, default=G0)
p.add_argument("--lam",   type=float, default=0.20)
p.add_argument("--amp",   type=float, default=0.05)
p.add_argument("--cmin",  type=float, default=0.16)
p.add_argument("--cmax",  type=float, default=0.44)
p.add_argument("--cstep", type=float, default=0.02)
p.add_argument("--T",     type=float, default=25.0)
p.add_argument("--jobs",  type=int,   default=2)
p.add_argument("--mu",    type=float, default=None,
               help="바퀴-지형 마찰. 생략 시 1.2 (_v3 와 동일). 레골리스 조건은 0.6 정도")
p.add_argument("--ref",   type=str,   default=None,
               help="비교할 고정 C 결과 CSV. 생략 시 results/rover_g{G}_lam{LAM}_v3.csv")
a = p.parse_args()

MODES     = [(a.lam, a.amp, 0.0)]
GEAR      = R.GEAR * a.g / G0
T_SIM     = a.T * (G0 / a.g)
STUCK_EPS = 0.002 * (a.g / G0)
SETTLE    = 1.0


def run(C):
    """고정 C 1점. rover_sweep.run 과 같은 양을 돌려준다."""
    m, d, rig = D.make_dyn(C, modes=MODES, gear=GEAR, g=a.g,
                           mu=a.mu if a.mu is not None else D.MU_DEFAULT)
    D.set_target_C(d, rig, C)

    while d.time < SETTLE:
        mujoco.mj_step(m, d)

    x0, t0 = D.com_x(d, rig), d.time
    stuck, lastx, lastc, maxtilt = 0.0, x0, d.time, 0.0
    nct, cerr, lforce = [], [], []

    while d.time < T_SIM:
        D.drive(d, rig)
        mujoco.mj_step(m, d)
        maxtilt = max(maxtilt, D.tilt_deg(d, "rover_A"), D.tilt_deg(d, "rover_B"))

        if d.time - lastc > 0.5:
            cx = D.com_x(d, rig)
            if abs(cx - lastx) < STUCK_EPS:
                stuck += 0.5
            lastx, lastc = cx, d.time
            nct.append(D.n_contact(m, d, rig))
            cerr.append(abs(D.get_C(d, rig) - C))
            lforce.append(abs(D.link_force(d, rig)))

    dt = d.time - t0
    return dict(
        C_cm=C * 100,
        C_lam=C / a.lam,
        v_cms=(D.com_x(d, rig) - x0) / dt * 100,
        stuck_frac=stuck / dt,
        max_tilt_deg=maxtilt,
        n_contact=float(np.mean(nct)) if nct else 0.0,
        C_err_mm=float(np.mean(cerr)) * 1000 if cerr else 0.0,
        C_err_max_mm=float(np.max(cerr)) * 1000 if cerr else 0.0,
        link_N=float(np.mean(lforce)) if lforce else 0.0,
        link_N_max=float(np.max(lforce)) if lforce else 0.0,
    )


def state_of(stuck):
    return "통과" if stuck < 0.25 else ("경계" if stuck < 0.75 else "갇힘")


def load_ref(fn):
    if not os.path.exists(fn):
        return {}
    out = {}
    with open(fn, newline="") as f:
        for row in csv.DictReader(f):
            out[round(float(row["C_cm"]))] = dict(
                v=float(row["v_cms"]), stuck=float(row["stuck_frac"]),
                nct=float(row["n_contact"]))
    return out


if __name__ == "__main__":
    Cs = list(np.arange(a.cmin, a.cmax + 1e-9, a.cstep))
    ref_fn = a.ref or f"results/rover_g{a.g:.2f}_lam{a.lam*100:.0f}_v3.csv"
    ref = load_ref(ref_fn)

    _, _, rig0 = D.make_dyn(0.26, modes=MODES, gear=GEAR, g=a.g,
                            mu=a.mu if a.mu is not None else D.MU_DEFAULT)
    pi, th = D.pi_number(rig0, GEAR, a.g)
    # 마찰 한계 / 모터 한계 (바퀴 하나, 4바퀴 접지 가정). 1 보다 작으면 마찰 제한 체제
    fr = rig0.mu * (rig0.M * a.g / 4) / (GEAR / R.WR)
    print(f"g={a.g}  gear={GEAR:.4f}  T={T_SIM:.0f}s  stuck_eps={STUCK_EPS*1000:.2f}mm  "
          f"mu={rig0.mu}  (마찰한계/모터한계 = {fr:.2f}, "
          f"{'마찰 제한' if fr < 1 else '모터 제한'} 체제)")
    print(f"Pi={pi:.4f}  theta_max={th:.2f}deg   참조: {ref_fn}"
          f"{'' if ref else '  (없음 — 비교 생략)'}")
    print(f"\n{'C[cm]':>6} {'C/lam':>6} | {'v_new':>8} {'stuck':>6} {'상태':>5} "
          f"| {'v_v3':>8} {'stuck':>6} {'상태':>5} | {'dC[mm]':>7} {'F[N]':>7} {'n_c':>5}")
    print("-" * 96)

    t_start = time.time()
    rows, agree, total = [], 0, 0

    # imap 은 순서를 지키면서 끝나는 대로 돌려주므로 한 줄씩 바로 찍힌다
    if a.jobs > 1:
        from multiprocessing import Pool
        pool = Pool(a.jobs)
        results = pool.imap(run, Cs)
    else:
        results = (run(C) for C in Cs)

    for r in results:
        k = round(r["C_cm"])
        s_new = state_of(r["stuck_frac"])
        if k in ref:
            s_old = state_of(ref[k]["stuck"])
            total += 1
            ok = s_new == s_old
            agree += ok
            mark = " " if ok else "  <<< 불일치"
            oldcol = f"{ref[k]['v']:8.2f} {ref[k]['stuck']:6.2f} {s_old:>5}"
        else:
            mark, oldcol = "", f"{'-':>8} {'-':>6} {'-':>5}"
        print(f"{r['C_cm']:6.1f} {r['C_lam']:6.2f} | {r['v_cms']:8.2f} "
              f"{r['stuck_frac']:6.2f} {s_new:>5} | {oldcol} | "
              f"{r['C_err_max_mm']:7.2f} {r['link_N_max']:7.1f} {r['n_contact']:5.2f}{mark}")
        rows.append(r)

    if a.jobs > 1:
        pool.close(); pool.join()
    print("-" * 96)
    if total:
        print(f"상태 일치: {agree}/{total}")
    print(f"C 추종 오차 최대: {max(r['C_err_max_mm'] for r in rows):.2f} mm")
    print(f"링크 힘 최대:     {max(r['link_N_max'] for r in rows):.1f} N  (한계 {rig0.flink:.1f} N)")
    print(f"걸린 시간: {time.time()-t_start:.0f}s")

    os.makedirs("results", exist_ok=True)
    mutag = f"_mu{a.mu:.2f}" if a.mu is not None else ""
    fn = f"results/verify_dyn_g{a.g:.2f}_lam{a.lam*100:.0f}{mutag}.csv"
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"saved: {fn}")
