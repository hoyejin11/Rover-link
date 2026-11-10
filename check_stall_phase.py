# check_stall_phase.py  — 사인 지형에서 고정 C로 달리다 멈춘 자리의 지형 위상 확인
import numpy as np, lunar_env as L

def terrain_profile(env):
    m = env.m
    hid = 0
    nrow, ncol = int(m.hfield_nrow[hid]), int(m.hfield_ncol[hid])
    rx, ry, ez, bz = m.hfield_size[hid]
    Z = np.asarray(m.hfield_data[:nrow * ncol]).reshape(nrow, ncol) * ez
    xs = np.linspace(-rx, rx, ncol)
    return xs, Z[nrow // 2]                     # 가운데 줄 (1D 사인이라 어느 줄이든 같음)

def run(C_cm, lam=0.20, T=15.0):
    env = L.LunarLinkEnv(terrain="sine", fixed_lam=lam, C0=C_cm / 100, T=T)
    env.reset(seed=0)
    a = np.array([2 * (C_cm / 100 - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)
    xs, zrow = terrain_profile(env)
    zmin, zmax = zrow.min(), zrow.max()
    ph = lambda x: float((np.interp(x, xs, zrow) - zmin) / (zmax - zmin))   # 0 = 골, 1 = 마루
    log, done = [], False
    while not done:
        _, _, term, trunc, info = env.step(a); done = term or trunc
        d, rig = env.d, env.rig
        log.append((d.time - env.t0, d.xpos[rig.bid_A][0], d.xpos[rig.bid_B][0], info["dist_cm"]))
    log = np.array(log)
    t, xA, xB, dist = log.T
    # 정지 판정: 이후 2 s 동안 1 cm 미만 전진한 첫 시점
    stall_i = None
    for i in range(len(t)):
        j = np.searchsorted(t, t[i] + 2.0)
        if j < len(t) and dist[j] - dist[i] < 1.0:
            stall_i = i; break
    print(f"\nC = {C_cm} cm (C/λ = {C_cm/100/lam:.2f})  15 s 주행 {dist[-1]:.0f} cm")
    if stall_i is None:
        print("  정지 없음 (통과)"); return
    i = stall_i; dax = 0.045                    # 축간 9 cm → 축은 몸통 중심 ±4.5 cm
    for name, x in (("앞 로버 A", xA[i]), ("뒤 로버 B", xB[i])):
        print(f"  {name}: 몸통 밑 {ph(x):.2f}  앞축 {ph(x - dax):.2f}  뒷축 {ph(x + dax):.2f}   (0 = 골, 1 = 마루)")
    print(f"  정지 시각 {t[i]:.1f} s, 그때까지 {dist[i]:.0f} cm")

for C in (20, 30, 40, 26):
    run(C)