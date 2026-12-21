# check_stall_phase2.py — 출발 위상을 바꿔 가며 멈춘 자리 확인
import numpy as np, lunar_env as L, rover_dyn as D
from check_stall_phase import terrain_profile   # 앞 스크립트와 같은 폴더

PHASE = 0.0
def _build_phase(self, C0):
    m, d, rig = D.make_dyn(C0, modes=[(self.fixed_lam, self.fixed_amp, PHASE)], gear=self.gear, g=self.g,
                           cmin=self.cmin - 0.02, cmax=self.cmax + 0.02, mu=self.mu)
    self.terrain_info = dict(kind="sine", lam=self.fixed_lam, amp=self.fixed_amp, phase=PHASE)
    return m, d, rig
L.LunarLinkEnv._build = _build_phase

def run(C_cm, lam=0.20, T=15.0):
    env = L.LunarLinkEnv(terrain="sine", fixed_lam=lam, C0=C_cm / 100, T=T); env.reset(seed=0)
    a = np.array([2 * (C_cm / 100 - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)
    xs, zrow = terrain_profile(env); zmin, zmax = zrow.min(), zrow.max()
    ph = lambda x: float((np.interp(x, xs, zrow) - zmin) / (zmax - zmin))
    d, rig = env.d, env.rig
    start = (ph(d.xpos[rig.bid_A][0]), ph(d.xpos[rig.bid_B][0]))
    log, done = [], False
    while not done:
        _, _, term, trunc, info = env.step(a); done = term or trunc
        log.append((d.time - env.t0, d.xpos[rig.bid_A][0], d.xpos[rig.bid_B][0], info["dist_cm"]))
    t, xA, xB, dist = np.array(log).T
    si = next((i for i in range(len(t)) if (j := np.searchsorted(t, t[i] + 2.0)) < len(t) and dist[j] - dist[i] < 1.0), None)
    out = f"  위상 {np.degrees(PHASE):5.0f}°  출발 A {start[0]:.2f} B {start[1]:.2f}  →  "
    if si is None: print(out + f"통과 {dist[-1]:.0f} cm")
    else: print(out + f"정지 {t[si]:.1f} s, {dist[si]:.0f} cm 간 뒤  A {ph(xA[si]):.2f} B {ph(xB[si]):.2f}")

for C in (20, 30):
    print(f"\nC = {C} cm (C/λ = {C/20:.2f})   (0 = 골, 1 = 마루)")
    for PHASE in (0.0, np.pi / 2, np.pi, 1.5 * np.pi):
        run(C)