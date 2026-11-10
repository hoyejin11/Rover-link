import numpy as np, mujoco, lunar_env as L, rover_dyn as D

def build(C_cm, phase, lam=0.20):
    def _b(self, C0):
        m, d, rig = D.make_dyn(C0, modes=[(self.fixed_lam, self.fixed_amp, phase)], gear=self.gear, g=self.g,
                               cmin=self.cmin - 0.02, cmax=self.cmax + 0.02, mu=self.mu)
        self.terrain_info = {}
        return m, d, rig
    L.LunarLinkEnv._build = _b
    env = L.LunarLinkEnv(terrain="sine", fixed_lam=lam, C0=C_cm / 100, T=15.0); env.reset(seed=0)
    return env

def contacts(env, label):
    m, d = env.m, env.d
    bname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or f"body{m.geom_bodyid[g]}"
    f = np.zeros(6); load = {}
    for i in range(d.ncon):
        c = d.contact[i]
        g = c.geom2 if c.geom1 == 0 else c.geom1
        mujoco.mj_contactForce(m, d, i, f)
        load[g] = load.get(g, 0.0) + f[0]                     # 수직 성분 [N]
    print(f"\n[{label}] 접촉 geom {len(load)}개")
    for g in sorted(load):
        x, z = d.geom_xpos[g][0] * 100, d.geom_xpos[g][2] * 100
        print(f"   geom{g:2d}  {bname(g):14s}  x {x:7.1f} cm  z {z:5.1f} cm  수직력 {load[g]:5.1f} N")
    print(f"   수직력 합 {sum(load.values()):.1f} N   (쌍 무게 {1.134*9.81:.1f} N)")
    # 안 닿은 바퀴도 보기: 바퀴로 추정되는 geom(원통/구) 전부
    for g in range(m.ngeom):
        if g not in load and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE):
            print(f"   geom{g:2d}  {bname(g):14s}  x {d.geom_xpos[g][0]*100:7.1f} cm  z {d.geom_xpos[g][2]*100:5.1f} cm  (떠 있음)")

for C, ph, lab in ((20, 1.5 * np.pi, "C=20, 위상 270° (마루-마루 출발)"),
                   (20, 0.0, "C=20, 위상 0° (골-골)"),
                   (30, 0.0, "C=30, 위상 0° (마루-골)")):
    env = build(C, ph)
    a = np.array([2 * (C / 100 - env.cmin) / (env.cmax - env.cmin) - 1], dtype=np.float32)
    for _ in range(40):          # 2 s 구동
        env.step(a)
    contacts(env, lab)