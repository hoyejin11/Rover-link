"""
luna-link gymnasium 환경 — 정책이 IMU 만 보고 연결 길이 C 를 고른다.

설계 (논문 §14 와 일치)
  관측  : 고유수용감각만. 피치각, 피치 각속도, 전진 속도(바퀴 오도메트리), 현재 C, 링크 힘.
          최근 hist 프레임을 쌓아서 준다 (기본 40 프레임 × 50 ms = 2 초).
          지형 정보는 어디에도 없다. 정책이 IMU 이력에서 스스로 읽어야 한다.
  행동  : 스칼라 [-1, 1] → 목표 C ∈ [cmin, cmax]. 절대 목표값이다 (증분 아님).
          그래야 응답 곡선 C_policy(λ) 를 행동 출력에서 바로 읽을 수 있다.
  제한  : 목표 C 는 rover_dyn.step_target_C 를 거쳐 변화율 4 cm/s (지구 기준, g 비례) 로만
          움직인다. 정책이 C 를 고주파로 흔들어 추진력을 얻는 꼼수를 막는다 (rule_gate 참조).
  보상  : 전진 거리 [cm] − dC_penalty × |목표 C 변화 [cm]|.  그게 전부다.
          강체 모델의 오르막각 같은 "이론 점수"는 보상에 넣지 않는다 (§14-3).
  지형  : fbm   — 1D FBM 골판지 (학습·주평가). 사인 없음.
          fbm2d — 2D FBM 울퉁불퉁 (일반화 평가).
          sine_switch — 60~100 cm 마다 λ(12~34 cm)가 바뀌는 위상 연속 사인 (사인 전용 학습·λ 추종 평가).
          sine  — 단일 사인 λ 고정 (응답 곡선 측정 전용. 학습에 쓰지 말 것).
  종료  : T 초 경과(truncated). 전복(기울기 > 60°) 또는 지형 끝(|x| > 3.6 m) 이면 terminated.

사용
    env = LunarLinkEnv()                                   # 학습 기본값
    env = LunarLinkEnv(seeds=list(range(2000, 2100)))      # 평가: seed 순서대로
    env = LunarLinkEnv(terrain="sine", fixed_lam=0.20)     # 응답 곡선
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import rover_model as R
import rover_dyn as D
import terrain_random as TR

G0 = 9.81


def flags_from_obs_dim(dim, hist=40, n_ch=5, n_spec=6):
    """학습된 모델의 관측 크기로 환경 플래그를 복원한다 (평가 스크립트가 --spec 등을 틀리지 않게)."""
    extra = dim - hist * n_ch
    for spec in (False, True):
        for stall in (False, True):
            for cstar in (False, True):
                if (n_spec if spec else 0) + (1 if stall else 0) + (3 if cstar else 0) == extra:
                    return dict(spec=spec, stall_obs=stall, cstar_obs=cstar)
    raise ValueError(f"관측 크기 {dim} 를 해석할 수 없습니다 (hist={hist})")


def flags_from_model(path, hist=40):
    """모델의 관측 크기 → spec/stall_obs/cstar_obs, 행동 공간 폭 → act_margin"""
    from stable_baselines3 import PPO
    m = PPO.load(path, device="cpu")
    fl = flags_from_obs_dim(m.observation_space.shape[0], hist)
    fl["act_margin"] = float(max(float(m.action_space.high[0]) - 1.0, 0.0))
    return fl


class LunarLinkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self,
                 terrain="fbm", seeds=(0, 1000), rms_range=(18.0, 26.0), lam0=0.25,
                 fixed_lam=0.20, fixed_amp=0.05,
                 g=G0, T=15.0, settle=1.0, ctrl_dt=0.05, hist=40,
                 c_range=(0.18, 0.44), C0=None, dC_penalty=0.05,
                 rate=None, flip_deg=60.0, edge_m=3.6, mu=1.2,
                 mix_p=0.3, mix_lam=(0.12, 0.34),
                 spec=False, spec_buf=120, spec_bands=(0.06, 0.10, 0.14, 0.20, 0.28, 0.40),
                 stall_pen=0.0, stall_obs=False, cstar_obs=False, cstar_table="results/cstar_amp5_T15.csv",
                 act_margin=0.0, sat_pen=0.5, stall_move_bonus=0.0, stall_bonus_mode="novelty"):
        super().__init__()
        # stall_move_bonus : 걸린 상태(1 s 이상 무진행)에서 '아직 안 가 본 C' 로 움직인 만큼 보너스 (step 참고).
        #                    최대 속도로 새 값을 향하면 stall_pen 과 상쇄 → "걸렸을 때 새 C 를 시도하는 건 공짜, 머무르거나 지터는 손해".
        #                    방향은 안 가르친다. 경계에 있으면 갈 수 있는 쪽이 하나라 자연히 반대로 쓸게 된다.
        self.stall_move_bonus = stall_move_bonus
        # stall_bonus_mode : "novelty" = 가 본 C 범위가 넓어진 만큼만 (첫 쓸기는 보상, 되돌아오는 길은 0 → 경계에서 멈추는 맹점)
        #                    "seek"    = novelty + '아직 안 가 본 C 까지의 거리'가 줄어든 만큼 (퍼텐셜 기반). 가 본 범위를 되밟아
        #                                반대쪽으로 가는 길에도 매 스텝 보상이 붙고, 왕복(지터)은 합이 0.
        self.stall_bonus_mode = stall_bonus_mode
        # act_margin : 행동 공간을 [-(1+m), 1+m] 로 넓히고 환경 안에서 [-1,1] 로 잘라 쓴다. 1 을 넘는 만큼 sat_pen 벌점.
        #              가우시안 평균이 경계 밖으로 도망가 탐색이 죽는 것(행동 포화)을 막는다. 0 이면 예전과 동일.
        self.act_margin, self.sat_pen = act_margin, sat_pen
        # ---- 4차/5차 학습용 ----
        # stall_pen : 1 s 넘게 전진이 없으면 매 스텝 이만큼 벌점. "걸린 채 가만히 있기"를 손해로 만든다.
        # stall_obs : 관측에 '마지막 전진 후 지난 시간'(0~3 s 를 0~1 로) 한 칸 추가.
        # cstar_obs : 관측에 명시적 추정기 출력 3칸 추가 [유효(0/1), C*(λ̂) 정규화, conf]. 지각은 FFT, 제어만 학습.
        self.stall_pen, self.stall_obs, self.cstar_obs = stall_pen, stall_obs, cstar_obs
        self._cstar_tab = None
        if cstar_obs:
            import spectral as SP
            self._cstar_tab = SP.load_cstar(cstar_table)
            if not self._cstar_tab:
                raise FileNotFoundError(f"{cstar_table} 가 없습니다. estimator.py 를 먼저 한 번 돌려 C* 표를 만드십시오.")
        self.n_extra = (1 if stall_obs else 0) + (3 if cstar_obs else 0)
        self.mu = mu
        self.mix_p, self.mix_lam = mix_p, mix_lam   # terrain="mix" 일 때만 쓰임
        # 스펙트럼 특징: 최근 spec_buf 프레임(6초, 약 66cm)의 피치각을 주행 거리 축으로
        # 리샘플 → FFT → 파장 대역별 로그 파워 + 지배 파장. 지각을 푸리에로 명시하고
        # 제어만 학습시키는 절제 실험용. 원시 IMU 이력은 그대로 유지한다.
        self.spec, self.spec_buf, self.spec_bands = spec, spec_buf, spec_bands
        self.n_spec = (len(spec_bands) - 1 + 1) if spec else 0
        self.terrain, self.seeds, self.rms_range, self.lam0 = terrain, seeds, rms_range, lam0
        self.fixed_lam, self.fixed_amp = fixed_lam, fixed_amp
        self.g, self.T, self.settle, self.ctrl_dt, self.hist = g, T, settle, ctrl_dt, hist
        self.cmin, self.cmax = c_range
        self.C0_fixed, self.dC_penalty = C0, dC_penalty
        self.rate = D.rate_limit(g) if rate is None else rate
        self.flip_deg, self.edge_m = flip_deg, edge_m
        self.gear = R.GEAR * g / G0
        # 중력 스케일링: 지구 25 초에 가는 거리를 다른 중력에서도 가도록 시간을 늘린다
        self.T_sim = T * (G0 / g)

        self.n_ch = 5
        self.observation_space = spaces.Box(-np.inf, np.inf,
                                            (hist * self.n_ch + self.n_spec + self.n_extra,), np.float32)
        self.action_space = spaces.Box(-(1.0 + act_margin), 1.0 + act_margin, (1,), np.float32)

        self._ep = 0
        self.m = self.d = self.rig = None

    # ---- 지형 ----
    def _build(self, C0):
        kind = self.terrain
        if kind == "mix":
            # FBM 과 단일 사인을 섞는다. 사인 위에서는 C 를 λ 에 맞춰야만 보상이 나오므로
            # 정책이 λ 읽기를 배우도록 강제한다. 응답 곡선 측정이 분포 안 시험이 된다.
            if self.np_random.uniform() < self.mix_p:
                kind = "sine"
                self._mix_lam_now = float(self.np_random.uniform(*self.mix_lam))
            else:
                kind = "fbm"
        if kind == "fbm":
            seed = self._pick_seed()
            rms = float(self.np_random.uniform(*self.rms_range))
            row, elev = TR.fbm_row(seed=seed, lam0=self.lam0, rms_deg=rms)
            m, d, rig = D.make_dyn(C0, hf_row=row, hf_amp=elev, gear=self.gear, g=self.g,
                                   cmin=self.cmin - 0.02, cmax=self.cmax + 0.02, mu=self.mu)
            self.terrain_info = dict(kind="fbm", seed=seed, rms=rms, pp_cm=elev * 100)
        elif kind == "fbm2d":
            seed = self._pick_seed()
            rms = float(self.np_random.uniform(*self.rms_range))
            ny = 400                                   # y 해상도 1.5 mm (2D 는 좌우 차이가 핵심)
            Z, elev = TR.fbm2d_field(seed=seed, rms_deg=rms, ny=ny, lam0=self.lam0)
            xml = D.build_xml_dyn(C0, elev, False, self.gear, self.g,
                                  self.cmin - 0.02, self.cmax + 0.02, mu=self.mu)
            xml = xml.replace(f'nrow="{R.HF_NY}"', f'nrow="{ny}"')
            m = mujoco.MjModel.from_xml_string(xml)
            m.hfield_data[:] = np.asarray(Z, dtype=np.float32).ravel()
            d = mujoco.MjData(m)
            rig = D.Rig(m, C0, self.cmin - 0.02, self.cmax + 0.02)
            d.qpos[rig.qadr_link] = C0; d.ctrl[rig.act_link] = C0
            mujoco.mj_forward(m, d)
            self.terrain_info = dict(kind="fbm2d", seed=seed, rms=rms, pp_cm=elev * 100)
        elif kind == "sine_switch":
            seed = self._pick_seed()
            row, elev, segs = TR.sine_switch_row(seed, amp=self.fixed_amp, lam_range=self.mix_lam)
            m, d, rig = D.make_dyn(C0, hf_row=row, hf_amp=elev, gear=self.gear, g=self.g,
                                   cmin=self.cmin - 0.02, cmax=self.cmax + 0.02, mu=self.mu)
            self.terrain_info = dict(kind="sine_switch", seed=seed, amp=self.fixed_amp, segs=segs)
        elif kind == "sine":
            lam = self._mix_lam_now if self.terrain == "mix" else self.fixed_lam
            m, d, rig = D.make_dyn(C0, modes=[(lam, self.fixed_amp, 0.0)],
                                   gear=self.gear, g=self.g,
                                   cmin=self.cmin - 0.02, cmax=self.cmax + 0.02, mu=self.mu)
            self.terrain_info = dict(kind="sine", lam=lam, amp=self.fixed_amp)
        else:
            raise ValueError(self.terrain)
        return m, d, rig

    def _pick_seed(self):
        """seeds=(lo, hi) 튜플이면 범위에서 무작위, 리스트면 순서대로 (평가용)"""
        if isinstance(self.seeds, tuple) and len(self.seeds) == 2:
            return int(self.np_random.integers(self.seeds[0], self.seeds[1]))
        seq = list(self.seeds)
        return int(seq[self._ep % len(seq)])

    # ---- 관측 ----
    def _frame(self):
        d, rig = self.d, self.rig
        pitch = np.radians(D.pitch_deg(d, rig))
        x = D.com_x(d, rig)
        rate = (pitch - self._prev_pitch) / self.ctrl_dt
        speed = (self._prev_x - x) / self.ctrl_dt            # 전진 = -x
        self._prev_pitch, self._prev_x = pitch, x
        C = D.get_C(d, rig)
        c_norm = 2 * (C - self.cmin) / (self.cmax - self.cmin) - 1
        return np.array([pitch / 0.3, rate / 3.0, speed / 0.15, c_norm,
                         D.link_force(d, rig) / rig.flink], dtype=np.float32)

    def _spec_features(self):
        """피치각 버퍼 → 주행거리 축 리샘플 → FFT → 대역 로그파워(정규화) + 지배 파장(정규화)"""
        nb = len(self.spec_bands) - 1
        if len(self._xbuf) < 16:
            return np.zeros(nb + 1, dtype=np.float32)
        x = np.array(self._xbuf); pth = np.array(self._pbuf)
        order = np.argsort(x); x, pth = x[order], pth[order]
        span = x[-1] - x[0]
        if span < 0.08:                              # 8cm 도 못 갔으면 스펙트럼 의미 없음 (멈춤)
            return np.zeros(nb + 1, dtype=np.float32)
        n = 64
        xg = np.linspace(x[0], x[-1], n)
        pg = np.interp(xg, x, pth); pg = pg - pg.mean()
        pg = pg * np.hanning(n)
        P = np.abs(np.fft.rfft(pg)) ** 2
        f = np.fft.rfftfreq(n, d=span / (n - 1))     # cycles / m
        lam = np.where(f > 0, 1.0 / np.maximum(f, 1e-9), np.inf)
        feats = np.zeros(nb + 1, dtype=np.float32)
        tot = P[1:].sum() + 1e-12
        frac = np.zeros(nb)
        for i in range(nb):
            lo, hi = self.spec_bands[i], self.spec_bands[i + 1]
            m = (lam >= lo) & (lam < hi)
            frac[i] = P[m].sum() / tot
            feats[i] = np.log10(frac[i] + 1e-6) / 6.0 + 1.0            # 대략 0~1
        # 파워 가중 중심 파장 (로그 축). 피치각 스펙트럼은 λ 자체가 아니라 접지 인계 조화파에
        # 봉우리가 서므로 "최대 봉우리"는 λ 를 틀리게 짚는다. 중심은 λ 와 단조 관계다.
        lc = np.log(np.sqrt(np.array(self.spec_bands[:-1]) * np.array(self.spec_bands[1:])))
        if frac.sum() > 1e-9:
            cen = (frac * lc).sum() / frac.sum()
            feats[nb] = (cen - lc[0]) / (lc[-1] - lc[0])
        return feats

    def _xAB(self):
        return float(self.d.xpos[self.rig.bid_A][0]), float(self.d.xpos[self.rig.bid_B][0])

    def _extra_features(self):
        f = []
        if self.stall_obs:
            t = self.d.time - self.t0
            f.append(min((t - self._t_last_prog) / 3.0, 1.0))
        if self.cstar_obs:
            f.extend(self._cstar_feat)
        return np.array(f, dtype=np.float32)

    def _update_cstar(self):
        """0.25 s 마다 λ̂ → C*(λ̂). 유효하지 않으면 [0, 0, conf]."""
        import spectral as SP
        lh, cf, span = SP.estimate_lambda(self._xbuf, self._pbuf)
        valid = (not np.isnan(lh)) and lh < SP.LAM_CEIL and cf >= 0.30
        if valid:
            cands, _ = SP.windows_for(self._cstar_tab, lh)
            Cs = cands[0]
            self._cstar_feat = [1.0, 2 * (Cs - self.cmin) / (self.cmax - self.cmin) - 1, min(cf, 1.0)]
        else:
            self._cstar_feat = [0.0, 0.0, min(cf, 1.0)]

    def _obs(self):
        o = np.concatenate(self._hist).astype(np.float32)
        if self.spec:
            o = np.concatenate([o, self._spec_features()])
        if self.n_extra:
            o = np.concatenate([o, self._extra_features()])
        return o

    # ---- gym API ----
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        C0 = self.C0_fixed if self.C0_fixed is not None \
            else float(self.np_random.uniform(self.cmin, self.cmax))
        self.m, self.d, self.rig = self._build(C0)
        m, d, rig = self.m, self.d, self.rig
        self.n_sub = int(round(self.ctrl_dt / m.opt.timestep))
        self._dt = m.opt.timestep

        D.set_target_C(d, rig, C0)
        while d.time < self.settle:
            mujoco.mj_step(m, d)

        self.t0 = d.time
        self.x0 = D.com_x(d, rig)
        self._prev_pitch = np.radians(D.pitch_deg(d, rig))
        self._prev_x = self.x0
        self._target = C0
        self._xbuf, self._pbuf = [], []
        self._t_last_prog, self._x_last_prog, self._stall_steps, self._nstep = 0.0, self.x0, 0, 0
        self._xAB_last_prog = self._xAB()                     # 정지 판정은 두 로버 각각의 위치로 (C 변화에 불변)
        self._xA0 = float(d.xpos[rig.bid_A][0])
        self._cstar_feat = [0.0, 0.0, 0.0]
        self._link_work, self._drive_work = 0.0, 0.0        # [J] 에피소드 누적
        self._stall_range = None                            # 정지 중 가 본 C 의 [최소, 최대]
        self._wheel_dofs = [int(m.jnt_dofadr[m.actuator_trnid[a_, 0]]) for a_ in rig.act_wheels]
        f = self._frame()
        self._hist = [f.copy() for _ in range(self.hist)]
        self._ep += 1
        self._C_log = []
        return self._obs(), {}

    def step(self, action):
        m, d, rig = self.m, self.d, self.rig
        a_raw = float(np.asarray(action).ravel()[0])
        a = float(np.clip(a_raw, -1.0, 1.0))
        sat = max(abs(a_raw) - 1.0, 0.0)                     # 경계 밖으로 나간 양
        new_target = self.cmin + (a + 1) * 0.5 * (self.cmax - self.cmin)
        dC_cm = abs(new_target - self._target) * 100
        self._target = new_target

        x_before = D.com_x(d, rig)
        D.drive(d, rig)
        for _ in range(self.n_sub):
            D.step_target_C(d, rig, new_target, self._dt, self.rate)
            mujoco.mj_step(m, d)
            # 에너지 회계: 링크 구동기 |F·Ċ| 와 바퀴 모터 Σ|τ·ω| (기하학으로 풀었다는 주장의 정량 근거)
            self._link_work += D.link_power(d, rig) * self._dt
            self._drive_work += float(np.sum(np.abs(d.actuator_force[rig.act_wheels] * m.actuator_gear[rig.act_wheels, 0] *
                                                     d.qvel[self._wheel_dofs]))) * self._dt   # 관절 토크 = gear × actuator_force

        x_after = D.com_x(d, rig)
        progress_cm = (x_before - x_after) * 100
        reward = progress_cm - self.dC_penalty * dC_cm
        if self.act_margin > 0:
            reward -= self.sat_pen * sat
        self._nstep += 1

        # 정지 추적: 마지막으로 '두 로버가 모두' 1 cm 전진한 시점.
        #   COM 으로 재면 C 를 2 cm 줄이는 것만으로 1 cm '진행'이 생겨 (한 로버가 끌려오므로) 정지 타이머가 풀린다. 그 유인을 없앤다.
        xA, xB = self._xAB()
        if (self._xAB_last_prog[0] - xA) * 100 > 1.0 and (self._xAB_last_prog[1] - xB) * 100 > 1.0:
            self._xAB_last_prog, self._t_last_prog = (xA, xB), d.time - self.t0
            self._x_last_prog = x_after
        stalled_s = (d.time - self.t0) - self._t_last_prog
        if self.stall_pen > 0 and stalled_s > 1.0:
            reward -= self.stall_pen
        # 정지 중 탐색 보너스: 정지가 시작된 뒤 '아직 가 보지 않은 C 값'에 닿은 만큼만 준다 (방향 무관).
        #   보너스 = bonus × (가 본 C 범위의 확장량 / 한 스텝 최대 이동량).  최대 속도로 새 값을 향해 쓸면 스텝당 bonus,
        #   왔다갔다(지터)하거나 한 자리에 머무르면 0.  전 범위를 다 쓸고 나면 더 줄 것이 없다 → 막다른 길이면 그대로 벌점만.
        C_now = D.get_C(d, rig)
        if stalled_s > 1.0:
            if self._stall_range is None:
                self._stall_range = [C_now, C_now]
                self._seek_prev = 0.0
            lo, hi = self._stall_range
            grow = max(lo - C_now, 0.0) + max(C_now - hi, 0.0)
            self._stall_range = [min(lo, C_now), max(hi, C_now)]
            if self.stall_move_bonus > 0:
                gain = grow
                if self.stall_bonus_mode == "seek":
                    lo2, hi2 = self._stall_range
                    cand = []
                    if lo2 > self.cmin + 0.002: cand.append(C_now - lo2)      # 아래쪽에 안 가 본 C 가 남음
                    if hi2 < self.cmax - 0.002: cand.append(hi2 - C_now)      # 위쪽에 안 가 본 C 가 남음
                    d_seek = min(cand) if cand else 0.0                       # 가장 가까운 '안 가 본 C' 까지의 거리
                    gain += (self._seek_prev - d_seek)                        # 줄어들면 +, 늘어나면 −  (퍼텐셜 기반)
                    self._seek_prev = d_seek
                reward += self.stall_move_bonus * float(np.clip(gain / (self.rate * self.ctrl_dt + 1e-9), -1.0, 1.0))
        else:
            self._stall_range = None

        self._hist.pop(0); self._hist.append(self._frame())
        self._C_log.append(D.get_C(d, rig))
        if self.spec or self.cstar_obs:
            self._xbuf.append(-x_after); self._pbuf.append(float(np.radians(D.pitch_deg(d, rig))))
            if len(self._xbuf) > max(self.spec_buf, 200 if self.cstar_obs else 0):
                self._xbuf.pop(0); self._pbuf.pop(0)
        if self.cstar_obs and self._nstep % 5 == 0 and (d.time - self.t0) >= 2.5:
            self._update_cstar()

        tilt = max(D.tilt_deg(d, "rover_A"), D.tilt_deg(d, "rover_B"))
        flipped = tilt > self.flip_deg
        off_edge = abs(x_after) > self.edge_m
        terminated = bool(flipped or off_edge)
        truncated = bool(d.time - self.t0 >= self.T_sim)
        if flipped:
            reward -= 10.0

        info = dict(dist_cm=(self.x0 - x_after) * 100, C_cm=D.get_C(d, rig) * 100,
                    target_cm=new_target * 100, tilt=tilt,
                    link_N=D.link_force(d, rig))
        if terminated or truncated:
            info["episode_dist_cm"] = (self.x0 - x_after) * 100
            info["C_mean_cm"] = float(np.mean(self._C_log)) * 100
            info["C_end_cm"] = D.get_C(d, rig) * 100
            info["dist_front_cm"] = (self._xA0 - float(d.xpos[rig.bid_A][0])) * 100   # 앞 로버(A) 기준. COM 거리 − (C_end−C0)/2
            info["C_std_cm"] = float(np.std(self._C_log)) * 100
            T_ep = max(d.time - self.t0, 1e-6)
            info["link_W"] = self._link_work / T_ep                 # 링크 구동기 평균 일률 [W]
            info["drive_W"] = self._drive_work / T_ep               # 바퀴 모터 평균 일률 [W]
            info["terrain"] = self.terrain_info
        return self._obs(), float(reward), terminated, truncated, info

    # ---- 편의: 정해진 C 정책을 같은 환경에서 돌린다 (베이스라인용) ----
    def rollout_fixed(self, C):
        """고정 C 로 한 에피소드. 주행 거리 [cm] 반환. reset 은 호출자가 한다."""
        a = 2 * (C - self.cmin) / (self.cmax - self.cmin) - 1
        self._target = C
        D.set_target_C(self.d, self.rig, C)
        done, info = False, {}
        while not done:
            _, _, term, trunc, info = self.step(np.array([a], dtype=np.float32))
            done = term or trunc
        return info["episode_dist_cm"]


if __name__ == "__main__":
    import time
    env = LunarLinkEnv(seeds=[7], C0=0.26)
    obs, _ = env.reset()
    print("obs", obs.shape, "act", env.action_space, "지형", env.terrain_info)
    t = time.time(); n = 0; done = False; R_tot = 0.0
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample() * 0 + 0.0)   # 중앙값 C
        R_tot += r; n += 1; done = term or trunc
    el = time.time() - t
    print(f"{n} steps in {el:.1f}s ({n/el:.0f} steps/s)  reward={R_tot:.1f}  "
          f"dist={info['episode_dist_cm']:.1f}cm  C_mean={info['C_mean_cm']:.1f}cm")
