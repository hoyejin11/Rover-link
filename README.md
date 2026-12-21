# Rover-link

**가변 링크로 연결된 소형 로봇의 월면 탐사: IMU 스펙트럼 지각과 강화학습 기반 적응**
*Small Robots Connected by a Variable-Length Link for Lunar Surface Exploration: IMU Spectral Perception and Reinforcement Learning-Based Adaptation*

호예진 (건국대학교 물리학과)

두 소형 로버를 강체 링크로 잇고 링크 길이 C를 주행 중 바꾸어, 구동 토크를 키우지 않고 기하만으로 험지 통과성을 높이는 연구의 MuJoCo 시뮬레이션, 강화학습, 분석 코드입니다. 2026년 공군사관학교·KAIST 미래 항공우주 학술대회(우주 분과)에 발표 원고로 제출되었습니다.

## 핵심 결과

- 네 축 강체 받침 모형은 사인 지형에서 정지 길이가 C/λ = n/2(λ/2 간격)에 선다고 예측하며, 고정 C 전수 탐색 462회에서 확인되었다. 점질량 모형의 예측(C/λ = 1/2 + n에서 통과)은 위치를 틀린다.
- 무차원 토크 Π = 8τ/(Mgr)를 고정하면 지구·화성·달 중력에서 통과·정지 판정이 15/15 일치한다.
- IMU 피치를 거리 축에서 푸리에 변환해 λ를 읽고 C를 고르는 추정기는 단일 사인에서는 작동하지만, 여러 파장이 겹친 FBM 지형에서는 실패한다.
- 같은 IMU 정보로 C를 고르는 PPO 정책은 처음 보는 1D·2D 지형 각 50개에서 최선의 고정 길이를 54 cm, 59 cm 앞서고, 정지의 96%를 스스로 벗어난다.
- 탈출이 통하는 근거는 C/λ 법칙이다. 정지 길이가 λ/2 간격이므로 C를 약 λ/4 바꾸면 통과 대역에 닿고, 실측 탈출 거리(6.4 cm)는 최장 파장의 1/4과 맞는다.

## 환경

```
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

렌더링이 들어간 스크립트(`plotting/make_sim_figs.py`, `plotting/make_flow_figs.py`, `plotting/make_split_figs.py`, `view_policy.py`)는 리눅스에서 `MUJOCO_GL=egl`, 윈도우·맥에서 `glfw`를 자동으로 고릅니다.

## 파일 구성

| 구분 | 파일 | 논문 |
|---|---|---|
| 로버·지형 모델 | `rover_model.py`, `rover_dyn.py`, `terrain_random.py`, `terrain_random_sine.py` | 3.1, 3.2 |
| 강화학습 환경 | `lunar_env.py` | 3.3 |
| 로버 한 대 시뮬레이터 | `single_sim.py` | 4.6 |
| 이론 계산 (numpy) | `barrier.py` | 2.1, 2.2 |
| 고정 C 전수 탐색, 중력 비교 | `experiments/rover_sweep.py`, `experiments/verify_fixed.py` | 4.1 |
| 스펙트럼과 파장 추정기, 응답 곡선 | `spectral.py`, `experiments/imu_spectrum.py`, `experiments/estimator.py`, `experiments/response_curve.py` | 4.2 |
| PPO 학습, 모방 초기화 | `train_ppo.py`, `bc_warmstart.py` | 3.3 |
| 평가 (기준선·oracle 포함) | `eval_policy.py`, `unstick.py` | 4.3 |
| 장벽 지도 분석 | `experiments/fbm_potential.py` | 4.4 |
| 정지 진단 | `experiments/stall_oracle.py` | 4.5 |
| 로버 한 대 비교, 옆 이탈 | `experiments/single_rover.py`, `pair_lateral.py` | 4.6 |
| 그림 | `plotting/make_paper_figs.py`, `plotting/make_sim_figs.py`, `plotting/make_flow_figs.py`, `plotting/make_split_figs.py`, `make_pointmass_fig.py`, `plotting/make_table_figs.py`, `experiments/sim_traces.py` | 그림 1~9, 표 3~4 |
| 시각화 | `view_policy.py` | |
| 학습된 정책 | `models/ppo_stall4_best.zip` (최종), `models/ppo_spec_best.zip` (3차) | |
| 결과 CSV | `results/` | |

## 재현 순서

```
# 1. 사인 지형 고정 C 전수 탐색과 중력 비교 (4.1)
python experiments/rover_sweep.py
python experiments/rover_sweep.py --g 3.72
python experiments/rover_sweep.py --g 1.62

# 2. 파장 추정기 (4.2)
python experiments/estimator.py --sine
python experiments/estimator.py --fbm

# 3. 학습 (3.3; 단계별 명령은 train_ppo.py 머리말 참고)
python train_ppo.py --steps 2000000 --mix 0.3 --ent 0.005 --spec --tag spec
python bc_warmstart.py models/ppo_stall2_best.zip --out models/ppo_stall2_bc.zip
python train_ppo.py --resume models/ppo_stall2_bc.zip --steps 600000 --mix 0.3 --ent 0.01 --spec --stall_pen 0.3 --stall_move_bonus 0.3 --stall_obs --act_margin 2.0 --T 25 --tag stall4

# 4. 평가 (4.3)
python eval_policy.py models/ppo_stall4_best.zip --C0 32 --seeds 7000:7050
python eval_policy.py models/ppo_stall4_best.zip --C0 32 --seeds 3000:3050 --terrain fbm2d

# 5. 정지 진단 (4.5), 로버 한 대 비교 (4.6)
python experiments/stall_oracle.py models/ppo_stall4_best.zip --seeds 3000:3050 --T 60
python experiments/single_rover.py --terrain fbm2d --seeds 3000:3050 --C0 32 --T 60 --steer 3
python pair_lateral.py --seeds 3000:3050 --T 60

# 6. 그림
python plotting/make_paper_figs.py
python experiments/sim_traces.py --seeds 3016,3000 --T 60
python plotting/make_sim_figs.py
python plotting/make_flow_figs.py
python plotting/make_split_figs.py
python make_pointmass_fig.py
python plotting/make_table_figs.py
```

지형 seed는 학습 0~999, 모델 선택 2000~2019, 학습 설정 비교 2000~2049, 시험 1D 7000~7049, 2D 3000~3049, 마찰 비교 7000~7024입니다.

## 한계

시뮬레이션 전용(실기 검증 없음), 강체 지형(침하·슬립 없음), 정토크 모터, 잡음 없는 IMU, 학습 설정별 학습 1회. 실물 검증은 진행 중입니다. 자세한 내용은 논문 6절을 보세요.

## AI 사용

코드 작성, 일부 평가 실행과 그림 생성에 생성형 AI(Claude, Gemini)를 보조적으로 사용했습니다. 연구 설계와 결과 해석은 저자가 했고, 모든 수치는 저자가 코드와 결과 파일로 확인했습니다.
