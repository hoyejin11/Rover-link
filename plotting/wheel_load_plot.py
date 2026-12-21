r"""wheel_load.py 가 남긴 CSV 로 그림만 다시 그린다 (시뮬레이션 다시 안 돎).
    python wheel_load_plot.py results\wheel_load\wheel_load_1d.csv --out figures\poster\fig_wheel_load_1d.png
    python wheel_load_plot.py results\wheel_load\wheel_load_2d.csv --out figures\poster\fig_wheel_load_2d.png
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, numpy as np, pandas as pd
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

STALL, DRIVE = "#C0392B", "#8A8F99"          # 정지 중 / 주행 중 색

for fp in font_manager.findSystemFonts():
    if "malgun" in fp.lower() or "NotoSansCJK" in fp:
        font_manager.fontManager.addfont(fp)
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "savefig.dpi": 200})

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--stall-sec", type=float, default=1.0); ap.add_argument("--out", required=True)
a = ap.parse_args()
df = pd.read_csv(a.csv)
mode = "2D" if "2d" in a.csv.lower() else "1D"
stall, drive = df.stall_time >= a.stall_sec, df.stall_time == 0

traj = []
for seed, g in df.groupby("seed"):
    g = g.reset_index(drop=True)
    on = (g.stall_time >= a.stall_sec).to_numpy()
    for i in np.nonzero(on & ~np.r_[False, on[:-1]])[0]:
        t_on = g.t[i] - a.stall_sec
        seg = g[(g.t >= t_on - 3) & (g.t <= t_on + 2)]
        traj.append(pd.Series(seg.n_loaded.to_numpy(), index=np.round(seg.t.to_numpy() - t_on, 2)))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bins = np.arange(-0.5, 9.5, 1)
ax[0].hist(df[drive].n_loaded, bins=bins, density=True, alpha=0.55, color=DRIVE, label=f"주행 중 (평균 {df[drive].n_loaded.mean():.1f})")
ax[0].hist(df[stall].n_loaded, bins=bins, density=True, alpha=0.75, color=STALL, label=f"정지 중 (평균 {df[stall].n_loaded.mean():.1f})")
ax[0].axvline(4, color="#1A1F2B", ls=":", lw=1.2)
ax[0].set_xlabel("하중을 받는 바퀴 수 n (8개 중)"); ax[0].set_ylabel("시간 비율"); ax[0].set_xticks(range(9))
ax[0].legend(frameon=False, fontsize=9.5); ax[0].set_title(f"(a) {mode} 시험 지형: 정지 중 vs 주행 중", loc="left", fontsize=11)
if traj:
    T_ = pd.concat(traj, axis=1).groupby(level=0).mean().mean(axis=1)
    ax[1].plot(T_.index, T_.values, color=STALL, lw=2.2)
    ax[1].axvline(0, color="#1A1F2B", ls=":", lw=1.2); ax[1].axhline(4, color=DRIVE, ls="--", lw=1)
    ax[1].set_xlabel("전진이 멈춘 시각 기준 [s]"); ax[1].set_ylabel("n 평균"); ax[1].set_ylim(0, 8.5)
    ax[1].set_title(f"(b) 걸리기 직전·직후 ({len(traj)}건 평균)", loc="left", fontsize=11)
for x in ax:
    x.grid(alpha=0.3); x.set_axisbelow(True)
fig.tight_layout(); fig.savefig(a.out, facecolor="white"); print("saved", a.out)
