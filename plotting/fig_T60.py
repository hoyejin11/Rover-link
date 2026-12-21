"""60초 롤아웃 시각화: 적응 정책 vs 최선 고정 C.

사용 예 (PowerShell, 저장소 루트에서):
  python scripts\fig_T60.py --policy results\rollout_1d_T60.csv --fixed results\rollout_fixed_1d_T60.csv --label 1D --out results\fig_T60_1D.png
  python scripts\fig_T60.py --policy results\rollout_2d_T60.csv --fixed results\rollout_fixed_2d_T60.csv --label 2D --out results\fig_T60_2D.png

입력: scripts/log_rollouts.py 출력 CSV (mode, seed, t, xA, xB, x_pair, C_target, C_actual, stall_time, pitch, link_force).
코스 끝에 먼저 닿은 에피소드는 60초 전에 끝나므로, 그 뒤 시간은 마지막 거리로 채워서 그린다.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse
import numpy as np
import pandas as pd
import matplotlib
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "malgun" in f.lower():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "savefig.dpi": 200})
ORANGE, GREY, BLUE, INK, LIGHT = "#8E44AD", "#8A8F99", "#2F6FB3", "#1A1F2B", "#E8D5F0"

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True, help="적응 정책 롤아웃 CSV")
ap.add_argument("--fixed", required=True, help="고정 C 롤아웃 CSV")
ap.add_argument("--label", default="", help="그림 제목용 (1D / 2D)")
ap.add_argument("--T", type=float, default=60.0)
ap.add_argument("--stall-sec", type=float, default=1.0, help="이 시간 넘게 멈추면 '정지'로 셈")
ap.add_argument("--example-seed", type=int, default=None, help="(d)에 그릴 지형 seed. 없으면 정지 시간이 가장 긴 seed")
ap.add_argument("--out", required=True)
a = ap.parse_args()

pol, fix = pd.read_csv(a.policy), pd.read_csv(a.fixed)
tgrid = np.round(np.arange(0.05, a.T + 1e-9, 0.05), 2)


def on_grid(df, col, fill_last=True, default=np.nan):
    """seed별 시계열을 공통 시간축으로. 에피소드가 먼저 끝나면 마지막 값(또는 default)으로 채움."""
    out = {}
    for s, g in df.groupby("seed"):
        g = g.drop_duplicates("t").set_index("t")[col].reindex(tgrid)
        g = g.ffill() if fill_last else g.fillna(default)
        out[s] = g.values
    return pd.DataFrame(out, index=tgrid)


X_pol, X_fix = on_grid(pol, "x_pair"), on_grid(fix, "x_pair")
S_pol = on_grid(pol, "stall_time", fill_last=False, default=0.0) > a.stall_sec
S_fix = on_grid(fix, "stall_time", fill_last=False, default=0.0) > a.stall_sec
fin_pol, fin_fix = X_pol.iloc[-1], X_fix.iloc[-1]
reach_pol = int((pol.groupby("seed").t.max() < a.T - 0.1).sum())   # 60초 전에 끝남 = 코스 끝 도달
reach_fix = int((fix.groupby("seed").t.max() < a.T - 0.1).sum())
stuck_fix = int((S_fix.iloc[-1]).sum())   # 60초 시점에도 정지 중
stuck_pol = int((S_pol.iloc[-1]).sum())
Cfix = fix.C_target.mode().iloc[0]

fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
fig.subplots_adjust(hspace=0.42, wspace=0.28, top=0.9)
fig.suptitle(f"{a.label} 시험 지형 {X_pol.shape[1]}개 · 60초 주행 · 적응 정책 vs 고정 C = {Cfix:.0f} cm", fontsize=13, fontweight="bold", x=0.02, ha="left")

# (a) 거리-시간
A = ax[0, 0]
A.plot(tgrid, X_fix.values, color=GREY, lw=0.5, alpha=0.35)
A.plot(tgrid, X_pol.values, color=ORANGE, lw=0.5, alpha=0.35)
A.plot(tgrid, X_fix.mean(axis=1), color=GREY, lw=3, label=f"고정 C 평균 (최종 {fin_fix.mean():.0f} cm)")
A.plot(tgrid, X_pol.mean(axis=1), color=ORANGE, lw=3, label=f"적응 정책 평균 (최종 {fin_pol.mean():.0f} cm)")
A.set_xlabel("시간 [s]"); A.set_ylabel("주행 거리 [cm]")
A.set_title("(a) 시간에 따른 주행 거리 (가는 선 = 지형 하나씩)", loc="left", fontsize=11.5)
A.legend(fontsize=9.5, loc="upper left", frameon=False); A.grid(alpha=0.3)

# (b) 지형별 최종 거리
B = ax[0, 1]
order = np.argsort(fin_fix.values)
x = np.arange(len(order))
B.vlines(x, fin_fix.values[order], fin_pol.values[order], color=LIGHT, lw=2.5, zorder=1)
B.scatter(x, fin_fix.values[order], color=GREY, s=22, zorder=3, label=f"고정 C (코스 끝 도달 {reach_fix}/{len(order)})")
B.scatter(x, fin_pol.values[order], color=ORANGE, marker="D", s=24, zorder=4, label=f"적응 정책 (코스 끝 도달 {reach_pol}/{len(order)})")
win = int((fin_pol > fin_fix).sum())
B.set_xlabel("시험 지형 (고정 C 거리 순)"); B.set_ylabel("60초 주행 거리 [cm]"); B.set_xticks([])
B.set_title(f"(b) 지형별 최종 거리 · 정책 > 고정 {win}/{len(order)}", loc="left", fontsize=11.5)
B.legend(fontsize=9.5, loc="center left", frameon=True, framealpha=0.95, edgecolor="none"); B.grid(alpha=0.3)

# (c) 정지 중인 지형 비율
Cx = ax[1, 0]
Cx.plot(tgrid, 100 * S_fix.mean(axis=1), color=GREY, lw=2.5, label=f"고정 C (60초 시점 {stuck_fix}개 정지 중)")
Cx.plot(tgrid, 100 * S_pol.mean(axis=1), color=ORANGE, lw=2.5, label=f"적응 정책 (60초 시점 {stuck_pol}개 정지 중)")
Cx.set_xlabel("시간 [s]"); Cx.set_ylabel(f"{a.stall_sec:.0f}초 넘게 멈춘 지형 비율 [%]"); Cx.set_ylim(0, 100)
Cx.set_title("(c) 그 순간 정지해 있는 지형의 비율", loc="left", fontsize=11.5)
Cx.legend(fontsize=9.5, loc="upper left", frameon=False); Cx.grid(alpha=0.3)

# (d) 예시 지형: 거리와 링크 길이
D = ax[1, 1]
if a.example_seed is not None:
    seed = a.example_seed
else:  # 코스 끝(또는 중앙값 이상)까지 간 지형 중 정지 시간이 가장 길었던 것: 여러 번 걸렸다가 결국 빠져나온 예
    ok = fin_pol[fin_pol >= fin_pol.median()].index
    seed = int(S_pol[ok].sum().idxmax())
g = pol[pol.seed == seed].drop_duplicates("t")
gf = fix[fix.seed == seed].drop_duplicates("t")
st = (g.stall_time > a.stall_sec).values
D.fill_between(g.t, 0, 1, where=st, transform=D.get_xaxis_transform(), color=LIGHT, alpha=0.9, lw=0, label="정책 정지 구간")
D.plot(gf.t, gf.x_pair, color=GREY, lw=2, label="고정 C 거리")
D.plot(g.t, g.x_pair, color=ORANGE, lw=2.2, label="정책 거리")
D.set_xlabel("시간 [s]"); D.set_ylabel("주행 거리 [cm]"); D.grid(alpha=0.3)
D2 = D.twinx()
D2.plot(g.t, g.C_actual, color=BLUE, lw=1.4, label="정책 링크 길이 C")
D2.set_ylabel("링크 길이 C [cm]", color=BLUE); D2.set_ylim(15, 47); D2.tick_params(axis="y", colors=BLUE)
h1, l1 = D.get_legend_handles_labels(); h2, l2 = D2.get_legend_handles_labels()
D.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper left", frameon=True, framealpha=0.95, edgecolor="none")
n_st = int(((st[1:] != st[:-1]) & st[1:]).sum() + st[0])
D.set_title(f"(d) 예시 지형 seed {seed}: {n_st}번 걸렸다가 C를 바꿔 빠져나옴 (최종 {g.x_pair.iloc[-1]:.0f} cm)", loc="left", fontsize=11.5)

fig.savefig(a.out, facecolor="white", bbox_inches="tight")
print(f"saved {a.out}")
print(f"최종 거리 평균  정책 {fin_pol.mean():.1f} cm / 고정 {fin_fix.mean():.1f} cm  (차이 {fin_pol.mean() - fin_fix.mean():+.1f})")
print(f"정책 > 고정  {win}/{len(order)} 지형")
print(f"코스 끝 도달  정책 {reach_pol} / 고정 {reach_fix}")
print(f"60초 시점 정지 중  정책 {stuck_pol} / 고정 {stuck_fix}")
print(f"정지 상태로 보낸 시간 비율  정책 {100 * S_pol.values.mean():.1f}% / 고정 {100 * S_fix.values.mean():.1f}%")
print(f"(d) 예시 seed {seed}")
