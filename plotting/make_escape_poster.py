r"""포스터용 탈출 해부 2칸 그림 (|ΔC| 분포, 쓸기 횟수). analyze_escapes.py 가 만든 escape_events.csv 를 읽는다.

사용 예 (저장소 루트에서, analyze_escapes.py 를 --out figures\poster 로 돌린 뒤):
  python make_escape_poster.py figures\poster\escape_events.csv --mode 2d --out figures\poster\fig_escape_poster_2D.png
  python make_escape_poster.py figures\poster\escape_events.csv --mode 1d --out figures\poster\fig_escape_poster_1D.png
  --mode all 이면 1D+2D 합산.
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse
import numpy as np, pandas as pd
import matplotlib
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "malgun" in f.lower():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "font.size": 12.5,
                     "axes.unicode_minus": False, "savefig.dpi": 220})
ORANGE, BLUE, GREY, INK = "#8E44AD", "#2F6FB3", "#8A8F99", "#1A1F2B"

ap = argparse.ArgumentParser()
ap.add_argument("events", help="escape_events.csv")
ap.add_argument("--mode", default="2d", choices=["1d", "2d", "all"])
ap.add_argument("--lam0", type=float, default=25.0, help="학습 기준 파장 λ₀ [cm]")
ap.add_argument("--out", default="fig_escape_poster.png")
a = ap.parse_args()

ev = pd.read_csv(a.events)
if a.mode != "all" and "mode" in ev.columns:
    ev = ev[ev["mode"].astype(str).str.lower() == a.mode]
q = a.lam0 / 4
pol_all = ev[ev.run == "적응 정책"]
pol = pol_all[pol_all.escaped]
n_all, n_esc = len(pol_all), len(pol)
tag = {"1d": "1D", "2d": "2D", "all": "1D+2D"}[a.mode]

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.32))
ax[0].hist(pol.absdC, bins=np.arange(0, 23, 1.0), color=BLUE, alpha=0.9, edgecolor="white")
ax[0].axvline(q, color=ORANGE, lw=3, label=f"λ₀/4 = {q:.2f} cm")
ax[0].axvline(2 * q, color=GREY, lw=1.6, ls="--", label=f"λ₀/2 = {2*q:.1f} cm")
ax[0].axvline(pol.absdC.median(), color=INK, lw=1.6, ls=":", label=f"중앙값 {pol.absdC.median():.1f} cm")
ax[0].set_xlabel("탈출까지 링크 이동 |ΔC| [cm]"); ax[0].set_ylabel("정지 사건 수")
ax[0].legend(fontsize=10.5, frameon=False)
ax[0].set_title(f"(a) 얼마나 움직여 벗어났나 (탈출 {n_esc}/{n_all}건)", fontsize=11.5, loc="left")
legs = pol.legs.clip(upper=3)
cnt = legs.value_counts().reindex([1, 2, 3], fill_value=0)
ax[1].bar(["1회\n(한 방향)", "2회", "3회 이상"], cnt.values, color=[BLUE, BLUE, BLUE], width=0.65)
for i, v in enumerate(cnt.values):
    ax[1].text(i, v, f"{100*v/max(1,len(pol)):.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax[1].set_ylim(0, cnt.max() * 1.18); ax[1].set_ylabel("정지 사건 수")
ax[1].set_title(f"(b) 몇 번 쓸었나 ({tag} 60 s)", fontsize=11.5, loc="left")
for x in ax:
    x.grid(alpha=0.3); x.set_axisbelow(True)
fig.savefig(a.out, facecolor="white", bbox_inches="tight")
print("saved", a.out, "| 탈출", n_esc, "/", n_all, "| |ΔC| 평균", round(pol.absdC.mean(), 2), "중앙값", round(pol.absdC.median(), 2), "| 쓸기 1/2/3+:", cnt.to_dict())
