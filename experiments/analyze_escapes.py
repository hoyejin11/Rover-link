"""
정지(stall) 사건 해부: 롤아웃 CSV(log_rollouts.py 출력)에서 정지 사건을 찾아
  (1) 탈출까지 링크 길이가 얼마나 움직였나 (|ΔC|, λ0/4 와 비교)
  (2) 몇 번 방향을 바꿔 쓸었나 (쓸기 횟수)
  (3) 정지 사건 수 / 탈출 수 / 미해결 수 → 탈출률
을 계산하고 그림 두 장과 표(CSV)를 만든다.

    python analyze_escapes.py --policy results/rollout_1d.csv results/rollout_2d.csv \
                              --fixed  results/rollout_fixed_1d.csv results/rollout_fixed_2d.csv \
                              --lam0 25 --out figures/poster
  --fixed 는 없어도 된다(정책만 분석). 고정 C 롤아웃은 log_rollouts.py 에서 model 대신 상수 행동을 주면 된다.

정의 (원고와 맞출 것):
  정지 사건  : stall_time > 0 인 연속 구간 중 최대 stall_time 이 1.0 s 이상인 것 (보상 벌점 문턱과 동일)
  탈출       : 구간이 에피소드 끝 전에 끝나고, 끝난 뒤 3 s 안에 x_pair 가 2 cm 이상 전진
  미해결     : 구간이 에피소드 끝까지 이어짐
  C_onset    : 구간 시작 시점의 실제 링크 길이,  C_escape: 구간 끝 시점의 실제 링크 길이
  |ΔC_net|   : |C_escape − C_onset|,   경로 길이: 구간 내 Σ|ΔC_actual|
  쓸기 횟수  : 구간 내 실제 C 가 1 cm 이상 되돌아온 횟수 + 1 (1 cm 이상 움직였다면), 거의 안 움직였으면 0
               (목표 C 가 아니라 실제 C 로 센다. 목표 C 는 포화 출력으로 18↔44 를 튀어 잡음이 많다)
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if any(k in f for k in ("NotoSansCJK", "Malgun", "malgun", "Nanum")):
        font_manager.fontManager.addfont(f)
_names = {f.name for f in font_manager.fontManager.ttflist}
KF = next((n for n in ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"] if n in _names), "DejaVu Sans")
plt.rcParams.update({"font.family": [KF, "DejaVu Sans"], "font.size": 11, "axes.unicode_minus": False, "savefig.dpi": 220})
ORANGE, BLUE, GREY, INK = "#8E44AD", "#2F6FB3", "#8A8F99", "#1A1F2B"

STALL_MIN = 1.0      # s
ESC_ADV = 2.0        # cm
ESC_WIN = 3.0        # s


HYST = 1.0           # cm, 쓸기 방향 전환으로 인정하는 최소 되돌림


def count_legs(c):
    """실제 C 시계열에서 쓸기 횟수: 1 cm 이상 되돌아올 때만 방향 전환으로 센다 (잡음 무시)."""
    if len(c) < 2 or np.ptp(c) < HYST:
        return 0
    legs, direction, ext = 1, 0, c[0]
    for v in c[1:]:
        if direction == 0:
            if abs(v - ext) >= HYST:
                direction = np.sign(v - ext); ext = v
        elif (v - ext) * direction > 0:
            ext = v                                   # 같은 방향으로 계속 진행
        elif abs(v - ext) >= HYST:
            legs += 1; direction = -direction; ext = v   # 되돌림이 문턱을 넘음 → 새 쓸기
    return legs


def stall_events(g):
    """한 에피소드(DataFrame, 시간순)에서 정지 사건 목록."""
    g = g.reset_index(drop=True)
    t = g["t"].to_numpy(); st = g["stall_time"].to_numpy()
    xp = g["x_pair"].to_numpy(); ct = g["C_target"].to_numpy(); ca = g["C_actual"].to_numpy()
    on = st > 0
    events = []
    i = 0; n = len(g)
    while i < n:
        if not on[i]:
            i += 1; continue
        j = i
        while j + 1 < n and on[j + 1]:
            j += 1
        if st[i:j + 1].max() >= STALL_MIN:
            ended = j < n - 1
            if ended:
                k = np.searchsorted(t, t[j] + ESC_WIN, side="right")
                escaped = (xp[j:k].max() - xp[j]) >= ESC_ADV if k > j else False
            else:
                escaped = False
            legs = count_legs(ca[i:j + 1])            # 실제 C 기준 (목표 C 는 포화 출력으로 튀어 잡음이 많음)
            events.append(dict(
                mode=g["mode"].iloc[0], seed=int(g["seed"].iloc[0]),
                t_on=t[i], t_off=t[j], dur=t[j] - t[i],
                C_onset=ca[i], C_escape=ca[j], dC_net=ca[j] - ca[i], absdC=abs(ca[j] - ca[i]),
                path=float(np.abs(np.diff(ca[i:j + 1])).sum()),
                legs=legs, escaped=bool(escaped), unresolved=not ended,
            ))
        i = j + 1
    return events


def collect(files, label):
    rows = []
    for fp in files:
        df = pd.read_csv(fp)
        for (_, _), g in df.groupby(["mode", "seed"], sort=False):
            rows += stall_events(g.sort_values("t"))
    out = pd.DataFrame(rows)
    out["run"] = label
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--fixed", nargs="*", default=[])
    ap.add_argument("--lam0", type=float, default=25.0)
    ap.add_argument("--out", default="figures/poster")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q = a.lam0 / 4

    ev = collect(a.policy, "적응 정책")
    if a.fixed:
        ev = pd.concat([ev, collect(a.fixed, "고정 C")], ignore_index=True)

    # ── 표 ──
    rows = []
    for (run, mode), g in ev.groupby(["run", "mode"]):
        esc = g[g.escaped]
        rows.append(dict(run=run, mode=mode, n_stall=len(g), n_escaped=int(g.escaped.sum()),
                         n_unresolved=int(g.unresolved.sum()), escape_rate=100 * g.escaped.mean(),
                         absdC_mean=esc.absdC.mean(), absdC_median=esc.absdC.median(),
                         frac_within_quarter=100 * ((esc.absdC - q).abs() <= 2.0).mean(),
                         legs_mean=esc.legs.mean(), legs_1=100 * (esc.legs == 1).mean(),
                         legs_2=100 * (esc.legs == 2).mean(), legs_3p=100 * (esc.legs >= 3).mean(),
                         dur_median=esc.dur.median()))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.out, "escape_summary.csv"), index=False)
    ev.to_csv(os.path.join(a.out, "escape_events.csv"), index=False)
    print(tab.round(2).to_string(index=False))

    # ── 그림 1: 탈출 해부 (3칸) ──
    pol = ev[(ev.run == "적응 정책") & ev.escaped]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    ax[0].hist(pol.absdC, bins=np.arange(0, 27, 1.0), color=BLUE, alpha=0.85, edgecolor="white")
    ax[0].axvline(q, color=ORANGE, lw=2.5, label=f"λ₀/4 = {q:.2f} cm")
    ax[0].axvline(2 * q, color=GREY, lw=1.5, ls="--", label=f"λ₀/2 = {2*q:.1f} cm")
    ax[0].axvline(pol.absdC.mean(), color=INK, lw=1.5, ls=":", label=f"평균 {pol.absdC.mean():.1f} cm")
    ax[0].set_xlabel("탈출까지 링크 길이 변화 |ΔC| [cm]"); ax[0].set_ylabel("정지 사건 수"); ax[0].legend(fontsize=9)
    ax[0].set_title("(a) 얼마나 움직여 벗어났나")
    legs = pol.legs.clip(upper=4)
    cnt = legs.value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
    ax[1].bar(["0\n안 움직임", "1\n한 방향", "2", "3", "4+"], cnt.values, color=[GREY, BLUE, BLUE, BLUE, BLUE])
    for i, v in enumerate(cnt.values):
        ax[1].text(i, v, f"{100*v/max(1,len(pol)):.0f}%", ha="center", va="bottom", fontsize=9)
    ax[1].set_xlabel("탈출까지 쓸기 횟수 (방향 전환 + 1)"); ax[1].set_ylabel("정지 사건 수")
    ax[1].set_title("(b) 몇 번 쓸었나")
    runs = tab.pivot(index="mode", columns="run", values="escape_rate")
    xs = np.arange(len(runs.index)); wdt = 0.36
    for k, (run, col) in enumerate([("고정 C", GREY), ("적응 정책", ORANGE)]):
        if run in runs.columns:
            vals = runs[run].to_numpy()
            ax[2].bar(xs + (k - 0.5) * wdt, vals, wdt, color=col, label=run)
            for x, v in zip(xs, vals):
                ax[2].text(x + (k - 0.5) * wdt, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=10)
    ax[2].set_xticks(xs); ax[2].set_xticklabels([m.upper() + " 지형" for m in runs.index]); ax[2].set_ylim(0, 110)
    ax[2].set_ylabel("탈출률 [%]"); ax[2].set_title("(c) 정지 사건 중 탈출한 비율"); ax[2].legend(fontsize=9)
    for x in ax:
        x.grid(alpha=0.3); x.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_escape_anatomy.png"), facecolor="white")

    # ── 그림 2: 예시 궤적 (가장 긴 탈출 사건) ──
    if len(pol):
        e = pol.sort_values("dur").iloc[-1]
        src = None
        for fp in a.policy:
            df = pd.read_csv(fp)
            g = df[(df["mode"] == e["mode"]) & (df["seed"] == e["seed"])].sort_values("t")
            if len(g):
                src = g; break
        if src is not None:
            t0, t1 = max(0, e.t_on - 3), min(src.t.max(), e.t_off + 4)
            g = src[(src.t >= t0) & (src.t <= t1)]
            fig, ax1 = plt.subplots(figsize=(8.5, 4.0))
            ax1.plot(g.t, g.x_pair - g.x_pair.iloc[0], color=INK, lw=2, label="쌍의 전진 위치 [cm]")
            ax1.set_xlabel("시간 [s]"); ax1.set_ylabel("전진 [cm]")
            ax1.axvspan(e.t_on, e.t_off, color=ORANGE, alpha=0.12, label="정지 구간")
            ax2 = ax1.twinx()
            ax2.plot(g.t, g.C_target, color=BLUE, lw=1.2, ls="--", label="목표 C")
            ax2.plot(g.t, g.C_actual, color=BLUE, lw=2.2, label="실제 C")
            ax2.set_ylabel("링크 길이 C [cm]", color=BLUE)
            ax2.annotate(f"|ΔC| = {e.absdC:.1f} cm ≈ {e.absdC/q:.1f} × λ₀/4\n쓸기 {int(e.legs)}회, {e.dur:.1f} s",
                         xy=(e.t_off, e.C_escape), xytext=(e.t_off + 0.3, e.C_escape + 3), fontsize=9,
                         arrowprops=dict(arrowstyle="->", color=INK))
            h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            fig.legend(h1 + h2, l1 + l2, fontsize=9, loc="lower center", ncol=4, frameon=False)
            ax1.set_title(f"정지 → 탈출 예시 ({e['mode'].upper()} seed {e.seed})")
            ax1.grid(alpha=0.3)
            fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(a.out, "fig_escape_example.png"), facecolor="white")
    print("saved to", a.out)


if __name__ == "__main__":
    main()
