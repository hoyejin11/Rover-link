"""
지형(seed)별 결과 그림 + 표: 최선 고정 C / 오라클 / 적응 정책을 시험 지형 50개 모두에 대해 보여 준다.
eval_policy.py 가 남긴 두 파일을 그대로 읽는다.

    python fig_per_seed.py --eval results\\eval_ppo_stall4_best_fbm_7000-7050.csv   --baseline results\\baseline_fbm_rms22_7000-7050.csv   --label 1D --out figures\\poster
    python fig_per_seed.py --eval results\\eval_ppo_stall4_best_fbm2d_3000-3050.csv --baseline results\\baseline_fbm2d_rms22_3000-3050.csv --label 2D --out figures\\poster

  --eval     : seed, random, best_fixed, oracle, rl, rl_C_mean, rl_C_std   (필수)
  --baseline : seed, C18 … C44, random  (있으면 오라클이 고른 C 와 최선 고정 C 값도 표시)

정의
  최선 고정 C : seed 평균 주행 거리가 가장 큰 C 하나 (모든 seed 에 같은 C)
  오라클      : seed 마다 14개 C 중 최대 (지형별 최선 고정 C)
  오라클 이득 회수율(격자 회수율) = (정책 − 최선 고정) / (오라클 − 최선 고정) × 100
     · 집계판: 평균끼리 계산 (원고의 86%)
     · seed별: 분모(오라클 − 최선 고정)가 5 cm 미만이면 불안정하므로 제외하고 중앙값으로 요약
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
ORANGE, BLUE, GREY, LIGHT, INK = "#8E44AD", "#2F6FB3", "#8A8F99", "#9DB7D8", "#1A1F2B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--label", default="1D")
    ap.add_argument("--out", default="figures/poster")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ev = pd.read_csv(a.eval).set_index("seed")
    df = pd.DataFrame({"fixed": ev["best_fixed"], "oracle": ev["oracle"], "policy": ev["rl"]})
    C_best_txt = ""
    if a.baseline:
        b = pd.read_csv(a.baseline).set_index("seed")
        ccols = [c for c in b.columns if c.startswith("C") and c[1:].isdigit()]
        wide = b[ccols].astype(float)
        C_best = wide.mean(axis=0).idxmax()
        df["oracle_C"] = wide.idxmax(axis=1).str[1:].astype(float)
        C_best_txt = f" = {C_best[1:]} cm"
    df["gain_policy"] = df.policy - df.fixed
    df["gain_oracle"] = df.oracle - df.fixed
    df["margin_vs_oracle"] = df.policy - df.oracle
    ok = df.gain_oracle >= 5.0
    df["recovery_pct"] = np.where(ok, 100 * df.gain_policy / df.gain_oracle, np.nan)
    df.to_csv(os.path.join(a.out, f"per_seed_{a.label}.csv"))

    agg_rec = 100 * (df.policy.mean() - df.fixed.mean()) / (df.oracle.mean() - df.fixed.mean())
    summ = dict(
        label=a.label, n_seed=len(df), best_fixed_C=C_best_txt.strip(" =") or "n/a",
        mean_fixed=df.fixed.mean(), mean_oracle=df.oracle.mean(), mean_policy=df.policy.mean(),
        policy_minus_fixed=df.policy.mean() - df.fixed.mean(), policy_minus_oracle=df.policy.mean() - df.oracle.mean(),
        win_vs_fixed=int((df.policy > df.fixed).sum()), win_vs_oracle=int((df.policy > df.oracle).sum()),
        recovery_aggregate_pct=agg_rec, recovery_seed_median_pct=df.recovery_pct.median(),
        recovery_seed_n_valid=int(ok.sum()),
    )
    pd.DataFrame([summ]).to_csv(os.path.join(a.out, f"summary_{a.label}.csv"), index=False)
    print("\n".join(f"{k}: {v:.2f}" if isinstance(v, (float, np.floating)) else f"{k}: {v}" for k, v in summ.items()))

    # ── 그림: 위 = seed별 세 값 (오라클 순 정렬), 아래 = 정책 − 오라클 ──
    d = df.sort_values("oracle").reset_index()
    x = np.arange(len(d))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.2), gridspec_kw=dict(height_ratios=[1.5, 1.0]), sharex=True)
    ax1.vlines(x, d.fixed, d.oracle, color=LIGHT, lw=2.5, zorder=1)
    ax1.scatter(x, d.fixed, color=GREY, s=34, zorder=3, label=f"최선 고정 C{C_best_txt} (모든 지형 동일)")
    ax1.scatter(x, d.oracle, color=LIGHT, edgecolor=BLUE, s=40, zorder=3, label="오라클 (지형별 최선 고정 C)")
    ax1.scatter(x, d.policy, color=ORANGE, marker="D", s=40, zorder=4, label="적응 정책")
    ax1.set_ylabel("15 s 주행 거리 [cm]")
    ax1.set_title(f"{a.label} 시험 지형 {len(d)}개 (오라클 순 정렬)  ·  평균: 정책 {df.policy.mean():.1f} / 오라클 {df.oracle.mean():.1f} / 최선 고정 {df.fixed.mean():.1f} cm  ·  집계 회수율 {agg_rec:.0f}%")
    ax1.legend(fontsize=9, loc="upper left"); ax1.grid(alpha=0.3); ax1.set_axisbelow(True)
    colors = np.where(d.margin_vs_oracle >= 0, ORANGE, GREY)
    ax2.bar(x, d.margin_vs_oracle, color=colors, width=0.8)
    ax2.axhline(0, color=INK, lw=1)
    ax2.set_ylabel("정책 − 오라클 [cm]"); ax2.set_xlabel("시험 지형 (seed), 오라클 주행 거리 순")
    ax2.set_xticks(x[::5]); ax2.set_xticklabels(d.seed.to_numpy()[::5], fontsize=8)
    ax2.text(0.01, 0.95, f"정책 > 오라클: {summ['win_vs_oracle']}/{len(d)} 지형   ·   정책 > 최선 고정: {summ['win_vs_fixed']}/{len(d)} 지형",
             transform=ax2.transAxes, va="top", fontsize=10)
    ax2.grid(alpha=0.3); ax2.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"fig_per_seed_{a.label}.png"), facecolor="white")
    print("saved", os.path.join(a.out, f"fig_per_seed_{a.label}.png"))


if __name__ == "__main__":
    main()
