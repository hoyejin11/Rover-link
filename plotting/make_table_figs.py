"""
표 3(학습 단계별 결과)과 표 4(쌍 대 한 대)를 고해상도 PNG 로 만든다. 한글 표 대신 그림으로 넣을 때 쓴다.
    python make_table_figs.py   → figures/paper/table3_stages.png, table4_single.png
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
_names = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((n for n in ["Noto Sans CJK KR", "Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo"] if n in _names), "DejaVu Sans")
plt.rcParams.update({"font.family": [KFONT, "DejaVu Sans"], "font.size": 9, "axes.unicode_minus": False, "savefig.dpi": 300})
OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)
INK, LINE, HEAD = "#1f1e1c", "#9a9890", "#f1f0eb"


def table_png(fn, header, rows, col_w, fig_w=16 / 2.54, row_h=0.66, head_h=1.0, fs=7.4, align=None):
    n = len(rows)
    fig_h = (head_h + row_h * n) / 2.54 + 0.08
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, head_h + row_h * n)
    align = align or ["left"] * len(header)
    xs = [0.0]
    for w in col_w:
        xs.append(xs[-1] + w)
    top = head_h + row_h * n
    ax.add_patch(plt.Rectangle((0, top - head_h), 1, head_h, color=HEAD, lw=0))
    for y in [top, top - head_h, 0]:
        ax.plot([0, 1], [y, y], color=INK, lw=0.9)
    for i in range(1, n):
        ax.plot([0, 1], [row_h * i, row_h * i], color=LINE, lw=0.5)
    def put(texts, y, bold=False):
        for j, t in enumerate(texts):
            pad = 0.012
            if align[j] == "left":
                x, ha = xs[j] + pad, "left"
            elif align[j] == "right":
                x, ha = xs[j + 1] - pad, "right"
            else:
                x, ha = 0.5 * (xs[j] + xs[j + 1]), "center"
            ax.text(x, y, t, ha=ha, va="center", fontsize=fs, color=INK, weight="bold" if bold else None, linespacing=1.2)
    put(header, top - head_h / 2, bold=True)
    for i, r in enumerate(rows):
        put(r, top - head_h - row_h * (i + 0.5))
    fig.savefig(f"{OUT}/{fn}", bbox_inches="tight", pad_inches=0.02, facecolor="white"); plt.close(fig)


table_png("table3_stages.png",
          ["설정", "바뀐 것", "관측\n차원", "정책 − 최선 고정\n[cm] (95% CI)", "격차\n회수"],
          [["1차", "FBM 지형, IMU 이력 관측", "200", "+39 (+20, +58)", "68%"],
           ["2차", "학습 지형에 단일 사인 30% 혼합", "200", "+37 (+23, +52)", "64%"],
           ["3차", "스펙트럼 특징 6개 추가", "206", "+59 (+44, +75)", "103%"],
           ["4차 (최종)", "정지 벌점·정지 시간 관측·탐색 보너스·모방 초기화", "207", "+62.6 (+48, +77)", "109%"],
           ["5차", "4차 + 파장 추정기 출력 3칸", "210", "+62.5 (+49, +77)", "109%"]],
          col_w=[0.12, 0.43, 0.09, 0.25, 0.11], align=["left", "left", "center", "center", "center"], row_h=0.66, fs=7.0)

table_png("table4_single.png",
          ["조건", "쌍 − 한 대 [cm]\n(95% CI)", "쌍이 앞선\n지형", "한 대 실패\n(정지, 이탈, 전복)", "쌍 실패\n(이탈, 전복)"],
          [["1D, μ 1.2, 15 s (50개)", "−31 (−54, −10)", "32%", "15, 1, 1", "0, 0"],
           ["1D, μ 0.7, 15 s (25개)", "+7 (−17, +31)", "60%", "19, 1, 0", "0, 0"],
           ["1D, μ 0.5, 15 s (25개)", "+58 (+41, +76)", "88%", "25, 0, 0", "0, 0"],
           ["2D, 15 s, 조향 없는 한 대 (50개)", "−62 (−75, −47)", "16%", "5, 9, 1", "0, 0"],
           ["2D, 15 s, 방향 유지 한 대 (50개)", "−9 (−24, +6)", "42%", "24, 0, 0", "0, 0"],
           ["2D, 60 s, 조향 없는 한 대 (50개)", "+89 (+52, +126)", "78%", "8, 30, 1", "7, 0"],
           ["2D, 60 s, 방향 유지 한 대 (50개)", "+132 (+91, +171)", "84%", "37, 0, 0", "7, 0"]],
          col_w=[0.32, 0.21, 0.12, 0.19, 0.16], align=["left", "center", "center", "center", "center"], head_h=1.05)
print("ok")
