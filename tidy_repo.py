"""
rover-link 저장소 루트 정리 (한 번만 실행).

하는 일
  1. 실험 스크립트는 experiments/, 그림·영상 스크립트는 plotting/ 으로 옮긴다 (git mv).
  2. 옮긴 스크립트 맨 위에 두 줄을 넣어, 루트의 모듈(rover_model 등)을 계속 찾게 한다.
  3. README.md 안의 파일 이름을 새 경로로 바꾼다.

쓰는 법 (저장소 루트에서)
    python tidy_repo.py          # 계획을 보여 주고 y 를 누르면 실행
    python tidy_repo.py --yes    # 묻지 않고 실행

옮긴 뒤에도 실행은 항상 저장소 루트에서 한다.
    python experiments/rover_sweep.py
    python plotting/make_paper_figs.py

폴더 배치를 바꾸고 싶으면 아래 LAYOUT 만 고치면 된다. 여기 없는 파일은 루트에 그대로 둔다.
"""
import argparse
import ast
import os
import re
import shutil
import subprocess
import sys

LAYOUT = {
    "experiments": [
        # 논문 4장: 전수 탐색, 추정기, 평가, 진단
        "rover_sweep.py", "verify_fixed.py", "estimator.py", "imu_spectrum.py",
        "response_curve.py", "fbm_potential.py", "stall_oracle.py", "single_rover.py",
        "pair_lateral.py", "sim_traces.py",
        # 발표 이후 분석
        "rule_gate.py", "log_rollouts.py", "analyze_escapes.py", "escape_theory.py",
        "link_force_limit.py", "wheel_load.py", "ctrl_test.py",
    ],
    "plotting": [
        "make_paper_figs.py", "make_sim_figs.py", "make_flow_figs.py", "make_split_figs.py",
        "make_table_figs.py", "make_pointmass_fig.py", "make_quarter_fig.py",
        "make_comb_fig.py", "make_escape_poster.py", "fig_T60.py", "fig_per_seed.py",
        "wheel_load_plot.py", "rigid_map.py", "rover_record.py", "torque_single_record.py",
    ],
}

MARK = "# tidy_repo: 저장소 루트의 모듈을 찾게 한다"
HEADER = [
    "import sys as _sys, pathlib as _pl  " + MARK,
    "_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))",
]


def is_git(repo):
    return os.path.isdir(os.path.join(repo, ".git"))


def move(repo, src, dst):
    """git 이 추적하는 파일이면 git mv, 아니면 그냥 옮긴다."""
    if is_git(repo):
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", src], cwd=repo,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if tracked:
            subprocess.run(["git", "mv", src, dst], cwd=repo, check=True)
            return
    shutil.move(os.path.join(repo, src), os.path.join(repo, dst))


def add_header(path):
    """모듈 설명글(docstring) 바로 뒤에 HEADER 를 넣는다. 이미 있으면 건드리지 않는다."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    if MARK in text:
        return False
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    body = text[len(bom):]
    nl = "\r\n" if "\r\n" in body else "\n"
    lines = body.split(nl)

    insert_at = 0
    tree = ast.parse(body.replace("\r\n", "\n"))
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(
            getattr(tree.body[0], "value", None), ast.Constant) and isinstance(
            tree.body[0].value.value, str):
        insert_at = tree.body[0].end_lineno          # 설명글이 끝나는 줄 다음
    else:
        while insert_at < len(lines) and (lines[insert_at].startswith("#!")
                                          or "coding" in lines[insert_at][:30]):
            insert_at += 1

    lines[insert_at:insert_at] = HEADER
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(bom + nl.join(lines))
    return True


def update_readme(repo, moved):
    path = os.path.join(repo, "README.md")
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    n_total = 0
    for name, folder in moved.items():
        pat = re.compile(r"(?<![\w/\\.])" + re.escape(name))
        text, n = pat.subn(folder + "/" + name, text)
        n_total += n
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return n_total


def check_imports(repo, moved):
    """옮긴 스크립트가 불러 쓰는 같은 저장소 모듈을 찾을 수 있는지 확인한다."""
    bad = []
    for name, folder in moved.items():
        path = os.path.join(repo, folder, name)
        with open(path, "r", encoding="utf-8-sig") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module.split(".")[0]]
            for m in mods:
                here = os.path.exists(os.path.join(repo, folder, m + ".py"))
                root = os.path.exists(os.path.join(repo, m + ".py"))
                elsewhere = any(os.path.exists(os.path.join(repo, d, m + ".py"))
                                for d in LAYOUT if d != folder)
                if elsewhere and not here and not root:
                    bad.append((folder + "/" + name, m))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)

    plan, missing, done = {}, [], {}
    for folder, names in LAYOUT.items():
        for name in names:
            if os.path.exists(os.path.join(repo, name)):
                plan[name] = folder
            elif os.path.exists(os.path.join(repo, folder, name)):
                done[name] = folder
            else:
                missing.append(name)

    print("저장소:", repo)
    for folder in LAYOUT:
        names = [n for n, f in plan.items() if f == folder]
        print(f"\n{folder}/ 로 옮길 파일 {len(names)}개")
        for n in names:
            print("   ", n)
    if missing:
        print("\n폴더에 없어서 건너뛰는 파일:", ", ".join(missing))
    stay = sorted(f for f in os.listdir(repo) if f.endswith(".py") and f not in plan
                  and f != os.path.basename(__file__))
    print(f"\n루트에 남는 파일 {len(stay)}개:", ", ".join(stay))

    if not plan:
        print("\n옮길 파일이 없습니다.")
        return
    if not a.yes and input("\n진행할까요? (y/n) ").strip().lower() != "y":
        print("취소했습니다.")
        return

    for folder in LAYOUT:
        os.makedirs(os.path.join(repo, folder), exist_ok=True)
    for name, folder in plan.items():
        move(repo, name, folder + "/" + name)
        add_header(os.path.join(repo, folder, name))

    moved = dict(done)
    moved.update(plan)
    n = update_readme(repo, moved)
    bad = check_imports(repo, moved)

    print(f"\n{len(plan)}개를 옮겼고, README 에서 {n}군데를 새 경로로 바꿨습니다.")
    if bad:
        print("주의: 다른 폴더의 스크립트를 불러 쓰는 곳이 있습니다.")
        for f, m in bad:
            print("   ", f, "->", m)
    else:
        print("옮긴 스크립트가 불러 쓰는 모듈을 모두 찾을 수 있습니다.")
    print("이제 GitHub Desktop 에서 변경 내용을 확인하고 Commit, Push 하세요.")
    print("이 파일(tidy_repo.py)은 지워도 됩니다.")


if __name__ == "__main__":
    sys.exit(main())
