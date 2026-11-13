r"""로버 한 대: 낮은 마찰에서 토크를 키우면 갈 수 있는가?  (발표 2장용)

같은 지형, 같은 마찰에서 토크만 1배, 2배(, 4배)로 바꾼 로버 한 대를 나란히 달리게 한다.
single_sim.SingleSim 을 그대로 쓰고, 토크는 rover_model.GEAR 에 배수를 곱해 준다.

1) 먼저 숫자로 확인 (영상 없이, 금방 끝남)
    python torque_single_record.py --scan
    python torque_single_record.py --scan --seeds 7000 7050 --mu 0.5 --mult 1 2 4

2) 지형 하나를 골라 영상 저장
    python torque_single_record.py --seed 7003 --mu 0.5 --mult 1 2 --T 15 --speed 3
    python torque_single_record.py --terrain sine --lam 0.20 --amp 0.05 --mu 0.5 --mult 1 2

필요 패키지: pip install imageio imageio-ffmpeg pillow
영상이 안 만들어지면:  $env:MUJOCO_GL="egl"  (또는 "osmesa") 후 다시 실행.
"""
import argparse
import numpy as np
import mujoco
import rover_model as R
import single_sim as S

p = argparse.ArgumentParser()
p.add_argument("--terrain", default="fbm", choices=["fbm", "fbm2d", "sine"])
p.add_argument("--seed", type=int, default=7000)
p.add_argument("--seeds", type=int, nargs=2, default=[7000, 7050], help="--scan 범위 [시작, 끝)")
p.add_argument("--rms", type=float, default=22.0)
p.add_argument("--lam0", type=float, default=0.25)
p.add_argument("--lam", type=float, default=0.20, help="sine 지형 파장 [m]")
p.add_argument("--amp", type=float, default=0.05, help="sine 지형 높이 [m]")
p.add_argument("--mu", type=float, default=0.5, help="바퀴-지면 마찰계수")
p.add_argument("--mult", type=float, nargs="+", default=[1.0, 2.0], help="토크 배수 (패널 하나씩)")
p.add_argument("--T", type=float, default=15.0)
p.add_argument("--scan", action="store_true", help="영상 없이 지형별 주행 거리만 출력")
p.add_argument("--speed", type=float, default=3.0, help="재생 배속")
p.add_argument("--fps", type=int, default=30)
p.add_argument("--w", type=int, default=640)
p.add_argument("--h", type=int, default=400)
p.add_argument("--out", default=None)
a = p.parse_args()

GEAR0 = R.GEAR


def make_sim(seed, k):
    """토크 k배인 로버 한 대. SingleSim 은 만들 때 R.GEAR 를 읽으므로 그때만 바꿨다가 되돌린다."""
    R.GEAR = GEAR0 * k
    try:
        return S.SingleSim(terrain=a.terrain, seed=seed, rms=a.rms, lam0=a.lam0, lam=a.lam, amp=a.amp,
                           mu=a.mu, T=a.T)
    finally:
        R.GEAR = GEAR0


def wheel_speed(sim):
    """바퀴 네 개의 평균 회전 속도를 접선 속도 [cm/s] 로 (헛도는지 보려고)."""
    m, d = sim.m, sim.d
    w = [abs(d.qvel[m.jnt_dofadr[m.actuator_trnid[i, 0]]]) for i in range(m.nu)]
    return float(np.mean(w)) * R.WR * 100


if a.scan:
    print(f"로버 한 대, {a.terrain}, 마찰 {a.mu}, {a.T:.0f} s 주행 거리 [cm]  (괄호: 끝난 이유)")
    print("seed   " + "".join(f"토크 x{k:g}".ljust(22) for k in a.mult))
    res = {k: [] for k in a.mult}
    for seed in range(a.seeds[0], a.seeds[1]):
        cells = []
        for k in a.mult:
            sim = make_sim(seed, k)
            while not sim.done:
                sim.step()
            res[k].append(sim.dist_cm)
            cells.append(f"{sim.dist_cm:7.1f} ({sim.outcome})".ljust(22))
        print(f"{seed}   " + "".join(cells), flush=True)
    print("\n평균   " + "".join(f"{np.mean(res[k]):7.1f}".ljust(22) for k in a.mult))
    base = np.array(res[a.mult[0]])
    for k in a.mult[1:]:
        gain = np.array(res[k]) - base
        print(f"토크 x{k:g}: x{a.mult[0]:g} 보다 10 cm 이상 더 간 지형 {int((gain > 10).sum())}/{len(gain)}개, "
              f"평균 차이 {gain.mean():+.1f} cm")
    raise SystemExit

# ---------------- 영상 ----------------
import imageio
from PIL import Image, ImageDraw, ImageFont

panels = []
for k in a.mult:
    sim = make_sim(a.seed, k)
    sim.m.vis.map.znear = 0.01
    sim.m.vis.global_.offwidth = max(sim.m.vis.global_.offwidth, a.w)
    sim.m.vis.global_.offheight = max(sim.m.vis.global_.offheight, a.h)
    r = mujoco.Renderer(sim.m, a.h, a.w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 0.60, 90, -18
    panels.append(dict(k=k, sim=sim, r=r, cam=cam))


def load_font(size, bold=False):
    for name in (("malgunbd.ttf" if bold else "malgun.ttf"), ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


font, font2 = load_font(22, True), load_font(18)
tau0 = GEAR0   # N·m (기본 토크)


def overlay(img, pn):
    sim, k = pn["sim"], pn["k"]
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    lines = [f"torque x{k:g}  ({tau0 * k:.3f} N·m)",
             f"t = {sim.t:5.1f} s    x = {sim.dist_cm:6.1f} cm",
             f"wheel {wheel_speed(sim):5.1f} cm/s"]
    dr.rectangle([8, 8, 340, 8 + 30 * len(lines) + 6], fill=(0, 0, 0))
    for i, s in enumerate(lines):
        dr.text((16, 12 + 30 * i), s, font=font if i == 0 else font2, fill=(255, 255, 255))
    return np.asarray(im)


def footer(frame):
    im = Image.fromarray(frame); dr = ImageDraw.Draw(im)
    terr = f"sine lam={a.lam * 100:.0f} cm" if a.terrain == "sine" else f"{a.terrain} seed {a.seed}"
    s = f"single rover   friction mu = {a.mu}   terrain: {terr}   playback {a.speed:g}x"
    dr.rectangle([0, im.height - 30, im.width, im.height], fill=(0, 0, 0))
    dr.text((12, im.height - 26), s, font=font2, fill=(200, 200, 200))
    return np.asarray(im)


tag = "_".join(f"x{k:g}" for k in a.mult)
terr_tag = f"sine{a.lam * 100:.0f}" if a.terrain == "sine" else f"{a.terrain}{a.seed}"
out = a.out or f"video_single_torque_{tag}_mu{a.mu}_{terr_tag}.mp4"
steps_per_frame = max(1, int(round(a.speed / a.fps / panels[0]["sim"].ctrl_dt)))   # 제어 스텝(50 ms) 단위
writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=1)
nframes = 0
while panels[0]["sim"].t < a.T:
    row = []
    for pn in panels:
        sim = pn["sim"]
        for _ in range(steps_per_frame):
            if not sim.done:
                sim.step()
        pn["cam"].lookat[:] = [sim.x, sim.y, float(sim.d.xpos[sim.bid][2])]
        pn["r"].update_scene(sim.d, camera=pn["cam"])
        row.append(overlay(pn["r"].render(), pn))
    writer.append_data(footer(np.concatenate(row, axis=1) if len(row) > 1 else row[0]))
    nframes += 1
    if all(pn["sim"].done for pn in panels):
        break
writer.close()
print(f"saved: {out}  ({nframes} frames, {nframes / a.fps:.1f} s)")
for pn in panels:
    print(f"  토크 x{pn['k']:g}: {pn['sim'].dist_cm:.1f} cm ({pn['sim'].outcome})")
