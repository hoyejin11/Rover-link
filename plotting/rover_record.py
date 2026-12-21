"""
발표용 영상 녹화 — 화면 없이(offscreen) 렌더해서 mp4 로 저장.
두 C 값을 나란히 놓고, 카메라가 로버를 따라가며, 거리·속도·재생배속을 화면에 찍는다.

    python rover_record.py                          # C=26 vs C=30, 3배속, 12초 분량
    python rover_record.py --c 0.26 0.30 --speed 4 --T 20
    python rover_record.py --c 0.34 --speed 2        # 한 패널만
    python rover_record.py --g 1.62 --c 0.26 0.30    # 달 (gear 자동 스케일)

Windows 에서 GPU 없이 돌리려면 MUJOCO_GL 설정이 필요 없을 수 있다(기본 glfw).
안 되면:  set MUJOCO_GL=egl   또는  set MUJOCO_GL=osmesa  후 다시 실행.
필요 패키지: pip install imageio imageio-ffmpeg pillow
"""
import sys as _sys, pathlib as _pl  # tidy_repo: 저장소 루트의 모듈을 찾게 한다
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import argparse, os
import numpy as np
import mujoco, imageio
from PIL import Image, ImageDraw, ImageFont
import rover_model as R

p = argparse.ArgumentParser()
p.add_argument("--c",     type=float, nargs="+", default=[0.26, 0.30], help="연결 길이 [m], 1~3개")
p.add_argument("--g",     type=float, default=9.81)
p.add_argument("--lam",   type=float, default=0.20)
p.add_argument("--amp",   type=float, default=0.05)
p.add_argument("--speed", type=float, default=3.0, help="재생 배속 (3 = 시뮬 3초가 영상 1초)")
p.add_argument("--T",     type=float, default=12.0, help="시뮬레이션 시간 [s] (착지 1초 제외)")
p.add_argument("--fps",   type=int,   default=30)
p.add_argument("--w",     type=int,   default=640, help="패널 하나의 가로 픽셀")
p.add_argument("--h",     type=int,   default=400)
p.add_argument("--out",   type=str,   default=None)
a = p.parse_args()

G0   = 9.81
GEAR = R.GEAR * a.g / G0
SETTLE = 1.0
T_END  = SETTLE + a.T * (G0 / a.g)          # 저중력이면 시간 연장 (v ∝ g)

# ---- 패널 준비 ----
panels = []
for C in a.c:
    m, d = R.make(C, lam=a.lam, amp=a.amp, gear=GEAR, g=a.g)
    m.vis.map.znear = 0.01
    r = mujoco.Renderer(m, a.h, a.w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 0.75, 90, -18
    panels.append(dict(C=C, m=m, d=d, r=r, cam=cam, x0=None))

try:
    font  = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    font2 = ImageFont.truetype("DejaVuSans.ttf", 18)
except OSError:
    font = font2 = ImageFont.load_default()

def overlay(img, pn):
    d, C = pn["d"], pn["C"]
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    x  = (R.com_x(d) - pn["x0"]) if pn["x0"] is not None else 0.0
    t  = max(d.time - SETTLE, 0.0)
    v  = (x / t * 100) if t > 0.5 else 0.0
    lines = [f"C = {C*100:.0f} cm   (C/lam = {C/a.lam:.2f})",
             f"t = {t:5.1f} s     x = {-x*100:6.1f} cm",
             f"v = {-v:5.1f} cm/s"]
    dr.rectangle([8, 8, 330, 8 + 30*len(lines) + 6], fill=(0, 0, 0, 160))
    for i, s in enumerate(lines):
        dr.text((16, 12 + 30*i), s, font=font if i == 0 else font2, fill=(255, 255, 255))
    return np.asarray(im)

def footer(frame):
    im = Image.fromarray(frame); dr = ImageDraw.Draw(im)
    s = f"playback {a.speed:g}x   g = {a.g} m/s^2   terrain: sine lam={a.lam*100:.0f} cm, amp={a.amp*100:.0f} cm"
    dr.rectangle([0, im.height - 30, im.width, im.height], fill=(0, 0, 0))
    dr.text((12, im.height - 26), s, font=font2, fill=(200, 200, 200))
    return np.asarray(im)

# ---- 렌더 루프 ----
tag = "_".join(f"{C*100:.0f}" for C in a.c)
out = a.out or f"video_C{tag}_g{a.g:.2f}_{a.speed:g}x.mp4"
dt_sim_per_frame = a.speed / a.fps
nsub = max(1, int(round(dt_sim_per_frame / panels[0]["m"].opt.timestep)))

writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=8, macro_block_size=1)
t_sim = 0.0
nframes = 0
while t_sim < T_END:
    row = []
    for pn in panels:
        m, d = pn["m"], pn["d"]
        for _ in range(nsub):
            d.ctrl[:] = R.DRIVE if d.time >= SETTLE else 0.0
            mujoco.mj_step(m, d)
        if pn["x0"] is None and d.time >= SETTLE:
            pn["x0"] = R.com_x(d)
        pn["cam"].lookat[:] = [R.com_x(d), 0.0, 0.04]
        pn["r"].update_scene(d, camera=pn["cam"])
        row.append(overlay(pn["r"].render(), pn))
    frame = np.concatenate(row, axis=1) if len(row) > 1 else row[0]
    writer.append_data(footer(frame))
    t_sim = panels[0]["d"].time
    nframes += 1
    if nframes % 30 == 0:
        print(f"  {t_sim - SETTLE:5.1f} s / {a.T:.0f} s", flush=True)
writer.close()
print(f"saved: {out}   ({nframes} frames, {nframes/a.fps:.1f} s of video)")
