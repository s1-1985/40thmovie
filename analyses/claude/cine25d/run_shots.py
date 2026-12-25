"""Muse用ランナー: Driveの「卒団動画/」と同じ並びのフォルダから、cine25dの各ショットを描いて1本につなぐ。
usage: python -I run_shots.py DRIVE_ROOT OUT.mp4 P001 P002 P003
DRIVE_ROOT の中身(Driveの卒団動画/を丸ごと同期したもの):
  photos/P001.jpg
  layers/P001/cut.png, cut.json, depth16.png
  plates/P001_clean.png, plates/P001_cine.png   (ChatGPTが作る)
必要: python3, numpy, opencv-python-headless, pillow, transformers, torch(CPU), ffmpeg
"""
import sys, os, json, shutil, subprocess, numpy as np, cv2
from PIL import Image
root, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
here = os.path.dirname(os.path.abspath(__file__))
wd = os.path.join(os.path.dirname(os.path.abspath(out)), "cine_wd")
for d in ("src", "cut", "inp"): os.makedirs(f"{wd}/{d}", exist_ok=True)
_depth = None
def depth(path):
    global _depth
    if _depth is None:
        from transformers import pipeline
        _depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=-1)
    im = Image.open(path).convert("RGB")
    d = np.array(_depth(im)["predicted_depth"]).squeeze().astype(np.float32)
    d = (d-d.min())/(d.max()-d.min())
    return cv2.resize(d, im.size, interpolation=cv2.INTER_LINEAR)
clips = []
for k, n in enumerate(names):
    ph = [f for f in os.listdir(f"{root}/photos") if f.startswith(n+".")][0]
    shutil.copy(f"{root}/photos/{ph}", f"{wd}/src/{ph}")
    shutil.copy(f"{root}/layers/{n}/cut.png", f"{wd}/cut/{n}.png")
    shutil.copy(f"{root}/layers/{n}/cut.json", f"{wd}/cut/{n}.json")
    d16 = cv2.imread(f"{root}/layers/{n}/depth16.png", cv2.IMREAD_UNCHANGED).astype(np.float32)/65535
    np.save(f"{wd}/dep_{n}.npy", d16)
    shutil.copy(f"{root}/plates/{n}_clean.png", f"{wd}/inp/{n}.png")
    shutil.copy(f"{root}/plates/{n}_cine.png", f"{wd}/inp/{n}_cine.png")
    if not os.path.exists(f"{wd}/dep_{n}_cine.npy"):
        np.save(f"{wd}/dep_{n}_cine.npy", depth(f"{wd}/inp/{n}_cine.png"))
    clip = f"{wd}/{n}.mp4"
    env = dict(os.environ, SIDE=str(1 if k % 2 == 0 else -1))
    subprocess.run([sys.executable, "-I", f"{here}/cine25d.py", wd, clip, n], env=env, check=True)
    clips.append(clip)
# join with 0.4 s fades
if len(clips) == 1:
    shutil.copy(clips[0], out); sys.exit()
dur = [float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", c])) for c in clips]
args = sum([["-i", c] for c in clips], [])
f, prev, off = [], "0:v", 0.0
for i in range(1, len(clips)):
    off += dur[i-1] - 0.4
    lab = f"v{i}"
    f.append(f"[{prev}][{i}:v]xfade=transition=fade:duration=0.4:offset={off:.3f}[{lab}]")
    prev = lab
subprocess.run(["ffmpeg", "-y", "-v", "error", *args, "-filter_complex", ";".join(f), "-map", f"[{prev}]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", out], check=True)
print("done", out)
