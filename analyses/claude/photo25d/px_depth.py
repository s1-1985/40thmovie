import sys, numpy as np
from PIL import Image
from transformers import pipeline
src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB")
p = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=-1)
d = np.array(p(im)["predicted_depth"][0] if False else p(im)["predicted_depth"]).squeeze().astype(np.float32)
d = (d - d.min()) / (d.max() - d.min())
# resize to the photo size
from PIL import Image as I
d = np.array(I.fromarray((d*65535).astype(np.uint16)).resize(im.size, I.BILINEAR)).astype(np.float32) / 65535
np.save(out, d)
I.fromarray((d*255).astype(np.uint8)).save(out.replace(".npy", "_vis.png"))
print(d.shape, d.min(), d.max())
