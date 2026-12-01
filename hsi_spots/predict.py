import sys
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from common import load_image, find_spots

if len(sys.argv) != 2:
    raise SystemExit("Usage: python predict.py test/image.hdr")
X, obj = load_image(sys.argv[1])
results = find_spots(joblib.load("out/model.joblib"), X, obj)

colours = [(255, 0, 0), (255, 200, 0), (0, 120, 255), (200, 0, 255)]
picture = np.zeros((*obj.shape, 3), np.uint8)
picture[obj] = 150
if not results:
    print("No spots detected")
for n, (name, (spot, count, area, conf)) in enumerate(results.items()):
    colour = colours[n % len(colours)]
    picture[spot] = colour
    print(f"{name}: {count} spots, {area:.2f}% of area, "
          f"mean confidence {conf:.1f}%, colour RGB{colour}")
Path("out").mkdir(exist_ok=True)
out = "out/" + Path(sys.argv[1]).stem + "_map.png"
Image.fromarray(picture).save(out)
print("Saved", out)
