"""Rebuild detectors/objects_yoloe.onnx to look for different things.

Needs the heavy tools only for this one-off build (not for running the app):
    py -3.12 -m pip install ultralytics onnx onnxslim
    py -3.12 tools/build_object_model.py "cell phone" earring "stud earring" necklace watch

Then restart the viewer. Plain words work best ("watch", "glasses", "ring"); a more
specific wording can help ("stud earring" finds small earrings much better). Names
that should show under another label go in "display" in detectors/objects_yoloe.json.
The viewer looks for phones in the whole picture and for earrings/necklaces around faces.
"""

import json
import shutil
import sys
from pathlib import Path

from ultralytics import YOLOE

HERE = Path(__file__).resolve().parents[1]
names = sys.argv[1:] or ["cell phone", "earring", "stud earring", "necklace"]

model = YOLOE("yoloe-11m-seg.pt")  # medium: much better at small things than "s"
model.set_classes(names, model.get_text_pe(names))
out = model.export(format="onnx", imgsz=640, opset=12, simplify=True)

dest = HERE / "detectors" / "objects_yoloe.onnx"
shutil.move(out, dest)
info = json.loads((HERE / "detectors" / "objects_yoloe.json").read_text())
info["names"] = names
(HERE / "detectors" / "objects_yoloe.json").write_text(json.dumps(info, indent=2) + "\n")
print(f"Saved {dest} looking for: {', '.join(names)}")
