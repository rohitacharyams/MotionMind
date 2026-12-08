"""Compare robot result vs the source human's own physical plausibility per clip.
    py -3.12 -B scripts/robot/_cmp_src.py dist/qa_lafan_ours/report.json dist/lafan_joints
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.robot.gate import source_check  # noqa: E402
from src.robot.retarget import load_joints  # noqa: E402

rep, src = sys.argv[1], Path(sys.argv[2])
for r in json.load(open(rep))["clips"]:
    s = source_check(*load_joints(src / f"{r['clip']}.npz"))
    print(f"{r['clip']:26s} robot zmp {r.get('min_zmp_support_ratio')!s:6} slide {r.get('max_foot_slide_cm_per_s')!s:7}"
          f" | human zmp {s['human_zmp_support_ratio']:<6} slide {s['human_foot_slide_cm_per_s']}")
