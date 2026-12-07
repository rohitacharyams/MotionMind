"""Robot Motion QA: batch-retarget a motion library onto a robot and certify each clip with the
physics gate (joint limits, joint speed, floor/self penetration, foot slide, ZMP balance).

    py -3.12 -B scripts/robot/qa_report.py --src data/gpu_runs/library/library --robot g1 --out dist/robot_qa

Writes <out>/report.json, report.csv and report.html (a shareable, self-contained page).
This is the deliverable a robotics team would get: which clips are safe to train on, which are not, and why.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import time
from pathlib import Path

import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.robot.gate import GATES, check  # noqa: E402
from src.robot.retarget import TARGETS, Retargeter, load_joints  # noqa: E402

WHY = {
    "joint_limit_violations": "exceeds a joint's mechanical range",
    "max_joint_speed_ratio": "a joint would have to move faster than its actuator allows",
    "max_floor_penetration_cm": "a foot goes through the floor",
    "max_self_penetration_cm": "the robot's limbs collide with its own body",
    "max_foot_slide_cm_per_s": "a planted foot slides (would slip on a real floor)",
    "min_zmp_support_ratio": "the robot would tip over (balance point leaves the feet)",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/gpu_runs/library/library"))
    ap.add_argument("--robot", default="g1")
    ap.add_argument("--out", default=str(ROOT / "dist/robot_qa"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rt = Retargeter(TARGETS[a.robot])
    rows = []
    for f in sorted(Path(a.src).glob("*.npz")):
        t0 = time.time()
        try:
            z = np.load(f, allow_pickle=True)
            if "qpos" in z.files:      # already a robot trajectory (e.g. GMR / customer output): check as-is
                Q, fps = z["qpos"].astype(np.float64), float(z["fps"]) if "fps" in z.files else 30.0
            else:
                J, fps = load_joints(f)
                Q = rt.solve(J, fps)
            g = check(rt, Q, fps)
            rows.append(dict(clip=f.stem, passed=g["passed"], failed=g["failed"], secs=round(time.time() - t0, 1), **g["metrics"]))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(clip=f.stem, passed=False, failed=["error"], error=f"{type(e).__name__}: {e}"[:160]))
        r = rows[-1]
        print(f"{r['clip']:24s} {'PASS' if r['passed'] else 'FAIL'} {','.join(r['failed'])}", flush=True)

    n, ok = len(rows), sum(r["passed"] for r in rows)
    summary = dict(robot=rt.t.name, clips=n, passed=ok, failed=n - ok, gates=GATES,
                   failure_counts={k: sum(k in r["failed"] for r in rows) for k in list(GATES) + ["error"]})
    (out / "report.json").write_text(json.dumps(dict(summary=summary, clips=rows), indent=1))
    keys = ["clip", "passed", "failed"] + list(GATES)
    with open(out / "report.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader()
        for r in rows: w.writerow({**r, "failed": ";".join(r["failed"])})

    def cell(r, k):
        v = r.get(k, "")
        bad = k in r.get("failed", [])
        return f'<td class="{"bad" if bad else ""}">{html.escape(str(v))}</td>'
    trs = "".join(
        f'<tr><td>{html.escape(r["clip"])}</td><td class="{"ok" if r["passed"] else "bad"}">{"PASS" if r["passed"] else "FAIL"}</td>'
        + "".join(cell(r, k) for k in GATES)
        + f'<td>{html.escape("; ".join(WHY.get(x, r.get("error", x)) for x in r["failed"]))}</td></tr>'
        for r in sorted(rows, key=lambda r: (r["passed"], r["clip"])))
    head = "".join(f"<th>{html.escape(k)}<br><small>limit {v}</small></th>" for k, v in GATES.items())
    (out / "report.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>Robot Motion QA - {html.escape(rt.t.name)}</title>
<style>body{{font:14px Inter,system-ui,sans-serif;margin:32px;color:#111}}table{{border-collapse:collapse;font-size:12.5px}}
td,th{{border:1px solid #ddd;padding:5px 8px;text-align:left}}th{{background:#f4f4f7}}.ok{{color:#0a7d2c;font-weight:700}}.bad{{color:#c01d2e;font-weight:700}}
.kpi{{display:flex;gap:16px;margin:16px 0}}.kpi div{{border:1px solid #ddd;border-radius:10px;padding:12px 18px}}.kpi b{{font-size:26px;display:block}}</style>
<h1>Robot Motion QA report: {html.escape(rt.t.name)}</h1>
<p>Each human motion clip was retargeted onto the robot and checked in MuJoCo for physical feasibility before it is used for training or sent to hardware.
Kinematic gate: it certifies the reference motion is feasible to attempt, not that a controller can already track it.</p>
<div class="kpi"><div><b>{n}</b>clips checked</div><div><b class="ok">{ok}</b>safe to use</div><div><b class="bad">{n - ok}</b>need fixing</div></div>
<table><tr><th>clip</th><th>result</th>{head}<th>why it fails</th></tr>{trs}</table>""", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
