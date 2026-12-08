import json, numpy as np
o = {r["clip"]: r for r in json.load(open("dist/qa_lafan_ours/report.json"))["clips"]}
g = {r["clip"]: r for r in json.load(open("dist/qa_lafan_gmr_g/report.json"))["clips"]}
K = ["max_floor_penetration_cm", "max_self_penetration_cm", "max_foot_slide_cm_per_s", "min_zmp_support_ratio"]
lines = ["| clip | floor cm ours/GMR | self-coll cm | foot slide cm/s | balance (ZMP) | pass |", "|---|---|---|---|---|---|"]
for c in sorted(o):
    lines.append(f"| {c} | " + " | ".join(f"{o[c][k]} / {g[c][k]}" for k in K) + f" | {'Y' if o[c]['passed'] else 'n'} / {'Y' if g[c]['passed'] else 'n'} |")
lines.append(f"\nGate pass: ours {sum(r['passed'] for r in o.values())}/12, GMR {sum(r['passed'] for r in g.values())}/12. "
             f"Median foot slide ours {np.median([o[c][K[2]] for c in o]):.1f} vs GMR {np.median([g[c][K[2]] for c in g]):.1f} cm/s; "
             f"slide worse than GMR on {sum(o[c][K[2]] > g[c][K[2]] for c in o)}/12 clips.")
b = json.load(open("dist/bench/bench.json"))
keys = ["pose_err_cm", "travel_ratio", "residual_bw", "sat_frac", "track_rad", "survive_s"]
lines.append("\n| metric (median, 12 clips) | ours | GMR |\n|---|---|---|")
for k in keys:
    lines.append(f"| {k} | {np.median([r['ours'][k] for r in b]):.3f} | {np.median([r['gmr'][k] for r in b]):.3f} |")
print("\n".join(lines))
