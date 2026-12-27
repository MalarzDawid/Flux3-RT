import csv
import re
import sys
from collections import defaultdict
from statistics import mean

times = defaultdict(list)
filename = sys.argv[1] if len(sys.argv) > 1 else "trace.csv"
with open(filename, encoding="utf-8-sig", newline="") as file:
    rows = csv.DictReader(file)
    if "Projected Duration (ms)" not in (rows.fieldnames or []):
        sys.exit("Expected nvtx_gpu_proj_trace CSV exported with --timeunit msec.")
    for row in rows:
        name = row["Name"].lstrip(":")
        # Strip only the layer index, preserving branch keys such as mode_blocks.0.
        group = re.sub(r"\.\d+(?=\.(?:attn|ff)$|$)", "", name, count=1)
        ms = float("".join(row["Projected Duration (ms)"].split()).replace(",", "."))
        times[group].append(ms)

if not times["Transformer"] or not times["Frame"]:
    sys.exit("Expected Frame and Transformer ranges. Use the named pipelines.py report.")

stages = ["Frame", "Vae Encode", "Denoise", "Vae Decode"]
branches = ("txt_mode_blocks", "mode_blocks", "single_transformer_blocks")
modules = [name for name in times if name.startswith(branches)]
steps = ["Transformer", *sorted(modules)]
for unit, names in [("frame", stages), ("step", steps)]:
    count = len(times[names[0]])
    print(f"\n{'GPU range':<36} {'Calls/'+unit:>11} {'ms/call':>10} {'ms/'+unit:>11}")
    for name in names:
        values = times[name]
        if values:
            print(f"{name:<36} {len(values)/count:11g} {mean(values):10.4f} {sum(values)/count:11.4f}")
