import csv
import re
import sys
from collections import defaultdict
from statistics import mean

DURATION_COLUMN = "Projected Duration (ms)"
STAGES = ["Frame", "Vae Encode", "Denoise", "Vae Decode"]
BLOCK_PREFIXES = ("txt_mode_blocks", "mode_blocks", "single_transformer_blocks")

# Matches only the layer index, preserving branch keys such as mode_blocks.0.
LAYER_INDEX = re.compile(r"\.\d+(?=\.(?:attn|ff)$|$)")


def parse_ms(text: str) -> float:
    """Parse a duration that may use spaces between digits and a decimal comma."""
    return float("".join(text.split()).replace(",", "."))


def load_times(path: str) -> dict[str, list[float]]:
    """Return GPU durations in ms, grouped by range name across layers."""
    times = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if DURATION_COLUMN not in (rows.fieldnames or []):
            sys.exit("Expected nvtx_gpu_proj_trace CSV exported with --timeunit msec.")
        for row in rows:
            name = LAYER_INDEX.sub("", row["Name"].lstrip(":"), count=1)
            times[name].append(parse_ms(row[DURATION_COLUMN]))
    return dict(times)


def print_table(times: dict[str, list[float]], names: list[str], unit: str) -> None:
    """Print one row per range, normalized by the call count of the first one."""
    count = len(times[names[0]])
    print(f"\n{'GPU range':<36} {f'Calls/{unit}':>11} {'ms/call':>10} {f'ms/{unit}':>11}")
    for name in names:
        if values := times.get(name):
            calls = len(values) / count
            total = sum(values) / count
            print(f"{name:<36} {calls:11g} {mean(values):10.4f} {total:11.4f}")


def main() -> None:
    times = load_times(sys.argv[1] if len(sys.argv) > 1 else "trace.csv")
    if "Transformer" not in times or "Frame" not in times:
        sys.exit("Expected Frame and Transformer ranges. Use the named pipelines.py report.")

    blocks = sorted(name for name in times if name.startswith(BLOCK_PREFIXES))
    print_table(times, STAGES, unit="frame")
    print_table(times, ["Transformer", *blocks], unit="step")


if __name__ == "__main__":
    main()
