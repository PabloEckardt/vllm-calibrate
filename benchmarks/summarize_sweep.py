#!/usr/bin/env python3
"""Compare fresh prompts with immediate replays at each measured Engram footprint."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_engram import FIELDS, FLOATS, INTS, validate_observation  # noqa: E402

MEMORY = ["nonfile_gib", "swapped_gib"]
LEVELS = ("158", "128", "96", "64", "32", "16", "8", "1")


def from_logs(files):
    for path in files:
        with path.open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if "label" not in record:
                    continue
                if record.get("valid") is not True:
                    raise ValueError("Rejected trial in log")
                row = {k: record[k] for k in FIELDS + MEMORY}
                row["output_hash"] = " ".join(row["output_hash"])
                yield row


def from_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for k in INTS:
                row[k] = int(row[k])
            for k in FLOATS + MEMORY:
                row[k] = float(row[k])
            yield row


def paired(rows):
    if not rows or len(rows) % 2:
        raise ValueError("Need consecutive first and repeat observations")
    seen = set()
    for a, b in zip(rows[::2], rows[1::2]):
        if any(a[k] != b[k] for k in ("seed", "clients", "prompt", "output", "label")) or a["seed"] in seen:
            raise ValueError("Unmatched or recycled seed")
        seen.add(a["seed"])
        if a["label"] not in LEVELS or a["clients"] != 1:
            raise ValueError("Unexpected test condition")
        for r in (a, b):
            validate_observation(r, int(r["label"]))
            if any(not math.isfinite(r[k]) or r[k] < 0 for k in MEMORY):
                raise ValueError("Invalid RAM reading")
        yield a, b


def summarize(rows):
    groups = {}
    for a, b in paired(rows):
        groups.setdefault((a["prompt"], a["output"], int(a["label"])), []).append((a, b))
    for key in sorted(groups, key=lambda k: (k[0], k[1], -k[2])):
        items = groups[key]

        def typical(field, index=0):
            return median(p[index][field] for p in items)

        yield dict(
            shape=key,
            n=len(items),
            matched=sum(a["output_hash"] == b["output_hash"] for a, b in items),
            wall=typical("wall_tps"),
            repeat=typical("wall_tps", 1),
            decode=typical("decode_tps"),
            ttft=typical("ttft_ms"),
            loss=median(100 * (1 - a["wall_tps"] / b["wall_tps"]) for a, b in items),
            extra=median(a["ttft_ms"] - b["ttft_ms"] for a, b in items),
            wall_extra=median((a["wall_s"] - b["wall_s"]) * 1000 for a, b in items),
            reads=typical("reads_mib"),
            replay_reads=typical("reads_mib", 1),
            p95=typical("gap95_ms"),
            longest=typical("max_gap_ms"),
            after=typical("after_gib"),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--logs", type=Path, nargs="+", help="Ordered JSONL files with first/repeat pairs")
    cli.add_argument("--csv", type=Path, help="Input CSV, or new output CSV when used with --logs")
    args = cli.parse_args()
    rows = list(
        from_logs(args.logs)
        if args.logs
        else from_csv(args.csv or Path(__file__).with_name("engram-sweep.csv"))
    )
    results = list(summarize(rows))
    if args.logs and args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS + MEMORY, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Single client. Loss compares first vs repeat at the SAME residency.")
    print(
        " input output GiB match  wall  replay decode loss%  TTFTms extraTTFT extraWall readMiB replayMiB p95ms maxms afterGiB"
    )
    for s in results:
        n, m, g = s["shape"]
        print(
            f"{n:6} {m:6} {g:3} {s['matched']:3}/{s['n']} {s['wall']:6.2f} {s['repeat']:6.2f} {s['decode']:6.2f} "
            f"{s['loss']:5.2f} {s['ttft']:7.0f} {s['extra']:9.0f} {s['wall_extra']:9.0f} "
            f"{s['reads']:7.1f} {s['replay_reads']:9.2f} {s['p95']:5.1f} {s['longest']:5.1f} {s['after']:8.2f}"
        )
    for field in MEMORY:
        values = [r[field] for r in rows]
        print(f"Container {field} range {min(values):.2f} to {max(values):.2f}")


if __name__ == "__main__":
    main()
