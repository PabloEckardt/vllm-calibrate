#!/usr/bin/env python3
"""Pair synthetic Engram measurements and summarize transfer and generation separately."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

INTS = "seed clients prompt output accepted draft preempt prefix swap_out".split()
FLOATS = (
    "before_gib after_gib reads_mib ttft_ms wall_s wall_tps decode_tps gap95_ms max_gap_ms mem_psi cpu_psi"
).split()
FIELDS = ["label", *INTS, *FLOATS, "output_hash"]


def read_logs(paths):
    for path in paths:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                item = json.loads(line)
                if "label" not in item:
                    continue
                if item.get("valid") is not True:
                    raise ValueError("Invalid or contaminated trial. Inspect logs before comparing.")
                row = {key: item[key] for key in FIELDS}
                row["output_hash"] = " ".join(row["output_hash"])
                yield row


def load_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            for k in INTS:
                row[k] = int(row[k])
            for k in FLOATS:
                row[k] = float(row[k])
            yield row


def pair_trials(rows):
    pairs = {}
    for row in rows:
        if any(not math.isfinite(row[k]) or row[k] < 0 for k in INTS + FLOATS):
            raise ValueError("Invalid measurements")
        if any(row[k] for k in ("preempt", "prefix", "swap_out")):
            raise ValueError("Expected zero preemptions, KV hits and swap writes")
        if row["label"] not in ("full", "158"):
            raise ValueError("Unknown treatment")
        expected = 158 if row["label"] == "158" else 196613853184 / 2**30
        if abs(row["before_gib"] - expected) >= 0.05:
            raise ValueError("Starting residency outside tolerance")
        if not all(
            row[k] > 0 for k in ("wall_s", "wall_tps", "decode_tps", "clients", "output", "prompt", "ttft_ms")
        ):
            raise ValueError("Missing timed data")
        if not math.isclose(row["wall_tps"] * row["wall_s"], row["output"] * row["clients"], rel_tol=0.0001):
            raise ValueError("Throughput does not match elapsed time")
        hashes = row["output_hash"].split()
        if len(hashes) != row["clients"] or not all(
            len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in hashes
        ):
            raise ValueError("Invalid output fingerprints")
        key = tuple(row[k] for k in ("clients", "prompt", "output", "seed"))
        group = pairs.setdefault(key, {})
        if row["label"] in group:
            raise ValueError(f"Duplicate measurement for {key}")
        group[row["label"]] = row
    if not pairs or any(set(x) != {"full", "158"} for x in pairs.values()):
        raise ValueError("Supply both treatments for every seed and workload")
    return pairs


def summaries(rows):
    groups = {}
    for (clients, prompt, output, _), pair in pair_trials(rows).items():
        order = "158 first" if next(iter(pair)) == "158" else "full first"
        groups.setdefault((clients, prompt, output, order), []).append((pair["full"], pair["158"]))
    for key, items in sorted(groups.items()):

        def typical(side, k):
            return median(pair[side][k] for pair in items)

        def loss(k):
            return median(100 * (1 - partial[k] / full[k]) for full, partial in items)

        yield dict(
            shape=key,
            count=len(items),
            equal=sum(a["output_hash"] == b["output_hash"] for a, b in items),
            ttft_extra_ms=median(b["ttft_ms"] - a["ttft_ms"] for a, b in items),
            wall_loss=loss("wall_tps"),
            wall_extra_ms=1000 * median(b["wall_s"] - a["wall_s"] for a, b in items),
            decode_loss=loss("decode_tps"),
            **{
                k: (typical(0, k), typical(1, k))
                for k in (
                    "wall_tps",
                    "decode_tps",
                    "ttft_ms",
                    "reads_mib",
                    "gap95_ms",
                    "max_gap_ms",
                    "wall_s",
                )
            },
        )


def repeats(rows, extra):
    """Repeat a full-residency condition to check within-setting variation."""
    original = pair_trials(rows)
    seen = set()
    for row in extra:
        key = tuple(row[k] for k in ("clients", "prompt", "output", "seed"))
        if key in seen or key not in original or row["label"] != "full":
            raise ValueError("Require a unique matching full-residency control")
        seen.add(key)
        pair_trials([original[key]["158"], row])
        first = original[key]["full"]
        yield dict(
            shape=key,
            original=first["wall_tps"],
            repeat=row["wall_tps"],
            change=100 * (row["wall_tps"] / first["wall_tps"] - 1),
            same=sum(x == y for x, y in zip(first["output_hash"].split(), row["output_hash"].split())),
        )


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, nargs="+", help="Benchmark JSONL files in execution order")
    p.add_argument("--csv", type=Path, help="Create CSV from logs, or read an existing CSV without --logs")
    p.add_argument("--repeat", type=Path, help="CSV of full-residency repeat controls")
    opts = p.parse_args()
    rows = list(
        read_logs(opts.logs)
        if opts.logs
        else load_csv(opts.csv or Path(__file__).with_name("engram-epyc.csv"))
    )
    summary = list(summaries(rows))
    controls = opts.repeat or (
        None if opts.logs or opts.csv else Path(__file__).with_name("engram-repeat.csv")
    )
    repeat_results = list(repeats(rows, load_csv(controls))) if controls else []
    if opts.logs and opts.csv:
        write_csv(opts.csv, rows)
    print("Rates and timings show median full → 158 GiB. Loss is the median paired percentage.")
    for s in summary:
        c, n, m, order = s["shape"]
        print(f"\n{c} × ({n} + {m})  {order}  identical output sets {s['equal']}/{s['count']}")
        for name in ("ttft_ms", "wall_s", "wall_tps", "decode_tps", "reads_mib", "gap95_ms", "max_gap_ms"):
            a, b = s[name]
            print(f"{name:15s} {a:9.2f} → {b:9.2f}")
        print(
            f"TTFT change {s['ttft_extra_ms']:+.1f} ms   extra wall time {s['wall_extra_ms']:+.1f} ms   "
            f"wall loss {s['wall_loss']:+.2f}%   decode loss {s['decode_loss']:+.2f}%"
        )

    for r in repeat_results:
        c, n, m, seed = r["shape"]
        print(
            f"Full → full, seed {seed}, {c} × ({n} + {m})   {r['original']:.2f} → {r['repeat']:.2f} t/s "
            f"({r['change']:+.2f}%)   identical outputs {r['same']}/{c}"
        )


if __name__ == "__main__":
    main()
