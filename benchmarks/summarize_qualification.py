#!/usr/bin/env python3
"""Replay the paired diagnostics for the completed four-client FitQ study offline."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
from typing import NamedTuple


DATA = Path(__file__).with_name("fitq-256k-pairs.csv")


class Pair(NamedTuple):
    gib: int
    boot: int
    round: int
    wall_pct: float
    client_pct: float
    ttft_pct: float
    p95_pct: float
    p99_pct: float
    extra_ttft_s: float

    def meets(self, target):
        """Individual speed and latency checks, independent of the group spread test."""
        return (
            min(self.wall_pct, self.client_pct) >= target
            and self.ttft_pct <= 115
            and self.p95_pct <= 110
            and self.p99_pct <= 150
        )


def load(path=DATA):
    """Only derived comparisons with full recall on both sides enter this dataset."""
    seen = set()
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader, ())) != Pair._fields:
            raise ValueError("Unexpected paired data columns")
        for row in reader:
            if len(row) != len(Pair._fields):
                raise ValueError("Incomplete pair")
            pair = Pair(*map(int, row[:3]), *map(float, row[3:]))
            key = pair.gib, pair.round
            if key in seen or not 0 < pair.gib < 179 or not 1 <= pair.round <= 7:
                raise ValueError("Duplicate or unexpected comparison")
            if pair.boot != (1 if pair.round <= 2 else 2):
                raise ValueError("Round assigned to wrong boot")
            if not all(map(isfinite, pair[3:])) or min(pair[3:8]) <= 0:
                raise ValueError("Invalid ratio or time")
            seen.add(key)
            yield pair


def summarize(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair.gib].append(pair)
    for gib, group in sorted(groups.items(), reverse=True):
        wall = [p.wall_pct for p in group]
        yield (
            gib, len(group), median(wall), median(p.client_pct for p in group),
            min(wall), max(wall) - min(wall), median(p.extra_ttft_s for p in group),
            *(sum(p.meets(t) for p in group) for t in (99, 95, 90)),
        )


def main():
    pairs = list(load())
    for title, subset in [
        ("All rounds", pairs),
        ("Before reboot", [p for p in pairs if p.boot == 1]),
        ("After reboot", [p for p in pairs if p.boot == 2]),
        ("Five common rounds", [p for p in pairs if p.round <= 5 and p.gib in (158, 64, 32)]),
    ]:
        print(title)
        print("GiB  N  Wall%  Client%  Worst%  Spread(pp)  TTFT delta(s)  Hits at 99/95/90%")
        for row in summarize(subset):
            print("{:3}  {:1}  {:5.2f}  {:7.2f}  {:6.2f}  {:10.2f}  {:+13.2f}  {:2}/{:2}/{:2}".format(*row))
        print()
    print("Median wall speed retained after omitting one round at a time")
    for gib in sorted({p.gib for p in pairs}, reverse=True):
        wall = [p.wall_pct for p in pairs if p.gib == gib]
        if len(wall) >= 3:
            estimates = [median(wall[:i] + wall[i + 1:]) for i in range(len(wall))]
            print(f"{gib} GiB  {min(estimates):.2f}% to {max(estimates):.2f}%")
    print("Hits count individual pairs. See qualification.py for the full group decision.")


if __name__ == "__main__":
    main()
