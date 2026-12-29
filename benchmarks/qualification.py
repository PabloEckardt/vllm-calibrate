#!/usr/bin/env python3
"""Plan, explicitly run, or summarize a budgeted FitQ RAM qualification."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engram as bench  # noqa: E402

FULL = bench.residency_goal("full")
# Incremental budgets. Unused time carries forward, never into teardown.
PHASES = (
    ("setup", 30, "Verify service, holder and RAM headroom"),
    ("screen", 90, "All levels, 4K–32K, one and four clients, replay control"),
    ("long", 120, "64K and 128K on shortlisted levels"),
    ("quad", 300, "Four independent 256K clients first, then solo 256K"),
    ("join", 60, "Three streaming clients plus a 256K arrival"),
    ("repeat", 60, "Repeat the closest decision on independent inputs"),
    ("restore", 60, "Restore and verify the original policy, write report"),
)
TOTAL = sum(m for _, m, _ in PHASES) * 60
STOP = TOTAL - PHASES[-1][1] * 60
TARGETS = (0.99, 0.95, 0.90)
# Demonstration limits relative to the reference. The survey tool's trial scorer
# uses the same first-token and p95 limits.
MAX_TTFT = 1.15
MAX_GAP95 = 1.10
MAX_GAP99 = 1.50
MIN_PAIRS = 3
# Live planning keeps this much spare so small memory changes cannot evict the reference level.
HEADROOM = 2


@dataclass(frozen=True)
class Room:
    total: float
    available: float
    held: float
    free: float
    resident: float
    swap: float = 0
    group_spare: float = math.inf

    def ceiling(self, reserve, ram=None, spare=0):
        """Only verified protected pages are added back to MemAvailable."""
        if not all(
            math.isfinite(x) and x >= 0
            for x in (self.total, self.available, self.held, self.free, self.resident, self.swap, reserve)
        ):
            raise ValueError("Invalid memory counters")
        if (
            self.held > self.resident + 0.05
            or self.available > self.total
            or self.free > self.available
            or reserve < 16
        ):
            raise ValueError("Inconsistent memory accounting or reserve below 16 GiB")
        if math.isnan(self.group_spare) or self.group_spare < 0:
            raise ValueError("Invalid cgroup headroom")
        if ram is not None and (not math.isfinite(ram) or ram <= 0):
            raise ValueError("Invalid installed RAM target")
        # Project the host's observed non-reclaimable use onto a smaller RAM budget.
        deduction = max(0, self.total - ram) if ram is not None else 0
        return max(
            0,
            min(
                FULL,
                self.available + self.held - self.swap - reserve - deduction - spare,
                self.resident + self.free - 4 - spare,
                self.resident + self.group_spare - reserve - spare,
            ),
        )


def level_for(cap):
    if cap >= FULL:
        return "full"
    if cap < 1:
        raise ValueError("No safe Engram level fits. Defer the study.")
    return str(math.floor(cap))


def levels(cap):
    top = level_for(cap)
    points = {top, *(x for x in bench.LEVELS if int(x) <= cap)}
    if cap < 8:
        points.update(str(value) for value in range(1, int(cap) + 1))
    elif cap < 96:
        for fraction in (0.25, 0.5, 0.75):
            value = int(cap * fraction)
            if value >= 1 and all(abs(value - int(x)) > max(1, value * 0.05) for x in points):
                points.add(str(value))
    return sorted(points, key=bench.residency_goal, reverse=True)


def describe(cap):
    points = levels(cap)
    heading = "full table" if points[0] == "full" else "largest feasible reference, full table untested"
    lines = [
        "12-hour FitQ study",
        f"Starting footprints (GiB): {', '.join('183.11' if x == 'full' else x for x in points)}",
        f"Reference: {bench.residency_goal(points[0]):.2f} GiB ({heading})",
    ]
    if len(points) < 2:
        lines.append("Only one level fits. Defer comparative testing.")
    for phase, minutes, detail in PHASES:
        lines.append(f"{phase:9} {minutes:3} min  {detail}")
    return "\n".join(lines)


def shape(row):
    return (row["prompt"] // 1024, row["clients"], row["kind"])


def comparisons(rows, reference):
    """Pair only the same phase, input shape, seed and exposure class."""
    groups = defaultdict(dict)
    for row in rows:
        key = (shape(row), row["phase"], row["seed"])
        if (
            not row.get("valid")
            or any(row[k] for k in ("prefix", "preempt", "swap_out"))
            or not math.isfinite(row["wall_tps"])
            or row["wall_tps"] <= 0
            or not math.isfinite(row["before_gib"])
            or abs(row["before_gib"] - bench.residency_goal(row["label"])) >= 0.05
        ):
            raise ValueError("Unsafe or invalid observation")
        if row["label"] in groups[key]:
            raise ValueError("Duplicate observation")
        groups[key][row["label"]] = row
    paired = defaultdict(list)
    for (work, _, _), group in groups.items():
        if reference in group:
            for level, row in group.items():
                paired[work, level].append((row, group[reference]))
    return paired


def ratio(pairs, field="wall_tps"):
    return median(a[field] / b[field] for a, b in pairs)


def stream_tps(row):
    """Typical client's generation rate, free of time spent waiting for its own first token."""
    return median(row["per_client_tps"])


def verdict(pairs, target):
    """Explain whether one level meets one target. Only "pass" is a decision."""
    if len(pairs) < MIN_PAIRS:
        return f"needs {MIN_PAIRS} pairs"
    if not all(a["recalled"] == a["clients"] and b["recalled"] == b["clients"] for a, b in pairs):
        return "recall miss"
    failed = []
    if ratio(pairs) < target:
        failed.append("wall")
    if median(stream_tps(a) / stream_tps(b) for a, b in pairs) < target:
        failed.append("stream")
    for name, field, limit in (
        ("first token", "ttft_ms", MAX_TTFT),
        ("p95 pause", "gap95_ms", MAX_GAP95),
        ("p99 pause", "gap99_ms", MAX_GAP99),
    ):
        if ratio(pairs, field) > limit:
            failed.append(name)
    if failed:
        return "fail: " + ", ".join(failed)
    # Levels use different filler. A 1% question needs pairs that agree within 1%.
    speeds = [a["wall_tps"] / b["wall_tps"] for a, b in pairs]
    if max(speeds) - min(speeds) > 1 - target + 1e-9:
        return "too noisy"
    return "pass"


def shortlist(points, rows, phase):
    if phase == "screen":
        return points
    paired = comparisons(rows, points[0])
    # Prefer the slowest relative result across comparable shapes.
    scores = {}
    for (work, level), pairs in paired.items():
        if work[2] == "fresh" and level != points[0]:
            scores[level] = min(scores.get(level, math.inf), ratio(pairs))
    anchors = [x for x in points if x in (points[0], "158", "64", "32")]
    ranking = sorted(
        (x for x in points[1:] if x in scores), key=lambda x: (abs(scores[x] - 0.9), bench.residency_goal(x))
    )
    fallback = [points[len(points) // 2], points[-1]]
    if phase in ("repeat", "join"):
        # Spend the last hour resolving a practical cutoff. Prefer a setting
        # which already has matched four-agent data and can reach three pairs.
        if phase == "repeat":
            quad = {
                level: items
                for (work, level), items in paired.items()
                if work == (256, 4, "fresh") and level != points[0]
            }
            ranking = (
                sorted(
                    quad,
                    key=lambda level: (
                        len(quad[level]) != 2,
                        min(abs(ratio(quad[level]) - target) for target in TARGETS),
                        len(quad[level]),
                    ),
                )
                or ranking
            )
        choices = [points[0], *ranking, *fallback]
        if phase == "join" and "158" in points:
            choices.insert(1, "158")
        return list(dict.fromkeys(choices))[: 2 if phase == "repeat" else 3]
    cross = [x for x in ranking if x not in anchors]
    selected = list(dict.fromkeys(anchors + cross[:1] + fallback + cross[1:] + list(points)))
    n = max(len(anchors), min(4, len(points)))
    if phase == "long":
        n = min(5, len(points))
    return sorted(selected[:n], key=bench.residency_goal, reverse=True)


@dataclass(frozen=True)
class Job:
    phase: str
    level: str
    seed: int
    k: int
    clients: int
    kind: str = "fresh"
    attempt: int = 0

    def estimate(self):
        # Includes tokenization, accounting and a margin for a long prefill.
        if self.kind == "join":
            return 820
        return 22 + math.ceil(self.clients * (self.k * 1.08 + 5))


def shapes(phase, r):
    if phase == "screen":
        return [(4, 1, "fresh"), (4, 1, "replay"), (16, 1, "fresh"), (32, 4, "fresh")]
    if phase == "long":
        return [(64, 1, "fresh"), (128, 4, "fresh")] if r % 2 == 0 else [(64, 4, "fresh"), (128, 1, "fresh")]
    if phase == "join":
        return [(256, 4, "join")]
    if phase == "quad" and r == 1:
        return [(256, 4, "fresh"), (256, 1, "fresh")]
    return [(256, 4, "fresh")]


def staging(level, previous):
    """Estimated seconds to reach a level. An unknown starting point counts as empty."""
    if level == previous:
        return 0
    start = bench.residency_goal(previous) if previous else 0
    return 20 + 1.35 * max(0, bench.residency_goal(level) - start)


def schedule(points, rows, now, run, skip, *, done=lambda phase: None, settle=lambda level=None: None):
    """Use cumulative deadlines. Never start a batch on borrowed recovery time.

    A discarded trial is retried once with new filler. Trials which could no
    longer be matched with the reference in their round are skipped. ``settle``
    waits for a quiet host, and for enough room when given a level.
    """
    reference = points[0]
    cutoff = PHASES[0][1] * 60
    previous = None
    for phase, minutes, _ in PHASES[1:-1]:
        cutoff += minutes * 60
        selected = shortlist(points, rows, phase)
        for r in range(50):
            count = 0
            # Reverse level order each round. Alternate which end sees a new task first.
            order = selected if r % 2 == 0 else selected[::-1]
            if phase == "quad" and r >= 3:
                # After three passes, include the adaptive long-context finalist.
                extras = [p for p in shortlist(points, rows, "long") if p not in selected]
                order = [reference, *extras, *[p for p in order if p != reference]]
            seed = round_index(phase, r)
            measured = defaultdict(set)
            lost = set()
            for level in order:
                for work in shapes(phase, r):
                    k, clients, kind = work
                    job = Job(phase, level, seed, k, clients, kind)
                    if kind == "replay" and not (
                        rows
                        and rows[-1].get("seed") == seed
                        and rows[-1]["label"] == level
                        and shape(rows[-1]) == (k, clients, "fresh")
                    ):
                        continue
                    # A partial round may never compare against a different baseline seed.
                    if work in lost:
                        skip(job, "no reference")
                        continue
                    reason = "budget"
                    short = None
                    for attempt in range(2):
                        job = Job(phase, level, seed, k, clients, kind, attempt)
                        settle(short)
                        cost = staging(level, previous) + job.estimate()
                        # Reserve time for the other half of the first pair too.
                        partner = 0
                        if level != reference and reference not in measured[work]:
                            partner = staging(reference, level) + job.estimate()
                        elif level == reference and not measured[work] and len(order) > 1:
                            partner = 20 + job.estimate()
                        if now() + cost + partner > cutoff:
                            skip(job, reason)
                            break
                        try:
                            # Overruns borrow from later phases, never from recovery.
                            row = run(job, min(STOP, now() + 1.5 * cost + 60))
                        except bench.Discard as exc:
                            reason = f"discarded: {str(exc).strip().splitlines()[-1]}"
                            skip(job, reason)
                            previous = None
                            # A replay needs its own first exposure, so it cannot use new filler.
                            if kind == "replay":
                                break
                            continue
                        if row is None:
                            skip(job, "headroom")
                            if level != reference:
                                break
                            if attempt:
                                raise RuntimeError(
                                    "Reference no longer fits. Stopping before changing baseline."
                                )
                            # Give a brief dip in free memory time to pass.
                            reason, short, previous = "headroom", level, None
                            continue
                        rows.append(row)
                        measured[work].add(level)
                        previous = level
                        count += 1
                        break
                    if level == reference and reference not in measured[work]:
                        lost.add(work)
            if not count:
                break
        done(phase)


def round_index(phase, r):
    return 1000 * (1 + next(i for i, p in enumerate(PHASES) if p[0] == phase)) + r


def report(rows, reference, *, complete=True, phases=None, restored=True):
    """Summarize all pairs. After an early stop, decide only from finished phases."""
    pairs = comparisons(rows, reference)
    finished = {p for p, *_ in PHASES} if complete else set(phases or ())
    decidable = comparisons([r for r in rows if r["phase"] in finished], reference)
    quad = {
        level: items
        for (work, level), items in decidable.items()
        if work == (256, 4, "fresh") and level != reference
    }
    out = [
        f"# FitQ results relative to {bench.residency_goal(reference):.2f} GiB",
        "Completed run"
        if complete
        else (
            f"Stopped early. Decisions use only finished phases: {', '.join(p for p, *_ in PHASES if p in finished)}."
            if quad
            else "Stopped early, before the four-client 256K phase finished. Qualification withheld."
        ),
        "Full table reference"
        if reference == "full"
        else "Partial reference. Full table performance is unknown.",
        *(
            ()
            if restored
            else ("**The original protection was not restored. Inspect the live session first.**",)
        ),
        "",
        "Input | Clients | Trial | GiB | Pairs | Wall t/s | Client t/s | Paired loss | Loss range | TTFT s | p95 / p99 gap ms | Reads MiB | Recall",
        "---|---:|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:",
    ]
    for (work, level), items in sorted(
        pairs.items(), key=lambda x: (x[0][0], -bench.residency_goal(x[0][1]))
    ):

        def mid(field):
            return median(a[field] for a, _ in items)

        losses = [100 * (1 - a["wall_tps"] / b["wall_tps"]) for a, b in items]
        recall = sum(a["recalled"] for a, _ in items)
        p, c, kind = work
        out.append(
            f"{p}K | {c} | {kind} | {bench.residency_goal(level):.2f} | {len(items)} | "
            f"{mid('wall_tps'):.2f} | {median(stream_tps(a) for a, _ in items):.2f} | {median(losses):+.2f}% | "
            f"{min(losses):+.2f} to {max(losses):+.2f}% | {mid('ttft_ms') / 1000:.2f} | "
            f"{mid('gap95_ms'):.1f} / {mid('gap99_ms'):.1f} | {mid('reads_mib'):.1f} | {recall}/{len(items) * c}"
        )
        if kind == "join":
            out.append(
                f"↳ join | | | | | | | | | {mid('join_ttft_ms') / 1000:.2f} | incumbent p99 {mid('incumbent_p99_ms'):.1f} | |"
            )
    out.extend(
        [
            "",
            f"Unpaired observations excluded: {len(rows) - sum(map(len, pairs.values()))}.",
            "",
            "## Four-client 256K screening decisions",
            "",
        ]
    )
    if quad:
        ordered = sorted(quad, key=bench.residency_goal, reverse=True)
        results = {t: {level: verdict(quad[level], t) for level in ordered} for t in TARGETS}
        out.append("GiB | Pairs | " + " | ".join(f"{t:.0%}" for t in TARGETS))
        out.append("---:|---:|" + "|".join("---" for _ in TARGETS))
        for level in ordered:
            cells = " | ".join(results[t][level] for t in TARGETS)
            out.append(f"{bench.residency_goal(level):.2f} | {len(quad[level])} | {cells}")
        out.append("")
        for t in TARGETS:
            passing = [bench.residency_goal(level) for level in ordered if results[t][level] == "pass"]
            line = f"- {t:.0%} target: " + (
                f"{min(passing):.2f} GiB is the smallest passing footprint" if passing else "no decision"
            )
            if passing and any(
                results[t][level].startswith("fail") and bench.residency_goal(level) > min(passing)
                for level in ordered
            ):
                line += ". A larger footprint failed, so treat this as noise until repeated"
            out.append(line)
        out.append(
            f"\nA pass needs {MIN_PAIRS} matched pairs with every key recalled, wall and per-client generation "
            f"speed at the target, first token within {MAX_TTFT:.0%}, p95 pause within {MAX_GAP95:.0%} and p99 "
            f"pause within {MAX_GAP99:.0%} of the reference. Paired wall speeds must also agree to within the "
            "loss being judged."
        )
    else:
        out.append("No decision. No finished phase has matched four-client 256K trials.")
    if rows and all("nonfile_gib" in r and "swapped_gib" in r for r in rows):
        out.extend(
            [
                "",
                "## Memory observed at request boundaries",
                "",
                f"Maximum container memory outside regular file cache: {max(r['nonfile_gib'] for r in rows):.2f} GiB. "
                f"Maximum existing swap: {max(r['swapped_gib'] for r in rows):.2f} GiB. "
                "These samples exclude transient peaks. Startup and other processes need separate headroom.",
            ]
        )
    out.append(
        "\nThese are observed medians and ranges. Recheck workload quality, pauses, memory pressure and startup separately before changing policy."
    )
    return "\n".join(out) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--ram-gib", type=float, help="Project a smaller installed RAM budget, never enlarge the live budget"
    )
    cli.add_argument(
        "--overhead-gib",
        type=float,
        default=None,
        help="Offline host usage excluding lookup rows (default 45 GiB)",
    )
    cli.add_argument("--reserve-gib", type=float, default=16)
    cli.add_argument("--seed", type=int, default=1, help="Reproducible background data seed")
    cli.add_argument("--report", type=Path, help="Offline analysis of an existing observations JSONL")
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--allow-cache-change", action="store_true")
    cli.add_argument("--allow-session-adjustment", action="store_true")
    for name in ("tables", "engine-dir", "out"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    if args.report:
        if args.execute:
            cli.error("Cannot execute during offline analysis")
        with args.report.open(encoding="utf8") as stream:
            lines = [line for line in stream if line.strip()]
        try:
            json.loads(lines[-1])
        except (IndexError, ValueError):
            # A killed runner can leave one partial line.
            lines = lines[:-1]
        if not lines:
            cli.error("No complete records")
        header, *records = map(json.loads, lines)
        rows = [r for r in records if r["event"] == "result"]
        events = {r["event"] for r in records}
        phases = [r["phase"] for r in records if r["event"] == "phase"]
        print(
            report(
                rows,
                header["reference"],
                complete={"restored", "finished"} <= events,
                phases=phases,
                restored="restored" in events,
            )
        )
    elif not args.execute:
        total = args.ram_gib if args.ram_gib is not None else 251.5
        overhead = args.overhead_gib if args.overhead_gib is not None else 45
        if not math.isfinite(overhead) or overhead < 0:
            cli.error("Invalid host overhead")
        try:
            print("Offline projection only")
            print(describe(Room(total, total - overhead, 0, total - overhead, 0).ceiling(args.reserve_gib)))
        except ValueError as exc:
            cli.error(str(exc))
    else:
        if (
            not args.allow_cache_change
            or not args.allow_session_adjustment
            or args.overhead_gib is not None
            or not all(p and p.is_absolute() for p in (args.tables, args.engine_dir, args.out))
        ):
            cli.error(
                "Execution requires both permissions and absolute --tables, --engine-dir and --out paths"
            )
        from qualification_live import execute

        execute(args, sys.modules[__name__])


if __name__ == "__main__":
    main()
