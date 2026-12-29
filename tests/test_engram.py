"""No GPUs, real model files, cache changes or HTTP requests required."""

from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import engram as bench  # noqa: E402
import summarize_engram as analysis  # noqa: E402
import summarize_sweep as sweep  # noqa: E402


def sample(label, seed=1):
    item = {k: 0 for k in analysis.INTS + analysis.FLOATS}
    full = label == "full"
    size = 183.111 if full else 158
    return dict(
        item,
        label=label,
        clients=1,
        prompt=4096,
        output=512,
        seed=seed,
        output_hash="a" * 64,
        wall_s=4 if full else 5,
        wall_tps=128 if full else 102.4,
        decode_tps=160 if full else 150,
        ttft_ms=800 if full else 1600,
        before_gib=size,
        after_gib=size,
    )


class Comparison(unittest.TestCase):
    def test_published_measurements(self):
        folder = ROOT / "benchmarks"
        rows = list(analysis.load_csv(folder / "engram-epyc.csv"))
        results = list(analysis.summaries(rows))
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(results), 6)
        self.assertTrue(all(s["count"] == 3 for s in results))
        self.assertEqual(
            [round(s["wall_loss"], 2) for s in results if s["shape"][-1] == "158 first"], [2.48, 2.26, 2.09]
        )
        repeats = list(analysis.repeats(rows, analysis.load_csv(folder / "engram-repeat.csv")))
        self.assertEqual(len(repeats), 4)
        self.assertEqual(sum(r["same"] for r in repeats), 6)
        self.assertTrue(all(abs(r["change"]) < 0.2 for r in repeats))

    def test_order_separated(self):
        rows = [sample("158"), sample("full"), sample("full", 2), sample("158", 2)]
        rows[-1]["output_hash"] = "b" * 64
        a, b = analysis.summaries(rows)
        self.assertEqual(a["shape"][-1], "158 first")
        self.assertEqual(b["shape"][-1], "full first")
        self.assertEqual((a["equal"], b["equal"]), (1, 0))
        self.assertAlmostEqual(b["wall_loss"], 20)
        self.assertAlmostEqual(a["decode_loss"], 6.25)
        self.assertEqual(a["ttft_extra_ms"], 800)

    def test_control_has_same_workload_and_full_residency(self):
        rows = [sample("158"), sample("full")]
        control = dict(rows[1], output_hash="b" * 64)
        repeat = next(analysis.repeats(rows, [control]))
        self.assertEqual((repeat["same"], repeat["change"]), (0, 0))
        for fault in ([rows[0]], [control, control], [sample("full", 2)]):
            with self.assertRaises(ValueError):
                list(analysis.repeats(rows, fault))

    def test_roundtrip_csv(self):
        rows = [sample("158"), sample("full")]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "trials.csv"
            analysis.write_csv(f, rows)
            self.assertEqual(list(analysis.load_csv(f)), rows)
            with self.assertRaises(FileExistsError):
                analysis.write_csv(f, rows)

    def test_logs_exclude_unrelated_fields_and_reject_invalid_trials(self):
        import json

        row = sample("158")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "trials.jsonl"
            entry = dict(row, valid=True, output_hash=[row["output_hash"]], local_info="omit")
            f.write_text('{"stage":"158"}\n' + json.dumps(entry) + "\n")
            self.assertEqual(list(analysis.read_logs([f])), [row])
            f.write_text(json.dumps(dict(entry, valid=False)))
            with self.assertRaisesRegex(ValueError, "contaminated"):
                list(analysis.read_logs([f]))

    def test_reject_bad_pairs(self):
        full = sample("full")
        low = sample("158")
        for rows in ([], [full], [low, full, full], [low, sample("full", 2)]):
            with self.assertRaises(ValueError):
                analysis.pair_trials(rows)
        for key, fault in [
            ("prefix", 1),
            ("swap_out", 1),
            ("preempt", 1),
            ("before_gib", 162),
            ("wall_tps", 43),
            ("wall_s", float("nan")),
            ("output_hash", ""),
            ("label", "wrong"),
        ]:
            with self.assertRaises(ValueError):
                analysis.pair_trials([full, dict(low, **{key: fault})])

    def test_median_of_paired_losses(self):
        rows = []
        for seed, (baseline, slow) in enumerate([(100, 50), (110, 100), (300, 150)]):
            rows.extend(
                [
                    dict(sample("full", seed), wall_s=512 / baseline, wall_tps=baseline),
                    dict(sample("158", seed), wall_s=512 / slow, wall_tps=slow),
                ]
            )
        self.assertAlmostEqual(next(analysis.summaries(rows))["wall_loss"], 50)


class Sweep(unittest.TestCase):
    def test_published_sweep(self):
        rows = list(sweep.from_csv(ROOT / "benchmarks" / "engram-sweep.csv"))
        self.assertEqual(len(rows), 48)
        data = list(sweep.summarize(rows))
        self.assertEqual(len(data), 12)
        self.assertEqual([r["n"] for r in data], [3] * 6 + [1] * 6)
        self.assertTrue(all(s["matched"] == s["n"] and s["replay_reads"] == 0 for s in data))
        self.assertEqual(
            [round(s["loss"], 2) for s in data],
            [2.52, 3.76, 7.06, 5.29, 9.32, 8.09, 0.90, 3.26, 5.45, 8.07, 9.23, 13.17],
        )
        self.assertEqual(round(data[-1]["after"], 2), 1.81)

    def test_half_per_shard(self):
        self.assertEqual(sweep.LEVELS, tuple(reversed(bench.LEVELS)))
        for level in bench.LEVELS:
            amount = int(level) * bench.G // 2
            self.assertEqual(bench.boundaries(level), (amount, amount))
            with (
                patch.object(bench, "guard"),
                patch.object(bench.os, "posix_fadvise", create=True) as advise,
                patch.object(bench.os, "POSIX_FADV_DONTNEED", 4, create=True),
            ):
                tables = [SimpleNamespace(fd=i, end=end) for i, end in enumerate(bench.LIMITS)]
                bench.evict_tail(tables, level, {}, [])
                self.assertEqual(
                    [call.args for call in advise.call_args_list],
                    [(i, amount, end - amount, 4) for i, end in enumerate(bench.LIMITS)],
                )
        self.assertEqual(bench.boundaries("full"), bench.LIMITS)
        for bad in ("-1", "0", "184", "observe"):
            with self.assertRaises(RuntimeError):
                bench.boundaries(bad)

    def test_sweep_requires_consecutive_pairs(self):
        row = dict(sample("158"), label="64", before_gib=64, after_gib=64.3, nonfile_gib=30, swapped_gib=2)
        replay = dict(row, wall_tps=128, wall_s=4, ttft_ms=1000)
        result = next(sweep.summarize([row, replay]))
        self.assertAlmostEqual(result["loss"], 20)
        self.assertAlmostEqual(result["extra"], 600)
        for fault in (
            [row],
            [row, replay] * 2,
            [row, dict(replay, seed=2)],
            [row, dict(replay, label="32")],
            [row, dict(replay, before_gib=65)],
            [row, dict(replay, swapped_gib=-1)],
        ):
            with self.assertRaises(ValueError):
                list(sweep.summarize(fault))

    def test_accounting_excludes_regular_cache(self):
        def contents(p):
            if p.name == "cgroup":
                return "0::/user.slice/test"
            self.assertEqual(p.parent, Path("/sys/fs/cgroup/user.slice/test"))
            if p.name == "memory.stat":
                return (
                    f"anon {28 * bench.G}\nshmem {2 * bench.G}\nkernel {bench.G // 2}\nfile {10 * bench.G}\n"
                )
            return str(3 * bench.G)

        with patch.object(Path, "read_text", contents):
            self.assertEqual(bench.worker_memory(["123", "456"]), dict(nonfile_gib=30.5, swapped_gib=3))


class Guard(unittest.TestCase):
    def test_cache_changes_require_opt_in(self):
        with (
            patch.object(sys, "argv", ["engram", "--tables", "/unused", "--stage", "158"]),
            patch.object(bench, "open_tables") as opened,
            patch("sys.stderr"),
        ):
            with self.assertRaises(SystemExit):
                bench.main()
            opened.assert_not_called()

    def test_observation_does_not_stage(self):
        with (
            patch.object(bench, "guard"),
            patch.object(bench, "health", return_value=[200, 8]),
            patch.object(bench, "metrics"),
            patch.object(bench, "stage") as stage,
            patch("builtins.print"),
        ):
            bench.prepare([], "observe", None)
        stage.assert_not_called()

    def test_build_pauses_staging(self):
        with patch.object(bench, "build_active", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "Rust builds"):
                bench.guard({}, (), staging=True)

    @patch.object(bench, "build_active", return_value=False)
    def test_pressure_and_busy_engine(self, _build):
        healthy = (50, 8, 0, 0, 0, 0)
        idle = dict(
            num_requests_running=0,
            num_requests_waiting=0,
            request_success_total=1,
            prompt_tokens_total=100,
            generation_tokens_total=100,
        )
        with (
            patch.object(bench, "health", return_value=healthy) as health,
            patch.object(bench, "metrics", return_value=idle) as metrics,
        ):
            bench.guard(idle, healthy)
            for key in idle:
                metrics.return_value = dict(idle, **{key: idle[key] + 1})
                with self.assertRaises(RuntimeError):
                    bench.guard(idle, healthy)
            metrics.return_value = idle
            for pos, value in enumerate([15, 0.1, 1, 10, 15, 1]):
                now = list(healthy)
                now[pos] = value
                health.return_value = now
                with self.assertRaises(RuntimeError):
                    bench.guard(idle, healthy)
            health.return_value = (50, 8, 0, 10, 0, 0)
            bench.guard(idle, healthy, staging=True)

    def test_tail_only(self):
        tables = [
            SimpleNamespace(fd=i, end=end, mask=lambda lo, hi: b"") for i, end in enumerate(bench.LIMITS)
        ]
        with (
            patch.object(bench, "guard"),
            patch.object(bench, "health", return_value=[82, 6]),
            patch.object(bench, "host_room", return_value=124),
            patch.object(bench.os, "posix_fadvise", create=True) as advise,
            patch.object(bench.os, "POSIX_FADV_DONTNEED", 4, create=True),
            patch.object(bench, "ThreadPoolExecutor", side_effect=RuntimeError("done")),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "done"):
                for t in tables:
                    t.mapping = SimpleNamespace(madvise=lambda flag: None)
                bench.stage(tables, "158", {}, [], None)
            self.assertEqual(advise.call_count, 2)
            for i, call in enumerate(advise.call_args_list):
                self.assertEqual(call.args, (i, 79 * bench.G, bench.LIMITS[i] - 79 * bench.G, 4))

    def test_insufficient_free_pages_stops_before_warmup(self):
        tables = [SimpleNamespace(mask=lambda lo, hi: bytes(bench.G // bench.PAGE))]
        with (
            patch.object(bench, "host_room", return_value=124),
            patch.object(bench, "health", return_value=[82, 4.5]),
            patch.object(bench, "ThreadPoolExecutor") as pool,
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "free pages"):
                bench.stage(tables, "full", {}, [], None)
            pool.assert_not_called()

    def test_headroom_without_holder(self):
        with patch.object(bench, "health", return_value=[180]):
            with self.assertRaises(RuntimeError):
                bench.host_room(None, "full")
            self.assertEqual(bench.host_room(None, "158"), 0)


if __name__ == "__main__":
    unittest.main()
