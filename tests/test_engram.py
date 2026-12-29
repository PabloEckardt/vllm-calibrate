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
