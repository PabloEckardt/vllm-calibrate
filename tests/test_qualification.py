"""In-memory observations, fake clocks and local fixtures only."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import qualification as q  # noqa: E402
import qualification_live as live  # noqa: E402
import engram as bench  # noqa: E402


def result(job, speed=100):
    return dict(
        event="result",
        label=job.level,
        kind=job.kind,
        phase=job.phase,
        seed=job.seed,
        valid=True,
        preempt=0,
        swap_out=0,
        prefix=0,
        clients=job.clients,
        prompt=job.k * 1024,
        before_gib=bench.residency_goal(job.level),
        wall_tps=speed,
        decode_tps=150,
        ttft_ms=2000,
        gap95_ms=25,
        gap99_ms=27,
        reads_mib=10,
        recalled=job.clients,
        join_ttft_ms=100,
        incumbent_p99_ms=50,
    )


class Adaptive(unittest.TestCase):
    def test_footprints(self):
        self.assertEqual(q.levels(q.FULL), ["full", "158", "128", "96", "64", "32", "16", "8", "1"])
        self.assertEqual(q.levels(35), ["35", "32", "26", "16", "8", "1"])
        for i in range(1, 184):
            points = q.levels(i)
            self.assertEqual(points[0], str(i))
            self.assertEqual(len(points), len(set(points)))
            self.assertTrue(all(sum(bench.boundaries(p)) <= i * bench.G for p in points))
        with self.assertRaises(ValueError):
            q.levels(0.9)

    def test_documented_levels(self):
        doc = (Path(__file__).resolve().parents[1] / "benchmarks" / "qualification.md").read_text()
        for size in (64, 96, 128, 160, 192, 256):
            cap = q.Room(size, size - 45, 0, size - 45, 0).ceiling(16)
            text = ", ".join("183.11" if x == "full" else x for x in q.levels(cap))
            self.assertIn(f"| {size} | {text.split(',')[0]} | {text} |", doc)

    def test_room_limits(self):
        # Linux already includes reclaimable pages in MemAvailable.
        room = q.Room(251, 48, 158, 32, 158, 4)
        self.assertEqual(room.ceiling(16), q.FULL)
        self.assertEqual(room.ceiling(16, 128), 63)
        self.assertEqual(room.ceiling(16, 512), q.FULL)
        self.assertEqual(q.Room(251, 80, 20, 8, 32).ceiling(16), 36)
        self.assertEqual(q.Room(251, 100, 1, 60, 32, 0, 20).ceiling(16), 36)
        self.assertEqual(q.Room(128, 28, 1, 20, 16, 2).ceiling(24), 3)
        for reserve in [15, float("nan")]:
            with self.assertRaises(ValueError):
                room.ceiling(reserve)
        with self.assertRaises(ValueError):
            q.Room(128, 90, 72, 6, 42).ceiling(16)

    def test_parent_cgroup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            membership = root / "group"
            membership.write_text("0::/a/b\n")
            (root / "a/b").mkdir(parents=True)
            for path, limit in [(root / "a", 40), (root / "a/b", 80)]:
                (path / "memory.current").write_text(str(10 * bench.G))
                (path / "memory.max").write_text("max")
                (path / "memory.high").write_text(str(limit * bench.G))
            self.assertEqual(live.group_spare(root, membership), 30)

    def test_no_live_actions_without_explicit_permissions(self):
        with (
            patch.object(live, "execute") as run,
            patch.object(bench, "api") as api,
            patch.object(bench, "open_tables") as tables,
        ):
            buf = io.StringIO()
            with patch.object(sys, "argv", ["q", "--ram-gib", "128"]), contextlib.redirect_stdout(buf):
                q.main()
            self.assertIn("67.00 GiB", buf.getvalue())
            self.assertIn("full table untested", buf.getvalue())
            with patch.object(sys, "argv", ["q", "--execute"]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    q.main()
            run.assert_not_called()
            api.assert_not_called()
            tables.assert_not_called()


class Budget(unittest.TestCase):
    def test_schedule_with_synthetic_clock(self):
        self.assertEqual((q.TOTAL, q.STOP), (43200, 39600))
        for cap in (q.FULL, 67, 26, 4):
            points = q.levels(cap)
            rows = []
            now = [1800]

            def run(job, cutoff):
                now[0] += job.estimate()
                self.assertLessEqual(now[0], cutoff)
                self.assertLessEqual(cutoff, q.STOP)
                self.assertIn(job.level, points)
                return result(job, 100 if job.level == points[0] else 92)

            q.schedule(points, rows, lambda: now[0], run, lambda *_: None)
            self.assertEqual(set(r["label"] for r in rows), set(points))
            self.assertEqual({r["phase"] for r in rows}, {"screen", "long", "quad", "join", "repeat"})
            for work in ((256, 4, "fresh"), (256, 4, "join"), (4, 1, "replay")):
                self.assertIn((work, points[0]), q.comparisons(rows, points[0]))
            self.assertIn("Wall t/s", q.report(rows, points[0]))

    def test_no_borrowing_restoration_time(self):
        q.schedule(["8", "1"], [], lambda: q.STOP, lambda *_: self.fail("late trial"), lambda *_: None)
        with self.assertRaisesRegex(RuntimeError, "Reference"):
            q.schedule(["8", "1"], [], lambda: 0, lambda *_: None, lambda *_: None)

    def test_shortlist(self):
        points = q.levels(q.FULL)
        rows = [
            result(q.Job("screen", level, 2, 4, 1), speed)
            for level, speed in [("full", 100), ("128", 99), ("64", 96), ("8", 90), ("1", 82)]
        ]
        self.assertEqual(q.shortlist(points, rows, "repeat"), ["full", "8"])
        self.assertIn("8", q.shortlist(points, rows, "long"))
        self.assertEqual(q.shortlist(points, rows, "quad"), ["full", "158", "64", "32"])

    def test_qualification_requires_matched_clean_correct_rounds(self):
        rows = [
            result(q.Job("quad", level, i, 256, 4), speed)
            for i in range(3)
            for level, speed in [("64", 100), ("32", 95)]
        ]
        text = q.report(rows, "64")
        self.assertIn("Partial reference", text)
        self.assertIn("95% of reference wall throughput — 32.00", text)
        self.assertIn("99% of reference wall throughput — insufficient", text)
        for sample in (rows[:-1], rows[:-1] + [dict(rows[-1], recalled=3)]):
            self.assertNotIn("— 32.00", q.report(sample, "64"))
        self.assertNotIn("— 32.00", q.report(rows, "64", complete=False))
        for invalid in (rows + [rows[0]], [dict(rows[1], swap_out=1)]):
            with self.assertRaises(ValueError):
                q.report(invalid, "64")

    def test_join_after_three_active_streams(self):
        trace = []
        ready = threading.Event()

        def pretend(tokens, limit, barrier, timeout, first, key):
            barrier.wait(timeout=2)
            if tokens == 3:
                self.assertEqual(set(trace), {0, 1, 2})
                ready.set()
                return 3, [5, 6], 7, "mock", True
            trace.append(tokens)
            first.set()
            self.assertTrue(ready.wait(2))
            return 0, [1, 4], 5, "mock", True

        with patch.object(bench, "request", side_effect=pretend):
            self.assertEqual(len(bench.streams(range(4), [8192] * 3 + [1024], 2, True, [None] * 4)), 4)

    def test_synthetic_join_counters_and_pause(self):
        def counts(n):
            return dict(
                num_requests_running=0,
                num_requests_waiting=0,
                request_success_total=4 * n,
                prompt_tokens_total=(3 * 4096 + 262144) * n,
                generation_tokens_total=(3 * 8192 + 1024) * n,
                num_preemptions_total=0,
                prefix_cache_hits_total=0,
                spec_decode_num_draft_tokens_total=0,
                spec_decode_num_accepted_tokens_total=0,
            )

        mock_rows = [(0, [1, 2, 5], 6, "x", True)] * 3 + [(3, [7, 8], 9, "x", True)]
        with (
            patch.object(bench, "guard"),
            patch.object(bench, "health", return_value=(100, 50, 0, 0, 0, 1)),
            patch.object(bench, "report_residency", return_value=q.FULL),
            patch.object(bench, "metrics", side_effect=[counts(0), counts(1)]),
            patch.object(bench, "prompt", return_value=[1]),
            patch.object(bench, "workers", return_value={"mock": 0}),
            patch.object(bench, "worker_memory", return_value={}),
            patch.object(bench, "build_active", return_value=False),
            patch.object(bench, "streams", return_value=mock_rows),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            r = bench.measure([], 10, 262144, 1024, 4, "full", variant="test", mixed=True)
        self.assertEqual(r["incumbent_max_ms"], 3000)
        self.assertEqual(r["join_ttft_ms"], 4000)
        self.assertAlmostEqual(r["wall_tps"], (3 * 8192 + 1024) / 9, places=3)
        self.assertEqual(r["recalled"], 4)

    def test_session_cleanup_on_synthetic_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp)
            (engine / "work").mkdir()
            (engine / "work" / "localllm-fitq.lock").touch()
            (engine / "e2_lock_session.py").touch()
            args = SimpleNamespace(
                engine_dir=engine, tables=engine, out=engine / "reports", reserve_gib=16, ram_gib=None, seed=7
            )
            saved = Path.read_text

            def read(path, *a, **kw):
                if str(path) == "/proc/777/maps":
                    return "1 2 3 4 5 /example"
                return saved(path, *a, **kw)

            table = SimpleNamespace(f=SimpleNamespace(name="/example"))
            with (
                patch.object(live.sys, "platform", "linux"),
                patch.object(Path, "read_text", read),
                patch.object(bench, "api") as api,
                patch.object(bench, "open_tables", return_value=[table]),
                patch.object(bench, "workers", return_value={"mock": 0}),
                patch.object(bench, "health"),
                patch.object(bench, "guard"),
                patch.object(bench, "metrics"),
                patch.object(live, "snapshot", return_value=q.Room(240, 50, 158, 26, 158)),
                patch.object(live, "owner", return_value=(777, "mock")),
                patch.object(live, "helper"),
                patch.object(live, "recovery", side_effect=[True, False]),
                patch.object(bench, "verified_hold", return_value=1),
                patch.object(live.time, "sleep"),
                patch.object(live, "restore", return_value=dict(event="restored")) as restore,
                patch.object(q, "schedule", side_effect=KeyboardInterrupt),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                api.return_value.__enter__.return_value = io.BytesIO(
                    json.dumps({"data": [{"id": bench.MODEL}]}).encode()
                )
                with self.assertRaises(KeyboardInterrupt):
                    live.execute(args, q)
            restore.assert_called_once()
            self.assertIn("Qualification withheld", (args.out / "report.md").read_text())
            logs = [
                json.loads(line)["event"]
                for line in (args.out / "observations.jsonl").read_text().splitlines()
            ]
            self.assertEqual(logs, ["plan", "interrupted", "restored"])

    def test_restore_checks_owner_and_recovers_after_failed_warmup(self):
        args = SimpleNamespace(engine_dir=Path("/example"))
        with (
            patch.object(live, "owner", return_value=(5, "s")),
            patch.object(live, "helper") as helper,
            patch.object(live, "bounded", side_effect=TimeoutError),
            patch.object(live, "recovery", side_effect=[False, True]),
            patch.object(bench, "verified_hold", return_value=158),
            patch.object(bench, "api") as api,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            api.return_value.__enter__.return_value.status = 200
            with self.assertRaisesRegex(RuntimeError, "Owner changed"):
                live.restore(q, args, [], None, (7, "s"), 158, True, 1e12)
            helper.assert_not_called()
            r = live.restore(q, args, [], None, (5, "s"), 158, True, 1e12)
            self.assertEqual([c.args[2] for c in helper.call_args_list], ["lock", "resume"])
            self.assertEqual(r["held_gib"], 158)


if __name__ == "__main__":
    unittest.main()
