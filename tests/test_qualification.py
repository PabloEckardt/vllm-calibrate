"""In-memory observations, fake clocks and local fixtures only."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import json
import os
import signal
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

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
        per_client_tps=[40] * job.clients,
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
            at = [None]

            def run(job, limit):
                now[0] += q.staging(job.level, at[0]) + job.estimate()
                at[0] = job.level
                self.assertLessEqual(now[0], limit)
                self.assertLessEqual(limit, q.STOP)
                self.assertIn(job.level, points)
                return result(job, 100 if job.level == points[0] else 92)

            q.schedule(points, rows, lambda: now[0], run, lambda *_: None)
            self.assertEqual(set(r["label"] for r in rows), set(points))
            self.assertEqual({r["phase"] for r in rows}, {"screen", "long", "quad", "join", "repeat"})
            for work in ((256, 4, "fresh"), (256, 4, "join"), (4, 1, "replay")):
                self.assertIn((work, points[0]), q.comparisons(rows, points[0]))
            self.assertIn("Wall t/s", q.report(rows, points[0]))
            quad = [n for (work, _), n in q.comparisons(rows, points[0]).items() if work == (256, 4, "fresh")]
            self.assertGreaterEqual(sum(len(n) >= q.MIN_PAIRS for n in quad), min(3, len(points)))

    def test_no_borrowing_restoration_time(self):
        q.schedule(["8", "1"], [], lambda: q.STOP, lambda *_: self.fail("late trial"), lambda *_: None)
        with self.assertRaisesRegex(RuntimeError, "Reference"):
            q.schedule(["8", "1"], [], lambda: 0, lambda *_: None, lambda *_: None)

    def run_schedule(self, outcome, points=("8", "1")):
        """Drive the scheduler with a fake clock. ``outcome`` may raise for a job."""
        rows, skips, phases, jobs, now = [], [], [], [], [1800]

        def run(job, limit):
            jobs.append(job)
            now[0] += 20 + job.estimate()
            outcome(job)
            return result(job)

        q.schedule(
            list(points), rows, lambda: now[0], run, lambda j, r: skips.append((j, r)), done=phases.append
        )
        return rows, skips, phases, jobs

    def test_one_disturbed_trial_is_retried_with_new_filler(self):
        failed = []

        def once(job):
            if job.phase == "quad" and job.level == "1" and not failed:
                failed.append(job)
                raise bench.Unsettled("swap activity")

        rows, skips, phases, jobs = self.run_schedule(once)
        self.assertEqual(phases, ["screen", "long", "quad", "join", "repeat"])
        retry = jobs[jobs.index(failed[0]) + 1]
        self.assertEqual((retry.level, retry.seed, retry.attempt), ("1", failed[0].seed, 1))
        self.assertIn("discarded: swap activity", [r for _, r in skips])
        self.assertGreaterEqual(len(q.comparisons(rows, "8")[(256, 4, "fresh"), "1"]), 3)

    def test_no_trials_without_a_possible_reference(self):
        def broken(job):
            if job.phase == "screen" and job.level == "8" and job.seed == 2000 and job.k == 16:
                raise bench.Discard("deadline")

        rows, skips, _, jobs = self.run_schedule(broken)
        self.assertIn(("1", 16, "no reference"), [(j.level, j.k, r) for j, r in skips])
        self.assertFalse([j for j in jobs if (j.seed, j.level, j.k) == (2000, "1", 16)])
        # Every four-client 256K observation belongs to a pair.
        quad = [r for r in rows if q.shape(r) == (256, 4, "fresh")]
        self.assertEqual(len(quad), 2 * len({(r["phase"], r["seed"]) for r in quad}))

    def test_brief_dip_waits_before_abandoning_reference(self):
        answers = [None]
        waits = []
        now = [1800]

        def run(job, limit):
            now[0] += 20 + job.estimate()
            return answers.pop() if answers else result(job)

        rows = []
        q.schedule(["8", "1"], rows, lambda: now[0], run, lambda *_: None, settle=waits.append)
        self.assertEqual(waits[:2], [None, "8"])
        self.assertTrue(rows)

    def test_slow_trial_never_borrows_restoration_time(self):
        limits = []

        def run(job, limit):
            limits.append(limit)
            raise bench.Discard("Trial deadline reached")

        q.schedule(["8", "1"], [], lambda: q.STOP - 2400, run, lambda *_: None)
        self.assertTrue(limits)
        self.assertLessEqual(max(limits), q.STOP)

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
        self.assertIn("95% target: 32.00 GiB", text)
        self.assertIn("99% target: no decision", text)
        for sample in (rows[:-1], rows[:-1] + [dict(rows[-1], recalled=3)]):
            self.assertNotIn("32.00 GiB is", q.report(sample, "64"))
        self.assertIn("withheld", q.report(rows, "64", complete=False))
        self.assertNotIn("32.00 GiB is", q.report(rows, "64", complete=False, phases=["screen", "long"]))
        early = q.report(rows, "64", complete=False, phases=["screen", "long", "quad"], restored=False)
        self.assertIn("Stopped early", early)
        self.assertIn("95% target: 32.00 GiB", early)
        self.assertIn("not restored", early)
        for invalid in (rows + [rows[0]], [dict(rows[1], swap_out=1)]):
            with self.assertRaises(ValueError):
                q.report(invalid, "64")

    def test_verdict_covers_generation_speed_pauses_and_noise(self):
        def pairs(speeds=(97, 97, 97), **changes):
            return [
                (
                    dict(result(q.Job("quad", "32", i, 256, 4), speed), **changes),
                    result(q.Job("quad", "64", i, 256, 4), 100),
                )
                for i, speed in enumerate(speeds)
            ]

        self.assertEqual(q.verdict(pairs(), 0.95), "pass")
        # Half the generation speed barely moves wall throughput at 256K.
        self.assertEqual(q.verdict(pairs(per_client_tps=[20] * 4), 0.90), "fail: stream")
        self.assertEqual(q.verdict(pairs(gap99_ms=900), 0.90), "fail: p99 pause")
        self.assertEqual(q.verdict(pairs(gap95_ms=30, ttft_ms=2400), 0.90), "fail: first token, p95 pause")
        self.assertEqual(q.verdict(pairs(recalled=3), 0.90), "recall miss")
        self.assertEqual(q.verdict(pairs((97, 97)), 0.90), "needs 3 pairs")
        self.assertEqual(q.verdict(pairs((98.5, 100, 101)), 0.99), "too noisy")
        self.assertEqual(q.verdict(pairs((99.2, 99.5, 100)), 0.99), "pass")

    def test_nonmonotonic_pass_is_flagged(self):
        rows = [
            result(q.Job("quad", level, i, 256, 4), speed)
            for i in range(3)
            for level, speed in [("full", 100), ("64", 93), ("32", 96)]
        ]
        self.assertIn("larger footprint failed", q.report(rows, "full"))

    def test_offline_report_survives_a_killed_runner(self):
        rows = [
            result(q.Job("quad", level, i, 256, 4), speed)
            for i in range(3)
            for level, speed in [("64", 100), ("32", 96)]
        ]
        events = [dict(event="plan", reference="64"), *rows, dict(event="phase", phase="quad")]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "observations.jsonl"
            log.write_text("".join(json.dumps(e) + "\n" for e in events) + '{"event": "sta')
            buf = io.StringIO()
            with patch.object(sys, "argv", ["q", "--report", str(log)]), contextlib.redirect_stdout(buf):
                q.main()
        self.assertIn("95% target: 32.00 GiB", buf.getvalue())
        self.assertIn("not restored", buf.getvalue())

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

    def execute(self, schedule, *, recalled=None, restore=None, builds=lambda: False):
        """Run the live adapter with every host and server call replaced."""
        done = SimpleNamespace(restore=restore or (lambda *_: dict(event="restored")), error=None)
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

            def measure(tables, seed, n, limit, clients, label, **kw):
                self.assertEqual(label, "observe")
                return dict(recalled=clients if recalled is None else recalled, clients=clients)

            table = SimpleNamespace(f=SimpleNamespace(name="/example"))
            idle = dict(num_requests_running=0, num_requests_waiting=0)
            models = json.dumps({"data": [{"id": bench.MODEL}]}).encode()
            helper, undo = Mock(), Mock(side_effect=done.restore)
            clock = [0]

            def pause(seconds):
                clock[0] += seconds

            replacements = [
                (live.sys, "platform", "linux"),
                (Path, "read_text", read),
                (bench, "api", lambda *_, **__: contextlib.closing(io.BytesIO(models))),
                (bench, "open_tables", lambda *_: [table]),
                (bench, "workers", lambda: {"mock": 0}),
                (bench, "health", lambda: (100, 50, 0, 0, 0, 1)),
                (bench, "build_active", builds),
                (bench, "guard", Mock()),
                (bench, "metrics", lambda: idle),
                (bench, "measure", measure),
                (bench, "verified_hold", lambda *_: 1),
                (live, "snapshot", lambda *_: q.Room(240, 50, 158, 35, 158)),
                (live, "owner", lambda *_: (777, "mock")),
                (live, "helper", helper),
                (live, "keep_output", Mock()),
                (live, "recovery", Mock(side_effect=[True, False])),
                (live, "restore", undo),
                (live, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=pause)),
                (q, "schedule", schedule),
            ]
            with contextlib.ExitStack() as stack:
                for where, name, value in replacements:
                    stack.enter_context(patch.object(where, name, value))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                try:
                    live.execute(args, q)
                except BaseException as exc:
                    done.error = exc
            done.helper, done.undo = helper, undo
            report = args.out / "report.md"
            done.report = report.read_text() if report.exists() else None
            done.events = [
                json.loads(line)["event"]
                for line in (args.out / "observations.jsonl").read_text().splitlines()
            ]
        return done

    def test_every_stop_signal_restores_even_when_repeated(self):
        # A shell can start background jobs with Ctrl-C ignored. Begin from known handlers.
        for number, action in (
            (signal.SIGHUP, signal.SIG_DFL),
            (signal.SIGTERM, signal.SIG_DFL),
            (signal.SIGINT, signal.default_int_handler),
        ):
            self.addCleanup(signal.signal, number, signal.signal(number, action))
        for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            before = signal.getsignal(number)

            def restore(*_):
                # A second signal must not cut recovery short.
                for again in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
                    os.kill(os.getpid(), again)
                return dict(event="restored")

            def stop(*_, number=number, **__):
                os.kill(os.getpid(), number)

            with self.subTest(number):
                out = self.execute(stop, restore=restore)
                self.assertIsInstance(out.error, KeyboardInterrupt)
                out.undo.assert_called_once()
                self.assertEqual(out.events, ["plan"] + ["preflight"] * 3 + ["interrupted", "restored"])
                self.assertIn("Qualification withheld", out.report)
                self.assertNotIn("not restored", out.report)
                self.assertEqual(signal.getsignal(number), before)

    def test_ignored_hangup_stays_ignored(self):
        before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            out = self.execute(lambda *_, **__: os.kill(os.getpid(), signal.SIGHUP))
        finally:
            signal.signal(signal.SIGHUP, before)
        self.assertIsNone(out.error)
        self.assertEqual(out.events[-2:], ["finished", "restored"])

    def test_recall_failure_stops_before_any_change(self):
        out = self.execute(lambda *_, **__: self.fail("study started"), recalled=0)
        self.assertRegex(str(out.error), "Recall check failed at 4K")
        out.helper.assert_not_called()
        out.undo.assert_not_called()
        self.assertEqual(out.events, ["plan", "preflight"])

    def test_disturbances_stop_only_when_they_persist(self):
        seen = []

        def schedule(points, rows, now, run, skip, *, done, settle):
            job = q.Job("screen", points[0], 1, 4, 1)
            for good in (False, False, True, False, False, False):
                with patch.object(
                    live,
                    "bounded",
                    side_effect=None if good else bench.Unsettled("swap"),
                    return_value=dict(event="result", recalled=1, clients=1),
                ):
                    try:
                        run(job, now() + 100)
                        seen.append("ok")
                    except bench.Discard:
                        seen.append("discard")
                settle()

        out = self.execute(schedule)
        self.assertEqual(seen, ["discard", "discard", "ok", "discard", "discard"])
        self.assertRegex(str(out.error), "3 disturbed trials in a row")
        out.undo.assert_called_once()

    def test_waits_out_a_short_build_but_not_an_endless_one(self):
        for minutes, stops in ((10, False), (40, True)):
            clock = []
            building = [False]

            def schedule(points, rows, now, run, skip, *, done, settle, clock=clock, building=building):
                building[0] = now
                clock.append(now())
                try:
                    settle()
                finally:
                    clock.append(now())

            def builds(minutes=minutes, clock=clock, building=building):
                return bool(building[0]) and building[0]() - clock[0] < minutes * 60

            with self.subTest(minutes):
                out = self.execute(schedule, builds=builds)
                waited = clock[1] - clock[0]
                if stops:
                    self.assertRegex(str(out.error), "did not settle: Rust build")
                    self.assertLess(waited, live.SETTLE_SECONDS + 30)
                else:
                    self.assertIsNone(out.error)
                    self.assertEqual(waited, minutes * 60)
                out.undo.assert_called_once()

    def test_waits_for_room_when_the_reference_dips(self):
        def schedule(points, rows, now, run, skip, *, done, settle):
            begin = now()
            low, fine = q.Room(240, 30, 1, 5, 1), q.Room(240, 200, 1, 190, 1)
            with patch.object(live, "snapshot", side_effect=[low, low, fine]):
                settle("158")
            self.assertEqual(now() - begin, 10)

        self.assertIsNone(self.execute(schedule).error)

    def test_failed_restore_is_reported(self):
        def broken(*_):
            raise RuntimeError("Policy recovery incomplete")

        out = self.execute(lambda *_, **__: None, restore=broken)
        self.assertRegex(str(out.error), "Policy recovery")
        self.assertEqual(out.events[-1], "restore_failed")
        self.assertIn("not restored", out.report)

    def test_client_errors_keep_their_meaning(self):
        def fail(kind):
            raise kind("why")

        for kind, expected in (
            (bench.Unsettled, bench.Unsettled),
            (bench.Discard, bench.Discard),
            (ValueError, RuntimeError),
        ):
            with self.assertRaises(RuntimeError) as caught:
                live.bounded(lambda kind=kind: fail(kind), 10)
            self.assertIs(type(caught.exception), expected)
            self.assertIn("why", str(caught.exception))
        self.assertEqual(live.bounded(lambda: 5, 10), 5)
        with self.assertRaisesRegex(RuntimeError, "exited unexpectedly"):
            live.bounded(lambda: os._exit(1), 10)

    def test_output_moves_to_a_file_when_the_terminal_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            console = Path(tmp) / "console.log"
            child = os.fork()
            if not child:
                try:
                    read, write = os.pipe()
                    os.close(read)
                    os.dup2(write, 1)
                    os.dup2(write, 2)
                    live.keep_output(console)
                    os.write(1, b"still here")
                    os._exit(0)
                finally:
                    os._exit(1)
            self.assertEqual(os.waitpid(child, 0)[1], 0)
            self.assertEqual(console.read_text(), "still here")

    def test_restore_checks_owner_and_recovers_after_failed_warmup(self):
        args = SimpleNamespace(engine_dir=Path("/example"), out=Path("/example"))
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
