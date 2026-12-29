"""Offline checks. No SSH, GPU, model, or Linux host required."""

import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/vllm-calibrate/scripts"))
import vllm_calibrate as vc  # noqa: E402


def options(**overrides):
    values = {k: default for k, (default, _, _) in vc.WORKLOAD.items()}
    values.update(overrides)
    return argparse.Namespace(**values)


def sample():
    """Constructed fixture for deterministic decisions, excluded from real measurements."""
    cards = []
    for i, rank, gen, width in [(0, 0, 3, 4), (1, 1, 4, 4), (2, None, 4, 8), (4, 2, 3, 2)]:
        cards.append(
            dict(
                index=i,
                rank=rank,
                name="RTX" if i == 2 else "A100",
                sm=8.9 if i == 2 else 8.0,
                gen=gen,
                max_gen=4,
                width=width,
                total_mib=24000 if i == 2 else 81000,
                free_mib=800,
                worker_count=int(rank is not None),
                util_pct=0,
                ceiling_gb_s=vc.ceiling(gen, width),
                aer_delta=0,
            )
        )
    return dict(
        version=1,
        host="simulation",
        utc="2026-01-01T00:00:00+00:00",
        profile="fitq",
        cpu=dict(model="test CPU", cores=48, threads=96, load1=1.5, psi=0, numa_nodes=1),
        memory=dict(
            MemTotal=251,
            MemFree=5,
            MemAvailable=47,
            Mlocked=158,
            Cached=190,
            lock_limit_mib=8,
            psi=0,
            io_psi=0,
            swap_used=2.5,
        ),
        swap_mib=dict(pswpin=0, pswpout=0),
        gpus=cards,
        selected=[0, 1, 4],
        selection="live FitQ worker ranks",
        storage=dict(
            devices=[dict(name="nvme0n1", kind="NVMe", busy_pct=3, aer_delta=0)],
            path="/srv/example/model",
            filesystem="xfs",
            free_gib=600,
            total_gib=1200,
            network=False,
            assumed=False,
            file_cache_gib=175,
        ),
        interval_s=2,
        models=[dict(id=vc.FITQ, context=1048576)],
        port=8121,
        engine=dict(
            profile="e2",
            batch=1024,
            clients=4,
            blocks=61440,
            tp=3,
            util=0.982,
            held_gib=158,
            used_gib=52,
            limit_gib=128,
            adaptive=True,
            overlap=True,
        ),
        peers=[dict(a=i, b=j, ab="NS", ba="NS", path="PHB") for i, j in ((0, 1), (0, 4), (1, 4))],
        metrics=dict(num_requests_running=0, num_requests_waiting=0),
        changes=dict(generation_tokens_total=0),
        probe={},
    )


def stock():
    doc = sample()
    doc.update(profile="stock", models=[dict(id="generic", context=8192)], engine={})
    doc["peers"] = [dict(p, ab="OK", ba="OK") for p in doc["peers"]]
    return doc


def call(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = vc.main(list(map(str, args)))
    return code, out.getvalue(), err.getvalue()


class Hardware(unittest.TestCase):
    def test_link_ceiling(self):
        self.assertAlmostEqual(vc.ceiling(3, 2), 1.96923, places=4)
        self.assertAlmostEqual(vc.ceiling(4, 4), 7.87692, places=4)
        self.assertAlmostEqual(vc.ceiling(2, 8), 4)
        self.assertIsNone(vc.ceiling(4, None))
        self.assertIsNone(vc.ceiling(6, 16))

    def test_nvidia_matrix_and_ranks(self):
        m = vc.matrix("   GPU0 GPU2 GPU4 CPU Affinity\nGPU0 X NS PHB 0-8\nGPU4 OK OK X 0-8\nLegend:\n")
        self.assertEqual((m[4, 0], m[0, 4]), ("OK", "PHB"))
        g = list(reversed(sample()["gpus"]))
        self.assertEqual(vc.select(g, None, "fitq")[0], [0, 1, 4])
        self.assertEqual(vc.select(g, [4, 1, 0], "fitq")[0], [4, 1, 0])
        with self.assertRaises(ValueError):
            vc.select(g, [3], "fitq")
        for row in g:
            row["worker_count"] = 0
        self.assertEqual(vc.select(g, None, "stock")[0], [])

    def test_split_gpu_query_fallback(self):
        row = "0, GPU-x, My GPU, 00000000:19:00.0, 16160, 7912, [N/A]\n"
        with (
            patch.object(vc, "command", side_effect=["", row, ""]),
            patch.object(vc, "read", return_value=""),
        ):
            gpu = vc.gpu_snapshot({})[0]
        self.assertEqual(gpu["bus"], "0000:19:00.0")
        self.assertIsNone(gpu["util_pct"])
        self.assertIsNone(gpu["gen"])

    def test_counters(self):
        text = (
            'vllm:num_requests_running{engine="0"} 3\nvllm:num_requests_running{engine="1"} 1\n'
            "vllm:kv_cache_usage_perc 0.4\nvllm:kv_cache_usage_perc 0.6\nvllm:ignored 25\n"
            "vllm:num_requests_waiting NaN\nvllm:generation_tokens_total 2.5e3\n"
        )
        with patch.object(vc, "local_get", return_value=text):
            self.assertEqual(
                vc.metrics(8121),
                dict(num_requests_running=4, kv_cache_usage_perc=0.6, generation_tokens_total=2500),
            )

    def test_block_device_deltas(self):
        d = [dict(name="x")]
        start = {"x": [0] * 11}
        with patch.object(vc, "io_start", return_value={"x": [4, 0, 4096, 8, 2, 0, 8192, 30, 0, 1900, 0]}):
            vc.io_finish(d, start, 2)
        self.assertEqual(d[0]["read_mib_s"], 1)
        self.assertEqual(d[0]["write_mib_s"], 2)
        self.assertEqual(d[0]["read_ms"], 2)
        self.assertEqual(d[0]["busy_pct"], 95)

    def test_block_device_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / "dm-1"
            (dev / "slaves").mkdir(parents=True)
            partition = root / "nvme0n1" / "nvme0n1p1"
            partition.mkdir(parents=True)
            (partition / "partition").touch()
            (dev / "slaves" / "child").symlink_to(partition)
            self.assertEqual(vc.physical(dev), {"nvme0n1"})

    def test_idle_gate(self):
        data = sample()
        counts = dict(
            num_requests_running=0, num_requests_waiting=0, generation_tokens_total=6, prompt_tokens_total=12
        )

        def probe(first, last):
            return vc.microprobe(8121, first, last, data["gpus"], data["storage"], Path("/missing"), True)

        with (
            patch.object(vc, "metrics", return_value=counts),
            patch.object(vc, "pressure", return_value=0) as psi,
            patch.object(vc, "memory", return_value=data["memory"]),
            patch.object(vc, "sample_memory", return_value=6) as ram,
            patch.object(vc, "trace_reads", return_value={}) as disk,
        ):
            self.assertIn("deferred", probe({}, {}))
            self.assertIn("deferred", probe(counts, dict(counts, generation_tokens_total=7)))
            self.assertIn("deferred", probe(counts, dict(counts, num_requests_waiting=1)))
            psi.return_value = 11
            self.assertIn("deferred", probe(counts, counts))
            psi.return_value = 0
            data["gpus"][0]["aer_delta"] = 1
            self.assertIn("deferred", probe(counts, counts))
            data["gpus"][0]["aer_delta"] = 0
            data["memory"]["MemFree"] = 0.15
            self.assertIn("deferred", probe(counts, counts))
            ram.assert_not_called()
            data["memory"]["MemFree"] = 3
            data["storage"]["devices"][0]["busy_pct"] = 26
            self.assertIn("disk_skip", probe(counts, counts))
            disk.assert_not_called()
            data["storage"]["devices"][0]["busy_pct"] = 2
            self.assertEqual(probe(counts, counts)["copy_gb_s"], 6)
            disk.assert_called_once()

    def test_direct_read_window(self):
        first = {"nvme": [0] * 11}
        second = {"nvme": [128, 0, 66048, 64, 2, 0, 2048, 6, 0, 60, 0]}
        with (
            patch.object(vc, "io_start", side_effect=[first, second]),
            patch.object(vc.time, "monotonic", side_effect=[1, 1.2]),
            patch.object(vc, "process_reads", side_effect=[0, 33816576]),
            patch.object(vc, "sample_ssd", return_value={"seq_mib": 32}),
        ):
            trace = vc.trace_reads(Path("/missing"), lambda: True, [dict(name="nvme")])
        self.assertEqual(trace["process_read_mib"], 32.25)
        self.assertAlmostEqual(trace["device_window"][0]["read_mib"], 32.25)
        self.assertAlmostEqual(trace["device_window"][0]["write_mib"], 1)
        self.assertAlmostEqual(trace["device_window"][0]["read_ms"], 0.5)

    def test_btrfs_subvolume_backing(self):
        with (
            patch.object(vc, "command", return_value="12345678-1234-1234-1234-1234567890ab"),
            patch.object(Path, "glob", return_value=[Path("/dev/dm-1"), Path("/dev/dm-2")]),
            patch.object(vc, "physical", side_effect=[{"nvme0n1"}, {"nvme1n1"}]),
        ):
            self.assertEqual(vc.disk_leaves("/example", 0, "btrfs"), {"nvme0n1", "nvme1n1"})

    def test_pci_is_not_driver_telemetry(self):
        d = stock()
        d.update(
            gpus=[], selected=[], peers=[], pci_only=[dict(label="card", bus="0000:01:01.0", gen=3, width=4)]
        )
        d["advice"] = vc.recommend(d, options())
        self.assertIn("Restore NVIDIA telemetry", vc.report_text(d))
        self.assertNotIn("trial_order", d["advice"])
        self.assertIn("PCI only", vc.report_html(d))

    def test_probe_rejects_symlink_and_small_file(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(os, "O_DIRECT", 0, create=True),
            patch.object(os, "preadv", None, create=True),
        ):
            tiny = Path(tmp) / "tiny"
            tiny.write_text("preserve")
            link = Path(tmp) / "link"
            link.symlink_to(tiny)
            with patch.object(os, "open") as opened:
                for path in (tiny, link, Path(tmp)):
                    with self.assertRaises(ValueError):
                        vc.sample_ssd(path, lambda: True)
                opened.assert_not_called()


class Planning(unittest.TestCase):
    def test_reference_geometry(self):
        for reply, expected in ((8192, 58928), (20992, 61428), (32768, 63728)):
            self.assertEqual(vc.fitq_pages(262144 + reply, 4), expected)
        self.assertEqual(vc.equal_context(61440, 4, 1024), 283136)
        self.assertEqual(vc.equal_context(39063, 4, 2048), 140288)
        self.assertEqual(vc.equal_context(61440, 1, 1024), 1048576)
        self.assertIsNone(vc.fitq_pages(1048577, 1))
        self.assertIsNone(vc.fitq_pages(2000, 5))

    def test_shorter_step_eligible(self):
        plan = vc.recommend(sample(), options())
        self.assertEqual(plan["trial_order"], [1024, 512])
        self.assertEqual(plan["trials"][2]["state"], "Over budget")
        self.assertEqual(plan["trials"][2]["needed"], 64432)
        self.assertEqual(plan["hold_target_gib"], 158)
        body = str(plan["items"])
        self.assertIn("GPU 4 has the narrowest", body)
        self.assertIn("GPU 1 as the hub", body)
        self.assertIn("already runs", body)

    def test_holder_grant_does_not_imply_locked_pages(self):
        key = "abcde1234567"
        session = dict(key=key, epyc_profile="e2")
        receipt = dict(session=key, model=vc.FITQ, blocks=61440)
        hold = dict(
            pid=12,
            session=key,
            locked=20 * vc.G,
            mapped_locked=20 * vc.G,
            resident=20 * vc.G,
            mode="holding",
            at=1000,
        )

        def check():
            with (
                patch.object(vc, "document", side_effect=[receipt, hold]),
                patch.object(vc, "read", side_effect=["fitq-v2-tables.service", "VmLck: 20971520 kB"]),
                patch.object(vc.time, "time", return_value=1020),
            ):
                return vc.fitq_status(session, sample()["gpus"], Path("/example"), True)

        self.assertEqual(check()["held_gib"], 20)
        hold["at"] = 1
        self.assertNotIn("held_gib", check())
        hold.update(at=1000, locked=158 * vc.G)
        self.assertNotIn("held_gib", check())
        hold.update(session="old", locked=20 * vc.G)
        self.assertNotIn("held_gib", check())
        receipt["session"] = "old"
        self.assertEqual(check(), {})

    def test_host_budget_not_double_counted(self):
        d = sample()
        d["memory"].update(MemAvailable=24, Mlocked=30, Cached=175)
        self.assertEqual(vc.recommend(d, options())["hold_target_gib"], 38)
        d["engine"].pop("held_gib")
        self.assertEqual(vc.recommend(d, options())["hold_target_gib"], 8)
        d["memory"].update(cgroup_headroom=15)
        self.assertEqual(vc.recommend(d, options())["hold_target_gib"], 0)
        d["memory"].update(MemAvailable=None)
        self.assertIsNone(vc.recommend(d, options())["hold_target_gib"])

    def test_hardware_mismatch_or_bad_client_count(self):
        for change in ("rank", "sm", "client", "model"):
            d = sample()
            if change in ("rank", "sm"):
                d["gpus"][0][change] = 9
            if change == "model":
                d["models"][0]["id"] = "other"
            plan = vc.recommend(d, options(clients=5 if change == "client" else 4))
            self.assertEqual(plan["status"], "Resolve blockers")
            self.assertNotIn("trial_order", plan)
            self.assertNotIn("FitQ V2 kernel", str(plan))

    def test_active_pressure_and_faults(self):
        for key in ("running", "disk", "pressure", "swap", "output"):
            d = sample()
            if key == "running":
                d["metrics"]["num_requests_running"] = 1
            if key == "disk":
                d["storage"]["devices"][0]["busy_pct"] = 95
            if key == "pressure":
                d["memory"]["psi"] = 0.5
            if key == "swap":
                d["swap_mib"]["pswpout"] = 1
            if key == "output":
                d["changes"]["generation_tokens_total"] = 110
            self.assertEqual(vc.recommend(d, options())["status"], "Defer load tests")
        d["gpus"][0]["aer_delta"] = 3
        self.assertEqual(vc.recommend(d, options())["status"], "Resolve blockers")

    def test_stock_calibration_is_independent(self):
        d = stock()
        a = vc.recommend(d, options(model_gib=16, kv_capacity=36000))
        self.assertEqual(a["trial_order"], [1024, 2048, 4096])
        self.assertIn("native collectives", str(a))
        self.assertIn("--tensor-parallel-size 1", str(a))
        self.assertNotIn("FitQ", str(a))
        self.assertNotIn("hold_target_gib", a)
        self.assertEqual(vc.recommend(d, options(kv_capacity=16384))["status"], "Resolve blockers")
        self.assertEqual(vc.recommend(d, options(prompt_tokens=8200))["status"], "Resolve blockers")
        self.assertEqual(vc.recommend(d, options(model_gib=250))["status"], "Resolve blockers")
        d.update(gpus=[], selected=[], peers=[])
        a = vc.recommend(d, options())
        self.assertEqual(a["status"], "Resolve blockers")
        self.assertNotIn("trial_order", a)


class Trials(unittest.TestCase):
    def evaluate(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trials.csv"
            path.write_text(
                "profile,workload,pair,tps,ttft_ms,p95_gap_ms,correct,preemptions,errors\n"
                + "\n".join(rows)
                + "\n"
            )
            return vc.score_trials(path)

    def setUp(self):
        self.base = [f"baseline,w,{i},100,200,10,1,0,0" for i in range(3)]
        self.candidate = [f"b,w,{i},110,205,10,1,0,0" for i in range(3)]

    def test_screen_demo(self):
        table = vc.score_trials(ROOT / "examples/paired-trials.csv")
        self.assertEqual(table["choice"], "demo-compact")
        self.assertEqual(table["pairs"], 6)
        self.assertTrue(table["candidates"][1]["rejected"])
        self.assertGreater(table["candidates"][1]["gain_pct"], table["candidates"][0]["gain_pct"])

    def test_incomplete_or_unsafe_candidate(self):
        for tail in ("1,1,0", "1,0,1", "0,0,0"):
            candidate = self.candidate[:-1] + ["b,w,2,160,150,9," + tail]
            self.assertEqual(self.evaluate(self.base + candidate)["choice"], "baseline")
        self.assertEqual(self.evaluate(self.base + self.candidate[:-1])["choice"], "baseline")
        self.assertEqual(
            self.evaluate(self.base + [r.replace("110", "102") for r in self.candidate])["choice"], "baseline"
        )

    def test_duplicate_too_few_invalid_or_failed_baseline(self):
        for rows in (
            self.base + self.candidate + self.candidate,
            self.base[:2] + self.candidate[:2],
            [self.base[0].replace("100", "NaN")] + self.base[1:] + self.candidate,
            [self.base[0].replace("1,0,0", "0,0,0")] + self.base[1:] + self.candidate,
        ):
            with self.assertRaises(ValueError):
                self.evaluate(rows)

    def test_median_of_pair_ratios(self):
        control = [f"baseline,z,{i},{v},10,20,1,0,0" for i, v in enumerate((10, 15, 100))]
        other = [f"b,z,{i},{v},10,20,1,0,0" for i, v in enumerate((12, 13, 120))]
        result = self.evaluate(control + other)
        self.assertEqual(result["choice"], "b")
        self.assertAlmostEqual(result["candidates"][0]["gain_pct"], 20)


class CommandLine(unittest.TestCase):
    def test_ssh_parameters_cannot_leak_output_paths(self):
        path = "/srv/weights/model '$(exit 42)' shard"
        args = vc.parser().parse_args(
            [
                "--ssh",
                "test@host",
                "--storage",
                path,
                "--port",
                "0",
                "--gpus",
                "0,1,4",
                "--html",
                "/tmp/report",
                "--seconds",
                "2",
            ]
        )
        with patch.object(vc.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b"{}"
            vc.remote(args)
            ssh = run.call_args.args[0]
            cmd = shlex.split(ssh[-1])
            self.assertEqual(cmd[cmd.index("--storage") + 1], path)
            self.assertEqual(ssh[-2], "test@host")
            self.assertNotIn("--html", cmd)
            self.assertNotIn("--ssh", cmd)
            self.assertNotIn("--probe", cmd)
            self.assertEqual(run.call_args.kwargs["input"], Path(vc.__file__).read_bytes())
            args.ssh = "-oProxyCommand=oops"
            with self.assertRaises(ValueError):
                vc.remote(args)
            run.assert_called_once()

    def test_json_and_html_replay(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(vc, "capture") as collect,
            patch.object(vc, "remote") as remote,
        ):
            d = sample()
            d["host"] = "<script>alert(1)</script>"
            d["workload"] = dict(clients=3, reply_tokens=1200)
            original, archive, page = [Path(tmp) / n for n in ("data.json", "copy.json", "report.html")]
            original.write_text(json.dumps(d))
            code, out, err = call("--snapshot", original, "--save", archive, "--html", page, "--json")
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out), json.loads(archive.read_text()))
            self.assertEqual(json.loads(out)["advice"]["clients"], 3)
            self.assertNotIn(d["host"], page.read_text())
            self.assertIn("&lt;script&gt;", page.read_text())
            self.assertIn("calculate()", page.read_text())
            self.assertEqual(stat.S_IMODE(archive.stat().st_mode), 0o600)
            code, replayed, _ = call("--snapshot", archive, "--clients", "4", "--json")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(replayed)["advice"]["reply"], 1200)
            self.assertEqual(json.loads(replayed)["advice"]["clients"], 4)
            self.assertEqual(call("--snapshot", archive, "--save", original)[0], 2)
            self.assertEqual(json.loads(original.read_text()), d)
            collect.assert_not_called()
            remote.assert_not_called()

    def test_matched_windows_are_context_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            survey = sample()
            current, previous = Path(tmp) / "current.json", Path(tmp) / "previous.json"
            current.write_text(json.dumps(survey))
            previous.write_text(json.dumps(survey))
            self.assertEqual(call("--snapshot", current, "--compare", previous)[0], 2)
            survey["utc"] = "2025-12-30T00:00:00Z"
            survey["metrics"]["num_requests_running"] = 2
            previous.write_text(json.dumps(survey))
            code, out, _ = call("--snapshot", current, "--compare", previous, "--json")
            self.assertEqual(code, 0)
            combined = json.loads(out)
            self.assertEqual(combined["other_windows"][0][2], "2")
            self.assertEqual(combined["advice"], vc.recommend(sample(), options()))
            self.assertIn("Measured intervals", vc.report_html(combined))
            for name, value in (("host", "other"), ("profile", "stock"), ("selected", [1, 0, 4])):
                previous.write_text(json.dumps(dict(survey, **{name: value})))
                self.assertEqual(call("--snapshot", current, "--compare", previous)[0], 2)

    def test_stock_report(self):
        data = stock()
        data["advice"] = vc.recommend(data, options())
        self.assertNotIn("calculate()", vc.report_html(data))
        self.assertIn("Measure KV pool", vc.report_text(data))

    def test_invalid_inputs_fail_closed(self):
        with contextlib.redirect_stderr(io.StringIO()), patch.object(vc, "capture") as collect:
            for argv in (
                ["--reserve-gib", "NaN"],
                ["--clients", "0"],
                ["--gpus", "2,2"],
                ["--storage", "relative"],
                ["--snapshot", "abc", "--probe"],
                ["--port", "99999"],
                ["--seconds", "0"],
                ["--trials", "x", "--ssh", "host"],
                ["--trials", "x", "--html", "report"],
            ):
                with self.assertRaises(SystemExit):
                    vc.main(argv)
            collect.assert_not_called()

    def test_no_sensitive_worker_metadata(self):
        d = sample()
        gpu = copy.deepcopy(d["gpus"])
        for g in gpu:
            g["_pid"] = 987654
            g.update(bus="0000:00:00.0", aer=0)
        with (
            patch.object(vc.sys, "platform", "linux"),
            patch.object(vc, "gpu_snapshot", return_value=gpu),
            patch.object(vc, "disks", return_value=d["storage"]),
            patch.object(vc, "traffic", return_value={}),
            patch.object(vc, "memory", return_value=d["memory"]),
            patch.object(vc, "cpu", return_value=d["cpu"]),
            patch.object(vc, "metrics", return_value={}),
            patch.object(vc, "swap_counts", return_value={}),
            patch.object(vc, "io_start", return_value={}),
            patch.object(vc, "service", return_value=[]),
            patch.object(vc, "connections", return_value=[]),
            patch.object(vc, "read", return_value=""),
            patch.object(vc.time, "sleep"),
            patch.object(vc, "microprobe") as probe,
        ):
            args = vc.parser().parse_args(["--profile", "stock", "--port", "0", "--seconds", "1"])
            result = vc.capture(args)
            self.assertNotIn("_pid", json.dumps(result))
            self.assertNotIn("987654", json.dumps(result["gpus"]))
            probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
