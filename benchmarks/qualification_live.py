"""Linux-only adapter for the explicitly authorized E2 qualification."""

import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import engram as bench

# Setup sends these before any protection changes. A recall miss here would void every decision.
PREFLIGHT = ((4, 1), (32, 4), (256, 1))
MAX_DISTURBED = 3
SETTLE_SECONDS = 1800


def group_spare(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Available growth in the runner's cgroup and its visible ancestors."""
    line = membership.read_text().strip()
    bench.require(line.startswith("0::/") and "\n" not in line, "Expected unified cgroup v2")
    path = root / line[4:]
    bench.require(path.is_relative_to(root) and ".." not in path.parts, "Invalid cgroup")
    spare = math.inf
    while True:
        for name in ("memory.high", "memory.max"):
            file = path / name
            if path == root and not file.exists():
                continue
            raw = file.read_text().strip()
            if raw != "max":
                spare = min(spare, max(0, int(raw) - int((path / "memory.current").read_text())) / bench.G)
        if path == root:
            return spare
        path = path.parent


def snapshot(q, tables, holder):
    held = bench.verified_hold(holder, "full")
    resident = bench.report_residency(tables)
    mem = {
        k.rstrip(":"): int(v) / 2**20
        for k, v, *_ in (line.split() for line in Path("/proc/meminfo").read_text().splitlines())
    }
    return q.Room(
        mem["MemTotal"],
        mem["MemAvailable"],
        held,
        mem["MemFree"],
        resident,
        mem["SwapTotal"] - mem["SwapFree"],
        group_spare(),
    )


def owner(holder):
    d = json.loads(holder.read_text())
    return d["pid"], d["session"]


def recovery():
    status = subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", "fitq-v2-residency.service"], timeout=10
    )
    bench.require(status.returncode in (0, 3, 4), "Cannot determine recovery policy")
    return status.returncode == 0


def helper(root, until, *args, log):
    """Run the session helper so that a closing terminal can neither stop it nor break its output."""
    left = until - time.monotonic()
    bench.require(left > 1, "No session adjustment time remaining")
    with log.open("ab") as output:
        subprocess.run(
            ["/usr/bin/python3", "-IB", str(root / "e2_lock_session.py"), *args],
            cwd=root,
            timeout=left,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def keep_output(path):
    """Send stdout and stderr to a file if their terminal or pipe is gone."""
    for fd in (1, 2):
        try:
            os.write(fd, b"\n")
        except OSError:
            file = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            os.dup2(file, fd)
            os.close(file)


class Signals:
    """Turn the first hangup, termination or Ctrl-C into one exception.

    Later signals never interrupt restoration. Signals the caller chose to
    ignore, as nohup does for hangups, stay ignored.
    """

    def __init__(self, console):
        self.console = console
        self.armed = True
        self.old = {}

    def __enter__(self):
        for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            if signal.getsignal(number) != signal.SIG_IGN:
                self.old[number] = signal.signal(number, self.receive)
        return self

    def __exit__(self, *_):
        for number, action in self.old.items():
            signal.signal(number, action)

    def receive(self, number, frame):
        if self.armed:
            self.armed = False
            raise KeyboardInterrupt(f"Stopping after {signal.Signals(number).name}")
        keep_output(self.console)


def run_child(conn, fn):
    try:
        # The parent alone decides when this client stops.
        os.setsid()
        for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(number, signal.SIG_DFL)
        conn.send((None, fn()))
    except BaseException as exc:
        kind = next((k for k in (bench.Unsettled, bench.Discard) if isinstance(exc, k)), RuntimeError)
        conn.send((kind, traceback.format_exc()))
    finally:
        conn.close()


def bounded(fn, seconds, monitor=None):
    """Close only our client on timeout, even if a streaming read is blocked."""
    bench.require(seconds > 0, "No trial time left")
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(False)
    proc = ctx.Process(target=run_child, args=(send, fn))
    end = time.monotonic() + seconds
    proc.start()
    send.close()
    try:
        while not recv.poll(max(0, min(5, end - time.monotonic()))):
            if time.monotonic() >= end:
                raise TimeoutError("Trial deadline reached")
            if monitor is not None:
                monitor()
        try:
            error, value = recv.recv()
        except EOFError:
            raise RuntimeError("Benchmark client exited unexpectedly") from None
        if error is not None:
            raise error(value)
        return value
    finally:
        recv.close()
        proc.join(1)
        if proc.is_alive():
            proc.terminate()
            proc.join(3)
        if proc.is_alive():
            proc.kill()
            proc.join(1)


def run_job(q, job, args, tables, holder, identity, workers, initial):
    bench.MIN_AVAILABLE = args.reserve_gib
    bench.require(owner(holder) == identity and bench.workers().keys() == workers, "Owner or workers changed")
    base = bench.metrics()
    bench.guard(base, initial)
    room = snapshot(q, tables, holder)
    goal = bench.residency_goal(job.level)
    if room.ceiling(args.reserve_gib, args.ram_gib) < goal:
        return None
    bench.require(room.held == 1, "Manual hold changed")
    if abs(room.resident - goal) >= 0.05:
        bench.prepare(tables, job.level, holder)
    bench.guard(base, initial)
    if snapshot(q, tables, holder).ceiling(args.reserve_gib, args.ram_gib) < goal:
        return None
    # Same task, answer key and length across levels, independent filler per level.
    variant = f"{args.seed}:{job.k}:{job.clients}:{job.level}"
    if job.attempt:
        variant += f":retry{job.attempt}"
    result = bench.measure(
        tables,
        job.seed,
        job.k * 1024,
        1024,
        job.clients,
        job.level,
        variant=variant,
        mixed=job.kind == "join",
        timeout=2400,
    )
    bench.require(owner(holder) == identity and bench.workers().keys() == workers, "Session changed")
    return dict(
        result, phase=job.phase, kind=job.kind, event="result", available_gib=round(room.available, 2)
    )


def preflight(args, holder, identity, workers, tables, k, clients, initial):
    """One recall check at the current residency. It changes no protection and evicts nothing."""
    bench.MIN_AVAILABLE = args.reserve_gib
    bench.require(owner(holder) == identity and bench.workers().keys() == workers, "Owner or workers changed")
    return bench.measure(
        tables,
        900,
        k * 1024,
        1024,
        clients,
        "observe",
        variant=f"{args.seed}:{k}:{clients}:preflight",
        timeout=2400,
    )


def restore(q, args, tables, holder, identity, original, auto, end):
    """Restore the previous manual target or the production auto policy."""
    bench.require(owner(holder) == identity, "Owner changed. Do not adjust a replacement session.")
    goal = "158" if auto else str(original)
    log = args.out / "helper.log"
    try:
        # Leave at least 15 minutes for the helper and independent verification.
        seconds = end - time.monotonic() - 900
        if seconds > 0:
            try:
                bounded(lambda: bench.prepare(tables, goal, holder), seconds)
            except (RuntimeError, TimeoutError) as exc:
                print("Warm-up deferred. Trying the pressure-aware helper.", exc, file=sys.stderr)
        bench.require(owner(holder) == identity, "Owner changed while warming")
        helper(args.engine_dir, end - 300, "lock", *(() if auto else ("--gib", goal)), log=log)
    finally:
        if auto and owner(holder) == identity and not recovery():
            helper(args.engine_dir, end - 60, "resume", log=log)
    bench.require(owner(holder) == identity and recovery() == auto, "Policy recovery incomplete")
    held = bench.verified_hold(holder, "full")
    if not auto:
        bench.require(held == original, "Manual target not restored")
    with bench.api("health", timeout=10) as response:
        bench.require(response.status == 200, "Engine health check failed")
    return {
        "event": "restored",
        "automatic": auto,
        "target_gib": int(goal),
        "held_gib": held,
        "resident_gib": bench.report_residency(tables),
    }


def execute(args, q):
    if sys.platform != "linux":
        raise RuntimeError("Live qualification requires a dedicated Linux E2 session")
    start = time.monotonic()

    def now():
        return time.monotonic() - start

    work = args.engine_dir / "work"
    holder = work / "table-lock.json"
    bench.require((args.engine_dir / "e2_lock_session.py").is_file(), "Expected E2 session helper")
    bench.require(16 <= args.reserve_gib < math.inf, "Invalid reserve")
    # The service lock excludes cooperating launchers. Direct HTTP users must
    # still be kept off this host by the operator for the maintenance window.
    with (work / "localllm-fitq.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with bench.api("v1/models") as response:
            bench.require(any(m.get("id") == bench.MODEL for m in json.load(response)["data"]), "Wrong model")
        tables = bench.open_tables(args.tables)
        identity = owner(holder)
        maps = Path(f"/proc/{identity[0]}/maps").read_text()
        mapped = {line.split(maxsplit=5)[-1] for line in maps.splitlines()}
        bench.require(all(str(Path(t.f.name).resolve()) in mapped for t in tables), "Wrong holder mappings")
        workers = bench.workers().keys()
        auto = recovery()
        room = snapshot(q, tables, holder)
        original = int(room.held)
        bench.require(room.held > 0 and (auto or original == room.held), "Unsupported initial hold")
        cap = room.ceiling(args.reserve_gib, args.ram_gib, spare=q.HEADROOM)
        points = q.levels(cap)
        bench.require(len(points) > 1, "Need two safe levels")
        print(q.describe(cap), flush=True)
        initial = bench.health()
        base = bench.metrics()
        bench.guard(base, initial)
        time.sleep(5)
        bench.guard(base, initial)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        rows = []
        with (args.out / "observations.jsonl").open("x", encoding="utf8") as stream:

            def log(record):
                print(json.dumps(dict(record, elapsed_s=round(now(), 3))), file=stream, flush=True)

            def skip(job, reason):
                log(dict(event="skip", reason=reason, **vars(job)))

            def monitor(initial):
                health = bench.health()
                # Staging and long prefill generate their own I/O pressure.
                bench.check_pressure(health, initial, staging=True)
                bench.require(
                    health[0] >= args.reserve_gib and not bench.build_active(),
                    "Load changed mid-trial",
                    bench.Unsettled,
                )
                bench.require(owner(holder) == identity, "Holder changed mid-trial")

            disturbed = 0
            polls = 1

            def settle(level=None):
                """Wait for an idle server and a calm host, and for room when given a level."""
                nonlocal polls
                begin = now()
                calm = 0
                last = None
                while now() < q.STOP:
                    bench.require(bench.workers().keys() == workers, "Workers changed")
                    health = bench.health()
                    try:
                        bench.require(not bench.build_active(), "Rust build running", bench.Unsettled)
                        bench.check_pressure(health, last or health)
                        busy = bench.metrics()
                        bench.require(
                            health[0] >= args.reserve_gib
                            and not busy["num_requests_running"]
                            and not busy["num_requests_waiting"],
                            "Server busy or memory low",
                            bench.Unsettled,
                        )
                        if level is not None:
                            space = snapshot(q, tables, holder).ceiling(args.reserve_gib, args.ram_gib)
                            bench.require(
                                space >= bench.residency_goal(level), "Level does not fit", bench.Unsettled
                            )
                        calm += 1
                    except (bench.Unsettled, OSError) as exc:
                        calm = 0
                        reason = exc
                    last = health
                    if calm >= polls:
                        polls = 1
                        return
                    if calm == 0 and now() - begin > SETTLE_SECONDS:
                        raise RuntimeError(f"Host did not settle: {reason}")
                    time.sleep(5)

            def run(job, limit):
                nonlocal disturbed, polls
                log(dict(event="start", **vars(job)))
                # Compare swap and pressure with this trial's own start, not the start of the study.
                initial = bench.health()
                try:
                    result = bounded(
                        lambda: run_job(q, job, args, tables, holder, identity, workers, initial),
                        min(limit - now(), 2700),
                        lambda: monitor(initial),
                    )
                except (bench.Discard, TimeoutError) as exc:
                    polls = 4
                    if isinstance(exc, bench.Unsettled):
                        disturbed += 1
                        if disturbed >= MAX_DISTURBED:
                            raise RuntimeError(f"{disturbed} disturbed trials in a row. Stopping.") from exc
                    if isinstance(exc, TimeoutError):
                        raise bench.Discard("Trial deadline reached") from exc
                    raise
                if result:
                    disturbed = 0
                    log(result)
                    if result["recalled"] < result["clients"]:
                        print(f"Recall miss at {job.level} GiB, {job.k}K × {job.clients}", flush=True)
                return result

            phases = []

            def done(phase):
                phases.append(phase)
                log(dict(event="phase", phase=phase))

            log(
                dict(
                    event="plan",
                    reference=points[0],
                    levels=points,
                    ram_gib=room.total,
                    available_gib=room.available,
                    starting_hold=room.held,
                    requested_ram=args.ram_gib,
                    reserve_gib=args.reserve_gib,
                    automatic=auto,
                    seed=args.seed,
                )
            )
            complete = restored = False
            with Signals(args.out / "console.log") as signals:
                for k, clients in PREFLIGHT:
                    settle()
                    initial = bench.health()
                    seconds = 1.5 * q.Job("setup", points[0], 900, k, clients).estimate() + 60
                    check = bounded(
                        lambda k=k, clients=clients, initial=initial: preflight(
                            args, holder, identity, workers, tables, k, clients, initial
                        ),
                        seconds,
                        lambda initial=initial: monitor(initial),
                    )
                    log(dict(check, event="preflight"))
                    bench.require(
                        check["recalled"] == clients,
                        f"Recall check failed at {k}K × {clients}. Nothing was changed. "
                        "Check the prompt and model before starting a study.",
                    )
                try:
                    bench.require(owner(holder) == identity, "Unexpected owner")
                    helper(args.engine_dir, start + 1800, "lock", "--gib", "1", log=args.out / "helper.log")
                    bench.require(
                        bench.verified_hold(holder, "full") == 1 and not recovery(), "Manual hold failed"
                    )
                    q.schedule(points, rows, now, run, skip, done=done, settle=settle)
                    log(dict(event="finished", observations=len(rows)))
                    complete = True
                    signals.armed = False
                except BaseException as exc:
                    signals.armed = False
                    log(dict(event="interrupted", reason=f"{type(exc).__name__}: {exc}"[-500:]))
                    raise
                finally:
                    keep_output(args.out / "console.log")
                    try:
                        outcome = restore(
                            q, args, tables, holder, identity, original, auto, start + q.TOTAL - 60
                        )
                        log(outcome)
                        restored = True
                        print(outcome, flush=True)
                    except BaseException:
                        log(dict(event="restore_failed"))
                        raise
                    finally:
                        (args.out / "report.md").write_text(
                            q.report(
                                rows,
                                points[0],
                                complete=complete and restored,
                                phases=phases,
                                restored=restored,
                            ),
                            encoding="utf8",
                        )
