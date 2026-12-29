#!/usr/bin/env python3
"""Opt-in benchmark for one Linux FitQ V2 host. Never changes mlock or engine settings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import stat
import threading
import time
import urllib.request
import uuid

G = 1 << 30
M = 1 << 20
PAGE = 4096
MODEL = "deepseek-v4.1-flash-1214-fitq"
LIMITS = (98305581056, 98308272128)
LEVELS = ("1", "8", "16", "32", "64", "96", "128", "158")
MIN_AVAILABLE = 16
CLOCK = time.monotonic
LIB = ctypes.CDLL(None, use_errno=True)


class Discard(RuntimeError):
    """This trial is unusable. The server and holder are still as expected."""


class Unsettled(Discard):
    """Other activity on the host or server spoiled the trial."""


def require(check, reason, kind=RuntimeError):
    if not check:
        raise kind(reason)


def api(route, data=None, *, timeout=90):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8121/" + route, data=body, headers={"Content-Type": "application/json"}
    )
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)


def metrics():
    keys = (
        "num_requests_running",
        "num_requests_waiting",
        "num_preemptions_total",
        "request_success_total",
        "generation_tokens_total",
        "prompt_tokens_total",
        "prefix_cache_hits_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total",
    )
    with api("metrics") as r:
        result = {}
        for key, val in re.findall(r"^vllm:(\w+)\{[^}]*\} (\S+)", r.read().decode(), re.M):
            if key in keys:
                result[key] = result.get(key, 0) + int(float(val))
    require(all(k in result for k in keys), "Missing vLLM counters")
    return result


def health():
    m = {
        k: int(v) * 1024
        for k, v in re.findall(r"^(\w+):\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)
    }
    pressure = [
        float(Path("/proc/pressure", name).read_text().split("avg10=")[1].split()[0])
        for name in ("memory", "io", "cpu")
    ]
    swap = int(re.search(r"pswpout (\d+)", Path("/proc/vmstat").read_text())[1])
    return m["MemAvailable"] / G, m["MemFree"] / G, *pressure, swap


def build_active():
    # A Rust build started midway through a fill on the study host.
    for entry in Path("/proc").glob("[0-9]*/comm"):
        try:
            if entry.read_bytes().strip() in (b"cargo", b"rustc"):
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return False


def check_pressure(current, initial, staging=False):
    avail, free, mem, io, cpu, swap = current
    # Check free pages and available memory independently.
    require(
        avail >= MIN_AVAILABLE
        and free >= 2
        and mem < 0.25
        and (staging or io < 5)
        and cpu < 10
        and swap == initial[-1],
        f"Host pressure or swap activity {avail:.2f} {free:.2f} {mem} {io} {cpu}",
        Unsettled,
    )


def guard(base, initial, staging=False):
    require(not build_active(), "Wait for active Rust builds to finish", Unsettled)
    check_pressure(health(), initial, staging)
    now = metrics()
    require(
        not now["num_requests_running"]
        and not now["num_requests_waiting"]
        and all(
            now[k] == base[k]
            for k in ("request_success_total", "prompt_tokens_total", "generation_tokens_total")
        ),
        "Server activity detected",
        Unsettled,
    )


class Table:
    def __init__(self, path, layer, end):
        self.f = path.open("rb", buffering=0)
        self.fd = self.f.fileno()
        st = os.fstat(self.fd)
        require(
            mmap.PAGESIZE == PAGE
            and st.st_uid == os.getuid()
            and stat.S_ISREG(st.st_mode)
            and not st.st_mode & 0o222
            and not path.is_symlink(),
            "Expected owned read-only model file",
        )
        n = int.from_bytes(self.f.read(8), "little")
        require(0 < n <= 4096, "Invalid shard")
        tensor = json.loads(self.f.read(n))[f"layers.{layer}.engram.embed.weight"]
        lo, hi = tensor["data_offsets"]
        require(
            tensor["dtype"] == "F8_E4M3"
            and tensor["shape"][1] == 256
            and lo == 0
            and math.ceil((hi + n + 8) / PAGE) * PAGE == end,
            "Unsupported Engram layout",
        )
        self.end = end
        self.mapping = mmap.mmap(self.fd, end, access=mmap.ACCESS_COPY)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mapping))

    def mask(self, lo, hi):
        buf = (ctypes.c_ubyte * ((hi - lo) // PAGE))()
        rc = LIB.mincore(ctypes.c_void_p(self.ptr + lo), ctypes.c_size_t(hi - lo), buf)
        require(rc == 0, "mincore failed")
        return bytes(buf)

    def resident(self):
        return self.end - self.mask(0, self.end).count(0) * PAGE

    def populate(self, lo, hi):
        # Buffered reads avoid huge-page faults on already hot spans.
        for offset in range(lo, hi, 2 * M):
            size = min(2 * M, hi - offset)
            require(len(os.pread(self.fd, size, offset)) == size, "Short read")


def residency_goal(target):
    if target == "full":
        return sum(LIMITS) / G
    require(
        isinstance(target, str)
        and target.isascii()
        and target.isdecimal()
        and 1 <= int(target) <= 183
        and str(int(target)) == target,
        "Unsupported residency",
    )
    return int(target)


def boundaries(target):
    if target == "full":
        return LIMITS
    return (residency_goal(target) * G // 2,) * 2


def evict_tail(tables, target, base, initial):
    for t, lo in zip(tables, boundaries(target)):
        if lo < t.end:
            guard(base, initial)
            os.posix_fadvise(t.fd, lo, t.end - lo, os.POSIX_FADV_DONTNEED)


def verified_hold(holder, target):
    held = 0
    if holder is not None:
        info = json.loads(holder.read_text())
        pid = int(info["pid"])
        size = info["locked"]
        status = Path(f"/proc/{pid}/status").read_text()
        actual = int(re.search(r"^VmLck:\s+(\d+)", status, re.M)[1]) * 1024
        require(
            "fitq-v2-tables.service" in Path(f"/proc/{pid}/cgroup").read_text()
            and actual == size == info["resident"] == info["mapped_locked"] == sum(info["shards"])
            and len(info["shards"]) == 2
            and all(0 <= size <= limit for size, limit in zip(info["shards"], boundaries(target)))
            and abs(time.time() - info["at"]) < 120,
            "Holder unverified or outside expected range",
        )
        held = size / G
    return held


def host_room(holder, target):
    held = verified_hold(holder, target)
    goal = residency_goal(target)
    require(
        health()[0] + held >= MIN_AVAILABLE + goal, "Insufficient margin to keep this residency", Unsettled
    )
    return held


def stage(tables, target, base, initial, holder):
    # Leave half the requested working set in each shard.
    held = host_room(holder, target)
    print(json.dumps(dict(held=held)), flush=True)
    ends = boundaries(target)
    if target != "full":
        evict_tail(tables, target, base, initial)
    # A production host may have ample MemAvailable yet still swap when Linux
    # has to reclaim clean pages in a burst. Require actual unused pages too.
    deficit = sum(t.mask(0, end).count(0) * PAGE for t, end in zip(tables, ends))
    require(health()[1] >= deficit / G + 4, "Wait for missing rows plus 4 GiB of free pages", Unsettled)
    guard(base, initial)
    try:
        with ThreadPoolExecutor(6) as pool:
            for cycle in range(3):
                todo = []
                for t, end in zip(tables, ends):
                    bitmap = t.mask(0, end)
                    for lo in range(0, end, 64 * M):
                        hi = min(lo + 64 * M, end)
                        missing = bitmap[lo // PAGE : hi // PAGE].count(0)
                        if missing:
                            todo.append((missing, t, lo, hi))
                if not todo:
                    break
                # Resolve sparse gaps before the contiguous tail.
                todo.sort(key=lambda x: x[0])
                tick = CLOCK()
                for k in range(0, len(todo), 6):
                    if CLOCK() - tick > 0.6:
                        guard(base, initial, True)
                        host_room(holder, target)
                        tick = CLOCK()
                    if k % 96 == 0 and k:
                        print(
                            json.dumps(
                                dict(blocks_done=k, blocks_total=len(todo), free=round(health()[1], 2))
                            ),
                            flush=True,
                        )
                    tasks = [pool.submit(t.populate, lo, hi) for _, t, lo, hi in todo[k : k + 6]]
                    for job in tasks:
                        job.result()
                print(
                    json.dumps(
                        dict(pass_number=cycle + 1, resident=report_residency(tables), health=health()[:5])
                    ),
                    flush=True,
                )
    finally:
        for t in tables:
            t.mapping.madvise(mmap.MADV_DONTNEED)
    for _ in range(60):
        guard(base, initial, True)
        if health()[3] < 5:
            break
        time.sleep(1)
    guard(base, initial)


def workers():
    found = {}
    for fn in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            with fn.open("rb") as f:
                name = f.read(32)
        except OSError:
            continue
        if re.match(rb"^VLLM::Worker_TP[012]\b", name):
            found[fn.parent.name] = int(
                re.search(r"^read_bytes: (\d+)", (fn.parent / "io").read_text(), re.M)[1]
            )
    require(len(found) == 3, "Expected three TP workers")
    return found


def worker_memory(pids):
    """Snapshot cgroup v2 costs separately from the model file cache."""
    groups = {Path(f"/proc/{pid}/cgroup").read_text().strip() for pid in pids}
    if len(groups) != 1:
        return {}
    group = groups.pop()
    if not group.startswith("0::/") or group == "0::/" or "\n" in group:
        return {}
    root = Path("/sys/fs/cgroup") / group[4:]
    try:
        stats = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
        swap = int((root / "memory.swap.current").read_text())
        used = sum(int(stats[k]) for k in ("anon", "shmem", "kernel"))
        return dict(nonfile_gib=round(used / G, 4), swapped_gib=round(swap / G, 4))
    except (OSError, KeyError):
        return {}


def report_residency(tables):
    return round(sum(t.resident() for t in tables) / G, 5)


def open_tables(folder):
    return [
        Table(folder / f"model-000{i}-of-00048.safetensors", layer, limit)
        for i, layer, limit in zip((47, 48), (1, 14), LIMITS)
    ]


def prepare(tables, target, holder):
    base, initial = metrics(), health()
    guard(base, initial)
    start = CLOCK()
    before = report_residency(tables)
    guard(base, initial)
    print(json.dumps(dict(stage=target, before=before, available=round(initial[0], 2))), flush=True)
    if target != "observe":
        stage(tables, target, base, initial, holder)
    now = report_residency(tables)
    print(
        json.dumps(dict(ready=now, seconds=round(CLOCK() - start, 2), free=round(health()[1], 2))), flush=True
    )
    if target != "observe":
        require(
            abs(now - residency_goal(target)) < 0.05,
            "Failed to establish requested residency",
            Unsettled,
        )
    return now


def prompt(seed, slot, n, *, variant=None):
    key = f"{seed}:{slot}"
    rng = random.Random(key if variant is None else f"{key}:{variant}")
    records = "\n".join(
        f"module {i:06} label {rng.getrandbits(48):012x} build {rng.randrange(10000)}" for i in range(n // 10)
    )
    task = "Write a complete Python parser for the manifest above. Validate rows, filter by build number, sort and export a CSV. Include extensive unit tests. Output source only."
    if variant is not None:
        records = f"Audit key {audit_key(seed, slot)}\n" + records
        task = "Begin your answer with the exact audit key from the first record. " + task.removesuffix(
            " Output source only."
        )
    body = dict(
        model=MODEL,
        messages=[dict(role="user", content=records + "\n\n" + task)],
        chat_template_kwargs=dict(enable_thinking=False),
    )
    with api("tokenize", body) as f:
        ids = json.load(f)["tokens"]
    require(len(ids) > n > 256, "Unexpected tokenization")
    return ids[: n - 128] + ids[-128:]


def audit_key(seed, slot):
    return hashlib.sha256(f"manifest:{seed}:{slot}".encode()).hexdigest()[:12]


def request(tokens, limit, barrier, timeout=90, first=None, key=None):
    data = dict(
        model=MODEL,
        prompt=tokens,
        cache_salt=uuid.uuid4().hex,
        temperature=0.0,
        max_tokens=limit,
        min_tokens=limit,
        ignore_eos=True,
        stream=True,
        stream_options=dict(include_usage=True),
    )
    stamps = []
    answer = []
    usage = None
    reason = None
    done = False
    barrier.wait(timeout=10)
    start = CLOCK()
    with api("v1/completions", data, timeout=timeout) as f:
        for line in f:
            if not line.startswith(b"data: "):
                continue
            if line.startswith(b"data: [DONE]"):
                done = True
                break
            d = json.loads(line[6:])
            require("error" not in d, "Inference error")
            usage = d.get("usage") or usage
            for choice in d.get("choices", []):
                reason = choice.get("finish_reason") or reason
                if choice.get("text"):
                    stamps.append(CLOCK())
                    answer.append(choice["text"])
                    if first is not None:
                        first.set()
    require(
        done
        and reason == "length"
        and usage
        and usage["completion_tokens"] == limit
        and usage["prompt_tokens"] == len(tokens)
        and len(stamps) > 1,
        "Incomplete response",
    )
    text = "".join(answer)
    return start, stamps, CLOCK(), hashlib.sha256(text.encode()).hexdigest(), key is None or key in text[:256]


def streams(prompts, limits, timeout, mixed, keys):
    """In a join trial, start the fourth client only after the other three stream."""
    count = len(prompts)
    require(not mixed or count == 4, "A join requires four clients")
    barrier = threading.Barrier(count - int(mixed))
    started = [threading.Event() for _ in range(count)]
    with ThreadPoolExecutor(count) as pool:
        jobs = []
        for i, tokens in enumerate(prompts):
            if mixed and i == 3:
                for event in started[:3]:
                    require(event.wait(timeout), "Missing stream before join")
                require(not any(job.done() for job in jobs), "An incumbent finished before the join", Discard)
                barrier = threading.Barrier(1)
            jobs.append(pool.submit(request, tokens, limits[i], barrier, timeout, started[i], keys[i]))
        rows = [job.result() for job in jobs]
    if mixed:
        require(
            all(ts[0] <= rows[3][0] < ts[-1] for _, ts, *_ in rows[:3]),
            "No three-stream overlap at join",
            Discard,
        )
    return rows


def measure(tables, seed, n, limit, count, label, *, variant=None, mixed=False, timeout=90):
    initial = health()
    base = metrics()
    guard(base, initial)
    inputs = [4096] * 3 + [n] if mixed else [n] * count
    limits = [8192] * 3 + [limit] if mixed else [limit] * count
    prompts = [prompt(seed, i, length, variant=variant) for i, length in enumerate(inputs)]
    keys = [audit_key(seed, i) if variant is not None else None for i in range(count)]
    if label not in ("full", "observe"):
        evict_tail(tables, label, base, initial)
    pre = report_residency(tables)
    if label != "observe":
        require(abs(pre - residency_goal(label)) < 0.05, "Residency drift", Unsettled)
    guard(base, initial)
    reads = workers()
    rows = streams(prompts, limits, timeout, mixed, keys)
    after = workers()
    end_health = health()
    require(reads.keys() == after.keys() and all(after[p] >= r for p, r in reads.items()), "Workers changed")
    for _ in range(15):
        last = metrics()
        delta = {k: last[k] - base[k] for k in base}
        if delta["request_success_total"] >= count and delta["generation_tokens_total"] >= sum(limits):
            break
        time.sleep(0.2)
    gaps = sorted((b - a) * 1000 for _, ts, *_ in rows for a, b in zip(ts, ts[1:]))
    wall = max(x[2] for x in rows) - min(x[0] for x in rows)
    first = max(x[1][0] - x[0] for x in rows)
    decode = max(x[1][-1] for x in rows) - min(x[1][0] for x in rows)
    post = report_residency(tables)
    entry = dict(
        label=label,
        seed=seed,
        clients=count,
        prompt=n,
        output=limit,
        before_gib=pre,
        after_gib=post,
        reads_mib=round((sum(after.values()) - sum(reads.values())) / M, 4),
        ttft_ms=round(1000 * first, 3),
        wall_s=round(wall, 5),
        wall_tps=round(sum(limits) / wall, 3),
        decode_tps=round((sum(limits) - count) / decode, 3),
        gap99_ms=round(gaps[math.ceil(len(gaps) * 0.99) - 1], 3),
        gap95_ms=round(gaps[math.ceil(len(gaps) * 0.95) - 1], 3),
        max_gap_ms=round(max(gaps), 3),
        accepted=delta["spec_decode_num_accepted_tokens_total"],
        draft=delta["spec_decode_num_draft_tokens_total"],
        preempt=delta["num_preemptions_total"],
        prefix=delta["prefix_cache_hits_total"],
        swap_out=end_health[-1] - initial[-1],
        output_hash=[x[3] for x in rows],
        mem_psi=end_health[2],
        cpu_psi=end_health[4],
        **worker_memory(after),
    )
    if variant is not None:
        entry.update(
            recalled=sum(x[4] for x in rows),
            inputs=inputs,
            limits=limits,
            per_client_tps=[round((k - 1) / (x[1][-1] - x[1][0]), 3) for k, x in zip(limits, rows)],
        )
    if mixed:
        join = rows[3][0]
        pauses = sorted((b - a) * 1000 for _, ts, *_ in rows[:3] for a, b in zip(ts, ts[1:]) if b >= join)
        entry.update(
            incumbent_p99_ms=round(pauses[math.ceil(0.99 * len(pauses)) - 1], 3),
            incumbent_max_ms=round(max(pauses), 3),
            join_ttft_ms=round((rows[3][1][0] - join) * 1000, 3),
        )
    try:
        # A 256K prefill can raise I/O pressure by itself. The study settles before its next trial.
        check_pressure(end_health, initial, staging=variant is not None)
    except RuntimeError:
        entry["valid"] = False
        print(json.dumps(entry), flush=True)
        raise
    entry["valid"] = (
        not build_active()
        and not any(entry[k] for k in ("preempt", "prefix", "swap_out"))
        and delta["generation_tokens_total"] == sum(limits)
        and delta["prompt_tokens_total"] == sum(inputs)
        and delta["request_success_total"] == count
        and not last["num_requests_running"]
        and not last["num_requests_waiting"]
    )
    print(json.dumps(entry), flush=True)
    require(entry["valid"], f"Build activity or counter mismatch {delta}", Unsettled)
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--holder", type=Path, help="Live V2 lock status for headroom accounting")
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--stage", choices=["observe", *LEVELS, "full"], default="observe")
    p.add_argument(
        "--allow-cache-change",
        action="store_true",
        help="Permit temporary eviction of uncovered clean rows or warming model files",
    )
    p.add_argument(
        "--run", action="append", help="Send synthetic requests, as seed,clients,input_tokens,output_tokens"
    )
    opts = p.parse_args()
    if opts.stage != "observe" and not opts.allow_cache_change:
        p.error("Explicit --allow-cache-change required")
    jobs = []
    for job in opts.run or []:
        seed, count, n, limit = map(int, job.split(","))
        require(1 <= count <= 4 and 512 <= n <= 32768 and 32 <= limit <= 4096, "Outside test range")
        jobs.append((seed, count, n, limit))
    with api("v1/models") as response:
        require(any(m.get("id") == MODEL for m in json.load(response)["data"]), "Wrong model")
    tables = open_tables(opts.tables)
    workers()
    prepare(tables, opts.stage, opts.holder)
    for seed, count, n, limit in jobs:
        for _ in range(45):
            if health()[3] < 5:
                break
            time.sleep(1)
        measure(tables, seed, n, limit, count, opts.stage)


if __name__ == "__main__":
    main()
