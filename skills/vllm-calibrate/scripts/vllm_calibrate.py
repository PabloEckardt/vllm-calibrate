#!/usr/bin/env python3
"""vLLM calibration scout. Linux probes, local or over SSH, and offline trial scoring."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import http.client
import json
import math
import mmap
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import socket
import stat
import statistics as stats
import subprocess
import sys
import time

G = 1 << 30
M = 1 << 20
FITQ = "deepseek-v4.1-flash-1214-fitq"
ROWS = 196613853184 / G
# e2_generations.py, median warm 512-token decode envelope and max cold TTFT.
HISTORY = [
    ("1 × 4K", 147.669215, 136.396391, 172.591919, 3.9543, 3.9948, 3.1389),
    ("4 × 4K", 173.417900, 171.437801, 247.630020, 18.8765, 19.3100, 10.9937),
    ("4 × 32K", 172.588589, 183.941843, 255.761081, 143.1406, 164.8603, 80.3323),
]
GEN_GT = {1: 2.5, 2: 5, 3: 8, 4: 16, 5: 32}
NET_FS = {"nfs", "nfs4", "cifs", "smb3", "fuse.sshfs", "ceph", "9p", "lustre"}
METRICS = (
    "num_requests_running",
    "num_requests_waiting",
    "num_preemptions_total",
    "generation_tokens_total",
    "prompt_tokens_total",
    "kv_cache_usage_perc",
    "spec_decode_num_accepted_tokens_total",
    "spec_decode_num_draft_tokens_total",
)


def number(value, kind=float):
    try:
        x = kind(value)
        return x if math.isfinite(x) and x >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def read(path, limit=65536):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read(limit).strip()
    except (OSError, ValueError):
        return ""


def document(path):
    try:
        value = json.loads(read(path, 2 * M))
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def command(*args, timeout=6):
    try:
        res = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env={**os.environ, "LC_ALL": "C"},
            timeout=timeout,
            text=True,
            errors="replace",
        )
        if not res.returncode:
            return re.sub(r"\x1b\[[0-9;]*m", "", res.stdout).strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def local_get(port, route):
    if not port:
        return ""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", route)
        res = conn.getresponse()
        if res.status == 200:
            return res.read(4 * M).decode("utf8", "replace")
    except (OSError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    return ""


def metrics(port):
    out = {}
    for line in local_get(port, "/metrics").splitlines():
        found = re.match(r"^vllm:(\w+)(?:\{.*\})?\s+(\S+)", line)
        if found and found[1] in METRICS:
            val = number(found[2])
            if val is None:
                continue
            k = found[1]
            out[k] = max(val, out.get(k, 0)) if k == "kv_cache_usage_perc" else out.get(k, 0) + val
    return out


def service(port):
    try:
        models = json.loads(local_get(port, "/v1/models")).get("data", [])
        return [
            {"id": str(x["id"])[:160], "context": number(x.get("max_model_len"), int)}
            for x in models[:16]
            if isinstance(x, dict) and "id" in x
        ]
    except (ValueError, AttributeError, TypeError):
        return []


def pressure(kind):
    line = read("/proc/pressure/" + kind)
    match = re.search(r"some avg10=(\S+)", line)
    return number(match[1]) if match else None


def memory():
    mem = {k: int(v) / 1048576 for k, v in re.findall(r"^(\w+):\s+(\d+) kB", read("/proc/meminfo"), re.M)}
    out = {k: mem.get(k) for k in ("MemTotal", "MemAvailable", "MemFree", "Mlocked", "Cached")}
    out["swap_used"] = mem["SwapTotal"] - mem["SwapFree"] if {"SwapTotal", "SwapFree"} <= mem.keys() else None
    out["psi"] = pressure("memory")
    out["io_psi"] = pressure("io")
    out["lock_limit_mib"] = None
    if sys.platform == "linux":
        import resource

        lim = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        out["lock_limit_mib"] = lim / M if lim >= 0 else None
    # Respect the smallest upstream cgroup limit, including a container's namespace root.
    root = Path("/sys/fs/cgroup")
    group = cgroup("self")
    limits = []
    while group and group.is_relative_to(root):
        high = number(read(group / "memory.max"), int)
        live = number(read(group / "memory.current"), int)
        if high is not None and live is not None:
            limits.append((high - live, high))
        group = group.parent
    if limits:
        remaining, limit = min(limits)
        out.update(cgroup_headroom=max(0, remaining / G), cgroup_limit=limit / G)
    return out


def cgroup(pid):
    for line in read(f"/proc/{pid}/cgroup").splitlines():
        if line.startswith("0::/") and ".." not in Path(line[3:]).parts:
            return Path("/sys/fs/cgroup") / line[4:]
    return None


def cpu():
    content = read("/proc/cpuinfo")
    model = re.search(r"^model name\s*:\s*(.*)", content, re.M)
    allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)
    cores = {read(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list") for i in allowed}
    nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*")))
    return dict(
        model=model[1] if model else platform.machine(),
        threads=len(allowed),
        cores=len(cores - {""}) or None,
        numa_nodes=nodes or None,
        load1=os.getloadavg()[0],
        psi=pressure("cpu"),
    )


def ceiling(gen, width):
    """One direction, GB/s after line coding and before packet overhead."""
    if gen in GEN_GT and width and 1 <= width <= 32:
        return GEN_GT[gen] * width / 8 * (0.8 if gen < 3 else 128 / 130)
    return None


def pcie(path):
    def gen(kind):
        gt = number(read(path / f"{kind}_link_speed").split(" ")[0])
        return next((k for k, v in GEN_GT.items() if gt == v), None)

    cor = re.search(r"^TOTAL_ERR_COR\s+(\d+)", read(path / "aer_dev_correctable"), re.M)
    return dict(
        gen=gen("current"),
        width=number(read(path / "current_link_width"), int),
        max_gen=gen("max"),
        max_width=number(read(path / "max_link_width"), int),
        numa=number(read(path / "numa_node"), int),
        aer=int(cor[1]) if cor else None,
    )


def matrix(text):
    rows, columns = {}, []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if not columns:
            columns = [int(s[3:]) for s in parts if re.fullmatch(r"GPU\d+", s)]
        elif re.fullmatch(r"GPU\d+", parts[0]):
            for index, val in zip(columns, parts[1:]):
                rows[int(parts[0][3:]), index] = val
    return rows


def workers():
    found = {}
    out = command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits")
    for row in csv.reader(out.splitlines(), skipinitialspace=True):
        if len(row) != 2 or not row[1].isdigit():
            continue
        pid = int(row[1])
        name = read(f"/proc/{pid}/cmdline", 38)
        rank = re.match(r"^VLLM::Worker_TP(\d+)\b", name)
        if rank:
            found.setdefault(row[0], []).append((int(rank[1]), pid))
    return found


def gpu_snapshot(session):
    base = "index,uuid,name,pci.bus_id,memory.total,memory.free,utilization.gpu"
    extra = (
        "compute_cap,power.limit,temperature.gpu,pcie.link.gen.current,pcie.link.width.current,"
        "pcie.link.gen.max,pcie.link.width.max"
    )
    out = ""
    for fields in (base + "," + extra, base):
        out = command("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
        if out:
            break
    ranks, gpus = workers() if out else {}, []
    container = session.get("id") or ""
    for row in csv.reader(out.splitlines(), skipinitialspace=True):
        if len(row) < 7 or not row[0].isdigit():
            continue
        idx, uid, name, pci, total, free, util = row[:7]
        bdf = re.sub(r"^0000([0-9A-Fa-f]{4}:)", r"\1", pci).lower()
        if not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]", bdf):
            continue
        link = pcie(Path("/sys/bus/pci/devices") / bdf)
        ext = row[7:] + [""] * 7
        for k, val in zip(("gen", "width", "max_gen", "max_width"), ext[3:]):
            link[k] = number(val, int) or link[k]
        jobs = ranks.get(uid, [])
        same = [(rank, pid) for rank, pid in jobs if container and container in read(f"/proc/{pid}/cgroup")]
        rank, pid = same[0] if len(same) == 1 else (None, None)
        gpus.append(
            dict(
                index=int(idx),
                name=name,
                bus=bdf,
                total_mib=number(total),
                free_mib=number(free),
                util_pct=number(util),
                sm=number(ext[0]),
                power_limit_w=number(ext[1]),
                temp_c=number(ext[2]),
                **link,
                rank=rank,
                worker_count=len(jobs),
                _pid=pid,
            )
        )
    return gpus


def pci_inventory():
    """Fallback visibility only. PCI bus order is not a CUDA device index."""
    found = []
    for dev in sorted(Path("/sys/bus/pci/devices").glob("*")):
        if read(dev / "vendor") != "0x10de" or not read(dev / "class").startswith("0x03"):
            continue
        row = command("lspci", "-D", "-s", dev.name, timeout=2)
        label = row.split(": ", 1)[-1].strip()[:120] or "NVIDIA display/compute controller"
        found.append(dict(bus=dev.name, label=label, **pcie(dev)))
    return found


def traffic():
    vals = {}
    for row in command("nvidia-smi", "dmon", "-s", "t", "-c", "1").splitlines():
        parts = row.split()
        if len(parts) == 3 and parts[0].isdigit():
            vals[int(parts[0])] = [number(x) for x in parts[1:]]
    return vals


def connections(ids):
    topo = matrix(command("nvidia-smi", "topo", "-m"))
    peer = matrix(command("nvidia-smi", "topo", "-p2p", "r"))
    return [
        dict(a=a, b=b, path=topo.get((a, b)), ab=peer.get((a, b)), ba=peer.get((b, a)))
        for n, a in enumerate(ids)
        for b in ids[n + 1 :]
    ]


def select(gpus, ids, profile):
    by_id = {g["index"]: g for g in gpus}
    if ids is not None:
        if len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
            raise ValueError("Invalid or missing GPU indices. Detected " + str(sorted(by_id)))
        return ids, "explicit order"
    if profile == "fitq":
        matched = sorted((g["rank"], g["index"]) for g in gpus if g["rank"] is not None)
        if [rank for rank, i in matched] == [0, 1, 2]:
            return [i for rank, i in matched], "live FitQ worker ranks"
        a100s = [g["index"] for g in gpus if "A100" in g["name"] and (g["total_mib"] or 0) >= 79000]
        if len(a100s) == 3:
            return a100s, "three A100 candidates, verify rank order"
    active = [g for g in gpus if g["worker_count"]]
    group = active or gpus
    if group and len({(g["name"], g["total_mib"]) for g in group}) == 1:
        return [g["index"] for g in group], "vLLM process candidates" if active else "homogeneous candidates"
    return [], "mixed inventory, select --gpus" if gpus else "NVIDIA data unavailable"


def physical(device, visited=None):
    """Walk through dm-crypt, LVM and partitions; count each backing device once."""
    visited = set() if visited is None else visited
    if not device.exists():
        return set()
    device = device.resolve()
    if device in visited:
        return set()
    visited.add(device)
    if (device / "partition").exists():
        return physical(device.parent, visited)
    slaves = list((device / "slaves").glob("*"))
    if not slaves:
        return {device.name}
    return set().union(*(physical(child, visited) for child in slaves))


def disk_leaves(path, st_dev, mount):
    # Btrfs subvolumes use synthetic st_dev values. Use the FS's actual device members.
    if mount == "btrfs":
        fsid = command("findmnt", "-no", "UUID", "-T", str(path))
        if re.fullmatch(r"[A-Fa-f0-9-]{36}", fsid):
            members = list((Path("/sys/fs/btrfs") / fsid / "devices").glob("*"))
            if members:
                return set().union(*(physical(member) for member in members))
        sources = command("findmnt", "-n", "--nofsroot", "-o", "SOURCES", "-T", str(path))
        leaves = set()
        for dev in sources.splitlines():
            if not dev.startswith("/dev/"):
                continue
            try:
                device = Path(dev).stat()
            except OSError:
                continue
            if stat.S_ISBLK(device.st_mode):
                num = device.st_rdev
                leaves.update(physical(Path(f"/sys/dev/block/{os.major(num)}:{os.minor(num)}")))
        return leaves
    return physical(Path(f"/sys/dev/block/{os.major(st_dev)}:{os.minor(st_dev)}"))


def disks(path):
    st = path.stat()
    usage = shutil.disk_usage(path)
    mount = command("findmnt", "-no", "FSTYPE", "-T", str(path)) or None
    drives = []
    for name in sorted(disk_leaves(path, st.st_dev, mount)):
        root = Path("/sys/class/block") / name
        rotary = read(root / "queue/rotational")
        kind = (
            "NVMe"
            if name.startswith("nvme")
            else "rotating"
            if rotary == "1"
            else "non-rotating"
            if rotary == "0"
            else "unknown"
        )
        drives.append(
            dict(
                name=name,
                kind=kind,
                model=read(root / "device/model") or None,
                **pcie(root / "device/device"),
            )
        )
    return dict(
        path=str(path),
        filesystem=mount,
        free_gib=usage.free / G,
        total_gib=usage.total / G,
        network=mount in NET_FS,
        devices=drives,
    )


def swap_counts():
    vm = read("/proc/vmstat")
    return {k: int(v) for k, v in re.findall(r"^(pswpin|pswpout) (\d+)$", vm, re.M)}


def io_start(drives):
    out = {}
    for disk in drives:
        data = read("/sys/class/block/" + disk["name"] + "/stat").split()
        if len(data) >= 11:
            out[disk["name"]] = [int(k) for k in data[:11]]
    return out


def io_finish(drives, start, seconds):
    after = io_start(drives)
    for disk in drives:
        name = disk["name"]
        if name in start and name in after and seconds > 0:
            diff = [b - a for a, b in zip(start[name], after[name])]
            if any(diff[i] < 0 for i in (0, 2, 3, 4, 6, 7, 9)):
                continue
            disk.update(
                read_mib_s=diff[2] / 2048 / seconds,
                write_mib_s=diff[6] / 2048 / seconds,
                read_ms=diff[3] / diff[0] if diff[0] else None,
                write_ms=diff[7] / diff[4] if diff[4] else None,
                busy_pct=min(100, diff[9] / seconds / 10),
            )


def sample_memory():
    # Single-thread copy including cache effects, not a DRAM channel peak test.
    src, dst = bytearray(64 * M), bytearray(64 * M)
    runs = []
    for _ in range(5):
        begin = time.perf_counter()
        dst[:] = src
        runs.append(len(src) / 1e9 / max(1e-9, time.perf_counter() - begin))
    return stats.median(runs)


def sample_ssd(path, idle):
    """One outstanding read. Never write, advise cache eviction or read a device."""
    if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
        raise ValueError("Direct reads unavailable")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size < 32 * M:
        raise ValueError("Supply a regular, non-symlink file of at least 32 MiB with --storage")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        if not os.path.samestat(opened, info) or not stat.S_ISREG(opened.st_mode):
            raise ValueError("File changed during check")
        if opened.st_blocks * 512 < opened.st_size * 0.95:
            raise ValueError("Sparse or compressed file is unsuitable for this sample")
        start = time.monotonic()
        rng = random.Random(1214)
        with mmap.mmap(-1, M) as buf, memoryview(buf) as view:

            def one(offset, size):
                if time.monotonic() - start > 6:
                    raise ValueError("Direct read time budget reached")
                before = time.perf_counter()
                n = os.preadv(fd, [view[:size]], offset)
                elapsed = max(1e-9, time.perf_counter() - before)
                if n != size:
                    raise ValueError("Short direct read")
                return elapsed

            seq, rand = [], []
            for i in range(4):
                if not idle():
                    raise ValueError("New load detected")
                seq.extend(one((i * 8 + j) * M, M) for j in range(8))
            for _ in range(4):
                if not idle():
                    raise ValueError("New load detected")
                rand.extend(one(4096 * rng.randrange(opened.st_size // 4096), 4096) for _ in range(16))
        return dict(
            seq_mib_s=len(seq) / sum(seq),
            p50_us=stats.median(rand) * 1e6,
            p95_us=sorted(rand)[math.ceil(0.95 * len(rand)) - 1] * 1e6,
            seq_mib=len(seq),
            random_4k=len(rand),
        )
    finally:
        os.close(fd)


def process_reads():
    value = re.search(r"^read_bytes:\s+(\d+)", read("/proc/self/io"), re.M)
    return int(value[1]) if value else None


def trace_reads(path, idle, devices):
    # Measure the end-to-end path and the backing device separately. Physical counters
    # include every user, split requests, dm-crypt and filesystem metadata.
    before = process_reads()
    physical = [{"name": dev["name"]} for dev in devices]
    counts = io_start(physical)
    started = time.monotonic()
    result = sample_ssd(path, idle)
    elapsed = time.monotonic() - started
    io_finish(physical, counts, elapsed)
    after = process_reads()
    result["device_window_s"] = elapsed
    result["device_window"] = physical
    if before is not None and after is not None and after >= before:
        result["process_read_mib"] = (after - before) / M
    for drive in physical:
        if "read_mib_s" in drive:
            drive["read_mib"] = drive["read_mib_s"] * elapsed
            drive["write_mib"] = drive["write_mib_s"] * elapsed
    return result


def microprobe(port, first, last, gpus, disk, path, serving=False):
    result = {}
    if any(g.get("aer_delta", 0) > 0 for g in gpus + disk["devices"]):
        return {"deferred": "PCIe error counters increased during the survey"}

    def idle():
        now = metrics(port)
        if port and (serving or first or last or now or any(x["worker_count"] for x in gpus)):
            if any(
                not {
                    "num_requests_running",
                    "num_requests_waiting",
                    "generation_tokens_total",
                    "prompt_tokens_total",
                }
                <= snap.keys()
                for snap in (first, last, now)
            ):
                return False
        for k in ("num_requests_running", "num_requests_waiting"):
            if any(snap.get(k, 0) for snap in (first, last, now)):
                return False
        if any(
            first.get(k) != last.get(k) or last.get(k) != now.get(k)
            for k in ("generation_tokens_total", "prompt_tokens_total")
        ):
            return False
        mem = memory()
        return (
            (mem["MemAvailable"] or 0) >= 3
            and (mem["MemFree"] or 0) >= 0.5
            and mem.get("cgroup_headroom", 1) >= 0.5
            and (mem["psi"] or 0) < 0.25
            and (mem["io_psi"] or 0) < 5
            and (pressure("cpu") or 0) < 10
        )

    if (
        any((g["util_pct"] or 0) > 15 for g in gpus)
        or not idle()
        or (not port and any(g["worker_count"] for g in gpus))
    ):
        return {
            "deferred": "Inference, GPU activity, unconfirmed idle state or host pressure. Retry when quiet."
        }
    result["copy_gb_s"] = sample_memory()
    if disk["network"] or not disk["devices"]:
        result["disk_skip"] = "A confirmed local block-backed path is required"
    elif any(d.get("busy_pct", 100) >= 25 for d in disk["devices"]):
        result["disk_skip"] = "Device already busy during survey"
    else:
        try:
            result.update(trace_reads(path, idle, disk["devices"]))
        except (OSError, ValueError) as exc:
            result["disk_skip"] = str(exc)
    return result


def fitq_status(session, gpus, home, matched):
    """Use allowlisted scalar facts only. Never import or execute server code."""
    if not matched:
        return {}
    root = home / "ds41-v2"
    key = session.get("key", "")
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{12}", key):
        return {}
    receipt = document(root / "results" / ("launch-" + key + ".json"))
    live = (
        receipt.get("session") == key
        and receipt.get("model") == FITQ
        and sorted(g["rank"] for g in gpus if g["rank"] is not None) == [0, 1, 2]
    )
    if not live:
        return {}
    cfg, args = session.get("env", {}), session.get("args", [])

    def option(name, kind=int):
        if name in args and args.index(name) + 1 < len(args):
            return number(args[args.index(name) + 1], kind)
        return None

    data = dict(
        profile="e2" if session.get("epyc_profile") == "e2" else "other",
        batch=option("--max-num-batched-tokens"),
        clients=option("--max-num-seqs"),
        tp=option("--tensor-parallel-size"),
        util=option("--gpu-memory-utilization", float),
        blocks=number(receipt.get("blocks"), int),
        row_gib=number(cfg.get("VLLM_ENGRAM_ROW_CACHE_GIB")),
        adaptive=cfg.get("EPYC_E2_ADAPTIVE") == "1",
        overlap=cfg.get("VLLM_SM80_PREFILL_REDUCE_OVERLAP") == "1",
    )
    try:
        plan = json.loads(cfg.get("EPYC_E2_DEFAULT", "{}"))["plan"]
        data["chunk"] = number(plan["chunk"], int)
    except (KeyError, ValueError, TypeError):
        pass
    # A MEMLOCK limit or a stale lock record is never counted as held RAM.
    hold = document(root / "work/table-lock.json")
    pid, n = number(hold.get("pid"), int), number(hold.get("locked"), int)
    if (
        pid
        and n is not None
        and hold.get("session") == key
        and hold.get("mode") in ("idle", "verified", "holding", "trimmed")
        and "fitq-v2-tables.service" in read(f"/proc/{pid}/cgroup")
    ):
        vm = re.search(r"^VmLck:\s+(\d+)", read(f"/proc/{pid}/status"), re.M)
        if (
            vm
            and int(vm[1]) * 1024 == n
            and n <= ROWS * G
            and (
                n == 0
                or (
                    hold.get("mapped_locked") == hold.get("resident") == n
                    and abs(time.time() - (number(hold.get("at")) or 0)) < 120
                )
            )
        ):
            data["held_gib"] = n / G
    worker = next((g["_pid"] for g in gpus if g.get("_pid")), None)
    cg = cgroup(worker) if worker else None
    if cg:
        for file, name in (
            ("memory.current", "used_gib"),
            ("memory.max", "limit_gib"),
            ("memory.swap.current", "swap_gib"),
        ):
            value = number(read(cg / file), int)
            if value is not None:
                data[name] = value / G
    return data


def default_store(home, profile):
    if profile == "fitq":
        folder = home / "ds41-a100/ssd-1214/engram"
        rows = folder / "model-00047-of-00048.safetensors"
        if rows.is_file():
            return rows
    return home


def capture(opts):
    if sys.platform != "linux":
        raise ValueError("Run on Linux, use --ssh HOST, or replay a saved report with --snapshot")
    home = Path.home()
    sess = document(home / "ds41-a100/run/session.json") if opts.profile != "stock" else {}
    port = opts.port if opts.port is not None else (8121 if sess or opts.profile == "fitq" else 8000)
    models = service(port)
    matched = any(x["id"] == FITQ for x in models)
    profile = ("fitq" if matched else "stock") if opts.profile == "auto" else opts.profile
    gpus = gpu_snapshot(sess)
    pci_only = pci_inventory() if not gpus else []
    ids, source = select(gpus, opts.gpus, profile)
    store = Path(opts.storage).expanduser().absolute() if opts.storage else default_store(home, profile)
    if not store.exists():
        raise ValueError(f"Missing storage path on the Linux target: {store}")
    disk = disks(store)
    disk["assumed"] = not opts.storage and store == home
    heads = connections(ids) if len(ids) > 1 else []
    first = metrics(port)
    swap_before = swap_counts()
    start = io_start(disk["devices"])
    clock = time.monotonic()
    flow = traffic() if gpus else {}
    time.sleep(max(0, opts.seconds - (time.monotonic() - clock)))
    interval = time.monotonic() - clock
    io_finish(disk["devices"], start, interval)
    swap_after = swap_counts()
    swap = {
        k: (swap_after[k] - v) * os.sysconf("SC_PAGE_SIZE") / M
        for k, v in swap_before.items()
        if swap_after.get(k, -1) >= v
    }
    last = metrics(port)
    for g in gpus:
        g["rx_mb_s"], g["tx_mb_s"] = flow.get(g["index"], (None, None))
        g["ceiling_gb_s"] = ceiling(g["gen"], g["width"])
        current = pcie(Path("/sys/bus/pci/devices") / g["bus"])["aer"]
        if current is not None and g["aer"] is not None and current >= g["aer"]:
            g["aer_delta"] = current - g["aer"]
    for leaf in disk["devices"]:
        path = Path("/sys/class/block") / leaf["name"] / "device/device"
        current = pcie(path)["aer"]
        if current is not None and leaf["aer"] is not None and current >= leaf["aer"]:
            leaf["aer_delta"] = current - leaf["aer"]
    if (
        profile == "fitq"
        and not disk["assumed"]
        and store.is_file()
        and store.name.startswith("model-00047-")
    ):
        files = [store, store.with_name("model-00048-of-00048.safetensors")]
        if all(p.is_file() for p in files):
            sums = command(
                "fincore",
                "--raw",
                "--bytes",
                "--noheadings",
                "--output",
                "RES",
                "--",
                *map(str, files),
                timeout=12,
            ).split()
            if len(sums) == 2 and all(n.isdigit() for n in sums):
                disk["file_cache_gib"] = sum(map(int, sums)) / G
    measured = {}
    if opts.probe:
        if pci_only:
            measured["deferred"] = "Cannot verify GPU idleness without driver telemetry"
        elif any(swap.values()):
            measured["deferred"] = "Swap activity during the passive interval"
        else:
            measured = microprobe(port, first, last, gpus, disk, store, bool(models))
    eng = fitq_status(sess, gpus, home, profile == "fitq" and matched)
    for g in gpus:
        g.pop("_pid", None)
    return dict(
        version=1,
        host=socket.gethostname(),
        utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        profile=profile,
        cpu=cpu(),
        memory=memory(),
        swap_mib=swap,
        gpus=gpus,
        pci_only=pci_only,
        selected=ids,
        selection=source,
        storage=disk,
        interval_s=interval,
        models=models,
        port=port,
        engine=eng,
        peers=heads,
        probe=measured,
        metrics=last,
        changes={
            k: last[k] - v for k, v in first.items() if k.endswith("_total") and k in last and last[k] >= v
        },
    )


def fitq_pages(length, clients, batch=1024):
    """1214 TP3 only. Eight growing groups plus sliding/circular pages and lookahead."""
    if length > 1048576 or not 1 <= clients <= 4 or length < 1:
        return None
    end = min(1048576, length + 16)
    growing = sum(n * ((end + w - 1) // w) for w, n in ((64, 1), (128, 3), (256, 1), (512, 3)))
    fixed = 3 + 43 * (3 + math.ceil(2 * batch / 64))
    return 64 + clients * (fixed + growing)


def equal_context(blocks, clients, batch):
    if not 1 <= clients <= 4 or not blocks:
        return None
    low, high = 0, 1048576 // 512
    while low < high:
        mid = (low + high + 1) // 2
        if fitq_pages(mid * 512, clients, batch) <= blocks:
            low = mid
        else:
            high = mid - 1
    return low * 512


def fmt(x, digits=1):
    return "?" if x is None else f"{x:,.{digits}f}"


def link(g):
    return f"Gen{g.get('gen') or '?'} ×{g.get('width') or '?'}"


def batch_candidates(fitq, sizes, clients, span, pool, capacity, allowed, context, slots):
    """One-budget-at-a-time trials. The launch profiler must reconfirm the pool for each budget."""
    trials = []
    for size in sizes:
        pages = fitq_pages(span, clients, size) if fitq else None
        needed = pages if fitq else clients * span
        bound = pool if fitq else capacity
        if not allowed:
            state = "Check device and model match"
        elif context and span > context:
            state = "Exceeds model length"
        elif slots and clients > slots:
            state = "Exceeds client limit"
        elif needed is None:
            state = "Outside tested geometry"
        elif bound is None:
            state = "Measure KV pool"
        elif needed > bound:
            state = "Over budget"
        else:
            state = "Fits estimate"
        limit = equal_context(pool, clients, size) if fitq else (capacity // clients if capacity else None)
        trials.append(dict(batch=size, needed=needed, pool=bound, limit=limit, state=state))
    return trials


def recommend(d, opts):
    fitq = d["profile"] == "fitq"
    clients = opts.clients
    prompt = opts.prompt_tokens or (262144 if fitq else 4096)
    reply = opts.reply_tokens or (8192 if fitq else 512)
    span = prompt + reply
    items = []

    def note(severity, title, body):
        items.append(dict(level=severity, title=title, text=body))

    gpu = {g["index"]: g for g in d["gpus"]}
    ranks = [gpu[i] for i in d["selected"]]
    engine, mem, disk = d["engine"], d["memory"], d["storage"]
    data = dict(clients=clients, prompt=prompt, reply=reply, sequence=span, items=items)
    known = ranks and all(g["total_mib"] for g in ranks)
    smallest = min(g["total_mib"] / 1024 for g in ranks) if known else None
    data["min_vram"] = smallest
    homogeneous = len({(g["name"], g["total_mib"]) for g in ranks}) == 1
    allowed = bool(known and homogeneous)
    if not ranks and d.get("pci_only"):
        note(
            "BLOCK",
            "Restore NVIDIA telemetry",
            "PCI sees an NVIDIA controller but nvidia-smi returned no usable GPU data. "
            "Check driver access and CUDA compatibility. PCI order cannot identify tensor ranks.",
        )
    elif not ranks:
        note(
            "BLOCK",
            "Select the inference GPUs",
            "No unambiguous device set. Check nvidia-smi and pass --gpus in tensor-rank order.",
        )
    elif not allowed:
        note(
            "BLOCK",
            "Resolve device placement",
            "Use a compatible rank group and measure memory on each rank before selecting tensor parallelism.",
        )
    if allowed and all(g.get("free_mib") is not None for g in ranks):
        free = min(g["free_mib"] / 1024 for g in ranks)
        data["min_free_vram"] = free
        if free < smallest * 0.75:
            note(
                "KEEP" if engine else "CHECK",
                "Respect existing GPU allocations",
                f"The least free rank has {fmt(free)} GiB available now. "
                "Keep the running workload intact. Use free test devices for any new model load.",
            )
    if fitq and (
        len(ranks) != 3
        or not homogeneous
        or (smallest or 0) < 77
        or not all(g.get("sm") == 8.0 for g in ranks)
    ):
        allowed = False
        note(
            "BLOCK",
            "EPYC kernels need a matching rig",
            "The reference requires three compatible SM80 cards in the 80 GB class. "
            "Re-profile with --profile stock or choose the intended GPUs. Do not load EPYC transport tables.",
        )
    if fitq and d["models"] and not any(x["id"] == FITQ for x in d["models"]):
        allowed = False
        note("BLOCK", "Live model differs", "The FitQ geometry is hypothetical for this endpoint.")
    if engine and [g.get("rank") for g in ranks] != [0, 1, 2]:
        allowed = False
        note("BLOCK", "Worker order differs", "Recheck GPU order against the three observed FitQ workers.")
    if opts.model_gib and smallest:
        room = smallest * 0.90 - opts.model_gib / len(ranks)
        data["illustrative_room_gib"] = room
        note(
            "CHECK" if room <= 0 else "TEST",
            "Budget the smallest GPU",
            f"At an illustrative utilization of 0.90 with even sharding, {fmt(room)} GiB/rank remains "
            "before graph, activation, workspace and KV costs. Measure the actual peak on each rank.",
        )
        if opts.model_gib >= smallest * len(ranks) and homogeneous:
            allowed = False
            note(
                "BLOCK",
                "Insufficient weight space",
                "The weights alone fill or exceed the selected VRAM. Review the device-resident size, "
                "sharding or quantization before a trial.",
            )
    models = [m for m in d["models"] if not fitq or m["id"] == FITQ]
    context = models[0].get("context") if len(models) == 1 else None
    if context and context < span:
        note(
            "BLOCK",
            "Sequence exceeds server context",
            f"Request needs {span:,} positions. Current server limit {context:,}. "
            "Reduce prompt plus reply or verify longer model support.",
        )
    if any(g.get("aer_delta", 0) > 0 for g in ranks + disk["devices"]):
        note(
            "BLOCK",
            "PCIe errors increased",
            "Check the affected endpoint under load before a tuning sweep. "
            "Keep link protections in place and require clean counter deltas on retest.",
        )
    if (
        (mem["psi"] or 0) >= 0.25
        or mem.get("cgroup_headroom", 99) < 1
        or any(d.get("swap_mib", {}).values())
        or (mem["MemAvailable"] or 0) < 3
    ):
        note(
            "WAIT",
            "Check memory pressure",
            "Defer load tests and lock growth. Recheck available memory, "
            "swap traffic and cgroup limits after other jobs settle.",
        )
    if (d["cpu"].get("psi") or 0) >= 10:
        note(
            "WAIT",
            "CPU contention",
            "Repeat after competing work subsides. Keep CPU affinity, NUMA "
            "placement and build concurrency constant across trials.",
        )
    if disk["assumed"]:
        note(
            "CHECK",
            "Confirm model storage",
            "Sample used the home filesystem. Pass --storage "
            "with the actual model or offload file before judging SSD placement.",
        )
    if disk["network"] or any(x["kind"] == "rotating" for x in disk["devices"]):
        note(
            "CHECK",
            "Test local SSD placement",
            "Compare cold starts and buffered lookups on local NVMe. "
            "Separate load time from generation. Keep the original source available.",
        )
    if disk["total_gib"] and disk["free_gib"] / disk["total_gib"] < 0.10:
        note("WAIT", "Low disk headroom", "Review disk space before staging weights or another build.")
    if (mem["io_psi"] or 0) >= 5 or any((x.get("busy_pct") or 0) >= 80 for x in disk["devices"]):
        note(
            "WAIT",
            "Storage contention risk",
            "Repeat at idle and during builds. Compare SSD read delays "
            "with first-token latency and p95 stream gaps. Isolate builds before crediting an engine change.",
        )
    if (
        d["metrics"].get("num_requests_running", 0)
        or d["metrics"].get("num_requests_waiting", 0)
        or any(d["changes"].get(k, 0) for k in ("generation_tokens_total", "prompt_tokens_total"))
    ):
        note(
            "WAIT",
            "Active inference",
            "Use passive sampling only. Test separately or wait for an idle window.",
        )
    elif (d["probe"].get("deferred") or any((g["util_pct"] or 0) > 15 for g in ranks)) and not any(
        item["level"] in ("BLOCK", "WAIT") for item in items
    ):
        note(
            "WAIT",
            "Verify idle state",
            "A probe was deferred or GPU utilization is elevated. Check traffic before running trials.",
        )
    elif not {"num_requests_running", "num_requests_waiting"} <= d["metrics"].keys():
        note(
            "CHECK",
            "Traffic unknown",
            "Verify that the target is idle. Pass the correct --port for loopback metrics.",
        )
    direct = d["probe"]
    if "seq_mib_s" in direct:
        if (direct.get("p95_us") or 0) > 2000:
            note(
                "CHECK",
                "Slow tail reads",
                "The direct 4 KiB p95 exceeded 2 ms. Compare idle and loaded trials on this path and correlate "
                "with page faults and stream gaps. A table-cache miss may still hit the OS cache.",
            )
        observed = direct.get("device_window", [])
        if direct.get("process_read_mib", 32) < 32:
            note(
                "CHECK",
                "Confirm physical reads",
                "Process storage accounting is below the requested sample. Check direct I/O support on this path.",
            )
        if any(x.get("write_mib", 0) > 4 or x.get("read_mib", 0) > 40 for x in observed):
            note(
                "CHECK",
                "Shared storage traffic",
                "Other I/O or read amplification occurred during the timed reads. Repeat in isolation.",
            )
    if "disk_skip" in d["probe"]:
        note(
            "CHECK",
            "SSD sample missing",
            d["probe"]["disk_skip"] + ". Recheck file selection and device activity.",
        )
    if d["changes"].get("num_preemptions_total", 0):
        note(
            "CHECK",
            "Preemptions observed",
            "Reduce active sequences or the prompt budget first. "
            "Repeat the KV admission test and reject a candidate that still preempts.",
        )
    if fitq and allowed:
        available, held = mem["MemAvailable"], engine.get("held_gib")
        # Only add back the verified portion excluded from available RAM.
        target = max(0, math.floor(ROWS - opts.lend_gib))
        if available is not None:
            target = min(
                target, max(0, math.floor(available + min(held or 0, mem["Mlocked"] or 0) - opts.reserve_gib))
            )
        else:
            target = None
        if target is not None and "cgroup_headroom" in mem:
            target = min(target, max(0, math.floor(mem["cgroup_headroom"] - opts.reserve_gib)))
        data["hold_target_gib"] = target
        current = f"{fmt(held)} GiB held" if held is not None else "holder unverified"
        note(
            "CHECK" if target is None or held != target else "KEEP",
            "Budget buffered Engram rows",
            f"{current}. Planning ceiling {fmt(target, 0)} GiB of {ROWS:.2f}, leaving at least "
            f"{fmt(opts.lend_gib)} GiB reclaimable and budgeting a {fmt(opts.reserve_gib)} GiB host margin. "
            "Recheck after model load. Respect pressure cuts and compare row-cache hits and tail read latency. "
            "Never add cached bytes to available RAM.",
        )
        if available is not None and available < opts.reserve_gib:
            note(
                "WAIT",
                "Preserve host margin",
                "Available RAM is below the requested margin. Avoid lock growth.",
            )
    if any(
        g.get("util_pct") is not None
        and g["util_pct"] < 10
        and g.get("gen")
        and g.get("max_gen")
        and g["gen"] < g["max_gen"]
        for g in ranks
    ):
        note(
            "CHECK",
            "Recheck idle links",
            "An idle GPU can downshift. Sample during generation "
            "before treating the current speed as a bottleneck.",
        )
    rates = [g.get("ceiling_gb_s") for g in ranks]
    asymmetric = len(rates) > 1 and all(rates) and max(rates) / min(rates) >= 1.5
    peers = [p[direction] for p in d["peers"] for direction in ("ab", "ba")]
    blocked = any(x in {"NS", "GNS", "CNS", "TNS", "Disabled", "N/A-Disabled"} for x in peers)
    if len(ranks) > 1 and allowed:
        if len(peers) == len(ranks) * (len(ranks) - 1) and all(x == "OK" for x in peers):
            note(
                "TEST",
                "Benchmark native collectives first",
                "Peer reads are available. Compare native NCCL with the build's supported alternatives. "
                "Re-measure before using a host-staged route.",
            )
        elif blocked:
            issue = "Peer reads unavailable in at least one direction. "
            if asymmetric:
                strong, weak = ranks[rates.index(max(rates))], ranks[rates.index(min(rates))]
                issue += (
                    f"GPU {weak['index']} has the narrowest sampled link. "
                    f"Test GPU {strong['index']} as the hub candidate under load. "
                )
            note(
                "TEST",
                "Measure host-mediated reductions",
                issue + "Time slowest-rank reductions at small decode and large prefill sizes against NCCL. "
                "Check NUMA affinity. Do not force peer access or change link speeds.",
            )
        else:
            note(
                "CHECK",
                "Verify peer reads",
                "Peer matrix incomplete. Check topology and run an idle "
                "collective trial before selecting a transport.",
            )
        if not fitq and opts.model_gib and opts.model_gib < 0.75 * smallest:
            note(
                "TEST",
                "Compare single-GPU serving",
                "First profile --tensor-parallel-size 1 with this model, then compare against the selected group. "
                "The weights fit one device at a rough 75% ceiling. Check actual KV capacity and graph peaks.",
            )

    batch = engine.get("batch") or 1024
    pool = engine.get("blocks") or 61440
    slots = min(engine.get("clients") or 4, 4) if fitq else None
    sizes = [512, 1024, 2048] if fitq or blocked or (smallest and smallest < 24) else [1024, 2048, 4096]
    grid = batch_candidates(fitq, sizes, clients, span, pool, opts.kv_capacity, allowed, context, slots)
    data.update(batch_grid=sizes, trials=grid)
    if fitq:
        needed = fitq_pages(span, clients, batch)
        limit = equal_context(pool, clients, batch)
        projection = not (engine.get("blocks") and engine.get("batch") and allowed)
        data.update(required_blocks=needed, pool=pool, client_limit=limit, projection=projection)
        label = "Reference geometry only" if projection else "Recorded launch"
        fits = needed is not None and needed <= pool and clients <= slots and (not context or span <= context)
        note(
            "KEEP" if fits and not projection else "CHECK" if fits else "BLOCK",
            "Check hybrid KV admission",
            f"{label}. {fmt(needed, 0)} / {pool:,} pages with output reserved. "
            f"Equal 512-aligned window {fmt(limit, 0)} tokens/client. "
            + (
                "Verify independent cold histories and no preemptions."
                if fits
                else "Reduce clients or total tokens. The 1214 plan supports up to four clients and 1,048,576 positions."
            ),
        )
    elif allowed:
        needed = span * clients
        over = opts.kv_capacity is not None and needed > opts.kv_capacity
        note(
            "BLOCK" if over else "CHECK" if not opts.kv_capacity else "TEST",
            "Check KV capacity for independent histories",
            f"Budget {needed:,} tokens plus allocator rounding and lookahead. "
            + (
                f"Provided replica capacity {opts.kv_capacity:,} tokens. "
                if opts.kv_capacity
                else "Use --kv-capacity with the same replica's full-attention startup token count. "
            )
            + (
                "Reduce concurrency or context before testing."
                if over
                else "Re-profile at each step. Use the model's own planner for hybrid or sliding caches."
            ),
        )
    viable = [row["batch"] for row in grid if row["state"] in ("Measure KV pool", "Fits estimate")]
    if viable:
        base = batch if batch in viable else min(viable, key=lambda n: abs(n - 1024))
        choices = [base] + [n for n in viable if n != base]
        data["trial_order"] = choices
        note(
            "TEST",
            "Sweep one vLLM argument at a time",
            f"Validate --tensor-parallel-size {len(ranks)} against model sharding and "
            f"--max-num-seqs {clients} against the KV budget. With --enable-chunked-prefill, trial "
            f"--max-num-batched-tokens {' → '.join(map(str, choices))}. "
            "Hold context and utilization fixed. Favor smaller steps for stream latency.",
        )
        if fitq:
            if engine.get("profile") == "e2":
                note(
                    "KEEP",
                    "Use the live E2 configuration as a control",
                    "This host already runs a V2 profile. Preserve the current production setup. "
                    "Run comparisons on an isolated copy and change a single feature per trial.",
                )
            note(
                "TEST",
                "FitQ V1 capacity experiment",
                "Compare 2,048 and 1,024 prefill rows at a context that fits both. Only on the matching fork, "
                "qualify 128 MiB tiles, compact sparse indexing, cohort admission and a 3,840 MiB KV pool "
                "per rank. Profile peak memory before increasing utilization.",
            )
            note(
                "TEST",
                "FitQ V2 kernel and scheduler experiments",
                "Qualify BF16 transport with fixed-order FP32 accumulation, then test overlap on 2 × 512 rows. "
                "Measure verified widths 1–5 at 1–4 clients. Compare emitted tokens/ms, then 384 vs 512 mixed "
                "rows with zero extra gap. These require fork code, numerical checks and fresh timing tables.",
            )
        else:
            note(
                "TEST",
                "Profile the memory fraction",
                "Record the current --gpu-memory-utilization and allocated KV tokens. On an empty test GPU "
                "start from the installed default. Increase in small steps only after measuring graph-capture "
                "and worst-case prefill peaks with a safety margin. Recheck the smallest rank after every step.",
            )
            note(
                "TEST",
                "Hold model semantics fixed",
                "Compare prefix caching only on reused histories. "
                "Measure draft acceptance and verification cost before choosing a speculative method. "
                "Use the installed engine's own KV profiler for independent requests.",
            )
    level = {"BLOCK": 0, "WAIT": 1, "CHECK": 2, "TEST": 3, "KEEP": 4}
    items.sort(key=lambda x: level[x["level"]])
    data["status"] = {
        "BLOCK": "Resolve blockers",
        "WAIT": "Defer load tests",
        "CHECK": "Verify assumptions",
    }.get(items[0]["level"], "Ready for trials")
    lead = []
    if items[0]["level"] in ("BLOCK", "WAIT"):
        lead.append(items[0]["text"])
    if engine.get("profile") == "e2" and allowed:
        lead.append("Keep E2 as the control.")
    if len(viable) > 1:
        first, second = data["trial_order"][:2]
        lead.append(
            f"On a quiet test deployment, compare {first:,} and {second:,} batch tokens "
            "at fixed concurrency. Track cold first token and p95 gaps on ongoing streams."
        )
    elif len(viable) == 1:
        lead.append(
            f"Only the {viable[0]:,}-token step remains in the grid. Recheck actual cache allocation."
        )
    if not fitq and not opts.kv_capacity and allowed:
        lead.append("Measure replica KV capacity before the sweep.")
    data["priority"] = " ".join(lead) or items[0]["text"]
    return data


def score_trials(path):
    """Paired medians. Any failed, missing, duplicate or unmatched observation prevents promotion."""
    cols = "profile workload pair tps ttft_ms p95_gap_ms correct preemptions errors".split()
    groups, bad = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not rows.fieldnames or set(rows.fieldnames) != set(cols) or len(rows.fieldnames) != len(cols):
            raise ValueError("CSV headers required: " + ",".join(cols))
        for n, row in enumerate(rows, 2):
            if None in row or any(x is None or not x.strip() for x in row.values()):
                raise ValueError(f"Incomplete row {n}. Include failed observations with errors and zeros.")
            name, work, pair = [row[k].strip() for k in cols[:3]]
            if any(len(x) > 100 or not x.isprintable() for x in (name, work, pair)):
                raise ValueError(f"Invalid labels at row {n}")
            metrics3 = [number(row[k]) for k in cols[3:6]]
            quality = [number(row[k], int) for k in cols[6:]]
            if None in metrics3 + quality or quality[0] not in (0, 1):
                raise ValueError(f"Invalid metrics at row {n}")
            if quality != [1, 0, 0] or not all(metrics3):
                bad.add(name)
            samples = groups.setdefault(name, {})
            if (work, pair) in samples:
                raise ValueError(f"Duplicate observation at row {n}")
            samples[work, pair] = metrics3
    if "baseline" not in groups or len(groups) < 2:
        raise ValueError("Include baseline and at least one candidate")
    base = groups.pop("baseline")
    if "baseline" in bad:
        raise ValueError("Baseline failed a safety or correctness check. Repair it before ranking.")
    workloads = sorted({w for w, p in base})
    if any(sum(1 for w, p in base if w == name) < 3 for name in workloads):
        raise ValueError("Provide at least three matched pairs per workload")
    result = []
    for name, samples in groups.items():
        reasons = []
        if name in bad:
            reasons.append("quality, preemption, error or missing timing")
        if samples.keys() != base.keys():
            reasons.append("unmatched workload or pair")
        summary = {}
        gain = None
        if not reasons:
            for work in workloads:
                subset = [key for key in base if key[0] == work]
                ratios = [stats.median(samples[key][j] / base[key][j] for key in subset) for j in range(3)]
                if not all(math.isfinite(x) and x > 0 for x in ratios):
                    raise ValueError("Ratios outside numeric range")
                summary[work] = dict(zip(cols[3:6], ratios))
                if ratios[0] < 0.98 or ratios[1] > 1.15 or ratios[2] > 1.10:
                    reasons.append("regression on " + work)
            gain = 100 * (stats.geometric_mean(x["tps"] for x in summary.values()) - 1)
            if gain < 3.5 - 1e-9:
                reasons.append("under 3.5% gain")
        result.append(dict(profile=name, gain_pct=gain, ratios=summary, rejected=reasons))
    result.sort(key=lambda z: (bool(z["rejected"]), -(z["gain_pct"] or 0), z["profile"]))
    return dict(
        choice=result[0]["profile"] if not result[0]["rejected"] else "baseline",
        pairs=len(base),
        candidates=result,
        rule="Median paired ratios, equal workload weights. Require ≥3.5% speed gain, "
        "no workload below 98% throughput, TTFT ≤115%, p95 gap ≤110%, correct replies, "
        "zero errors and preemptions. Retest the selection on fresh inputs.",
    )


def trial_text(table):
    lines = [
        f"Trial screen  ·  {table['pairs']} matched cases  ·  Next test: {table['choice']}",
        table["rule"],
    ]
    for entry in table["candidates"]:
        reason = ", ".join(entry["rejected"]) or "passes screen"
        gain = f"{entry['gain_pct']:+.1f}%" if entry["gain_pct"] is not None else "excluded"
        lines.append(f"  {entry['profile']}  {gain}  {reason}")
        for work, ratios in entry["ratios"].items():
            lines.append(
                f"    {work}   t/s {ratios['tps']:.3f}×    TTFT {ratios['ttft_ms']:.3f}×"
                f"    gap p95 {ratios['p95_gap_ms']:.3f}×"
            )
    return "\n".join(lines)


def overview(d):
    a, ram, cpu, disk, engine = d["advice"], d["memory"], d["cpu"], d["storage"], d["engine"]
    lines = [
        f"{a['clients']} clients × ({a['prompt']:,} prompt + {a['reply']:,} output)   ·   {d['selection']}",
        f"{cpu['model']}   ·   {cpu['cores'] or '?'} cores / {cpu['threads']} threads   ·   "
        f"{cpu['numa_nodes'] or '?'} NUMA node{'s' if cpu['numa_nodes'] != 1 else ''}   ·   load {fmt(cpu['load1'])}   ·   CPU pressure {fmt(cpu['psi'])}%",
        f"RAM {fmt(ram['MemTotal'])} GiB   ·   available {fmt(ram['MemAvailable'])}   ·   "
        f"free {fmt(ram['MemFree'])}   ·   swap used {fmt(ram['swap_used'])}   ·   "
        f"10s memory/IO pressure {fmt(ram['psi'], 2)}% / {fmt(ram['io_psi'], 2)}%",
    ]
    swap = d.get("swap_mib", {})
    lines.append(
        f"Observed {fmt(d['interval_s'])} s   ·   swap in/out "
        f"{fmt(swap.get('pswpin'), 2)}/{fmt(swap.get('pswpout'), 2)} MiB   ·   "
        f"host locked {fmt(ram['Mlocked'])} GiB   ·   collector lock allowance {fmt(ram['lock_limit_mib'])} MiB"
    )
    if "cgroup_limit" in ram:
        lines.append(
            f"Collector cgroup limit {fmt(ram['cgroup_limit'])} GiB   ·   "
            f"remaining charge room {fmt(ram['cgroup_headroom'])} GiB"
        )
    if engine:
        lines += [
            f"FitQ {engine['profile']}   ·   TP {engine['tp']}   ·   {engine['clients']} sequences"
            f"   ·   batch {engine['batch']}   ·   GPU fraction {fmt(engine['util'], 3)}"
            f"   ·   mixed chunk {engine.get('chunk') or '?'}   ·   adaptive {engine['adaptive']}"
            f"   ·   overlap {engine['overlap']}   ·   row cache {fmt(engine.get('row_gib'))} GiB/rank",
            f"Holder {fmt(engine.get('held_gib'))} GiB   ·   tables cached {fmt(disk.get('file_cache_gib'))} GiB"
            f" (includes metadata)   ·   container {fmt(engine.get('used_gib'))} / {fmt(engine.get('limit_gib'))} GiB",
        ]
    if d["metrics"]:
        v = d["metrics"]
        lines.append(
            f"Requests {fmt(v.get('num_requests_running'), 0)} running / "
            f"{fmt(v.get('num_requests_waiting'), 0)} queued   ·   "
            f"{fmt(d['changes'].get('generation_tokens_total'), 0)} new output tokens during sample"
        )
    elif d["port"]:
        lines.append(f"No readable vLLM counters at loopback port {d['port']}. Traffic is unknown.")
    if (
        d["changes"].get("spec_decode_num_draft_tokens_total", 0) > 0
        and "spec_decode_num_accepted_tokens_total" in d["changes"]
    ):
        draft = d["changes"]["spec_decode_num_draft_tokens_total"]
        accepted = d["changes"]["spec_decode_num_accepted_tokens_total"]
        lines.append(
            f"Draft tokens in sample   ·   {fmt(accepted, 0)} accepted / {fmt(draft, 0)} proposed"
            "   ·   use per-width timings to tune speculation"
        )
    for dev in d.get("pci_only", []):
        lines.append(f"PCI only   ·   {dev['bus']}   ·   {dev['label']}   ·   {link(dev)}")
    if d["peers"]:
        lines.append(
            "GPU pairs, path and peer reads   "
            + "    ".join(
                f"{p['a']}↔{p['b']} {p['path'] or '?'} {p['ab'] or '?'}/{p['ba'] or '?'}" for p in d["peers"]
            )
        )
    lines.append(
        f"{disk['path']}   ·   {disk['filesystem'] or '?'}   ·   {fmt(disk['free_gib'])} GiB available"
    )
    for drive in disk["devices"]:
        lines.append(
            f"{drive['name']} {drive['kind']} {drive.get('model') or ''} {link(drive)}"
            f"   ·   {fmt(drive.get('busy_pct'))}% busy   ·   "
            f"R/W {fmt(drive.get('read_mib_s'))}/{fmt(drive.get('write_mib_s'))} MiB/s"
            f"   ·   R/W {fmt(drive.get('read_ms'), 2)}/{fmt(drive.get('write_ms'), 2)} ms   ·   "
            f"ΔAER {fmt(drive.get('aer_delta'), 0)}"
        )
    p = d["probe"]
    if "copy_gb_s" in p:
        if (
            (cpu.get("psi") or 0) >= 10
            or (ram["io_psi"] or 0) >= 5
            or any((x.get("busy_pct") or 0) >= 25 for x in disk["devices"])
        ):
            lines.append("Probe overlapped host activity. Repeat when quiet before using these timings.")
        lines.append(f"64 MiB single-thread copy {p['copy_gb_s']:.2f} GB/s including cache effects")
    if "seq_mib_s" in p:
        lines.append(
            f"Direct read QD1 {p['seq_mib_s']:.0f} MiB/s   ·   random 4 KiB "
            f"p50 / p95 {p['p50_us']:.0f} / {p['p95_us']:.0f} µs"
        )
        if p.get("device_window"):
            lines.append(
                f"Timed window {fmt(p['device_window_s'], 3)} s   ·   collector reads "
                f"{fmt(p.get('process_read_mib'), 2)} MiB   ·   block counters include other users and split I/O"
            )
        for drive in p.get("device_window", []):
            lines.append(
                f"{drive['name']} during probe   ·   R/W "
                f"{fmt(drive.get('read_mib'), 2)}/{fmt(drive.get('write_mib'), 2)} MiB   ·   "
                f"mean block read {fmt(drive.get('read_ms'), 3)} ms   ·   {fmt(drive.get('busy_pct'))}% busy"
            )
    if "deferred" in p or "disk_skip" in p:
        lines.append("Probe deferred   " + (p.get("deferred") or p["disk_skip"]))
    return lines


def table_rows(d):
    if not d["gpus"]:
        yield ["?", "No driver data", *["?"] * (len(HEAD) - 2)]
    for g in sorted(d["gpus"], key=lambda g: (g["index"] not in d["selected"], g["index"])):
        yield [
            str(g["index"]) + ("*" if g["index"] in d["selected"] else ""),
            g["name"].removeprefix("NVIDIA "),
            fmt(g["sm"], 1),
            "/".join(fmt(g[k] / 1024 if g.get(k) is not None else None) for k in ("free_mib", "total_mib")),
            fmt(g["util_pct"], 0),
            link(g),
            fmt(g["ceiling_gb_s"], 2),
            "/".join(fmt(g.get(k), 0) for k in ("rx_mb_s", "tx_mb_s")),
            fmt(g.get("aer_delta"), 0),
        ]


HEAD = ["GPU", "Card", "SM", "Free/total GiB", "Use %", "PCIe", "GB/s¹", "Rx/Tx MB/s", "ΔAER"]
FOOT = (
    "* selected   ·   ¹ one-way link ceiling before packets   ·   Rx/Tx is sampled traffic   ·   "
    "ΔAER counts new corrected PCIe errors   ·   ? unavailable"
)
PROTOCOL = (
    "Match model, sampling, GPU order, power and cache state. Run 3+ interleaved pairs for "
    "one client and the target concurrency. Test cold prompts, warm replies and a new long "
    "prompt joining active streams. Record t/s, first token, p95 gaps, correctness, errors and "
    "preemptions. Keep the baseline until fresh inputs pass."
)
HIST_NOTE = (
    "Historical EPYC FitQ controls. Gains are specific to this study. Warm combined decode envelope, two "
    "greedy 512-token runs. TTFT is the slowest cold first token. V2 required custom engine code."
)


def window_row(d):
    """Keep additional captures separate from the primary survey and its advice."""
    by_id = {g["index"]: g for g in d["gpus"]}
    rates = [by_id[n].get("rx_mb_s") for n in d["selected"]]
    links = [link(by_id[n]).replace("Gen", "").replace(" ", "") for n in d["selected"]]
    drives = d["storage"]["devices"]
    busy = [x.get("busy_pct") for x in drives if x.get("busy_pct") is not None]
    return [
        d["utc"][:19].replace("T", " "),
        fmt(d["interval_s"]),
        fmt(d["metrics"].get("num_requests_running"), 0),
        fmt(d["changes"].get("generation_tokens_total"), 0),
        fmt(d["cpu"].get("psi")),
        fmt(d["memory"].get("io_psi")),
        fmt(d["memory"].get("MemAvailable")),
        fmt(d["engine"].get("held_gib")),
        fmt(max(busy) if busy else None),
        " / ".join(fmt(x, 0) for x in rates) or "?",
        fmt(d["probe"].get("p95_us"), 0),
        " · ".join(links) or "?",
    ]


def compare_windows(primary, paths):
    def identity(d):
        by_id = {g["index"]: g for g in d["gpus"]}
        ranks = [(i, by_id[i].get("bus"), by_id[i]["name"]) for i in d["selected"]]
        return (d["version"], d["host"], d["profile"], ranks, d["storage"]["path"])

    seen = {primary["utc"]}
    rows = []
    for path in paths:
        other = document(path.expanduser())
        if not other or identity(other) != identity(primary):
            raise ValueError("Compare captures from the same host, profile, GPU order and storage path")
        if other["utc"] in seen:
            raise ValueError("Duplicate comparison timestamp")
        seen.add(other["utc"])
        rows.append(window_row(other))
    return rows


def windows(d):
    rows = [window_row(d), *d["other_windows"]]
    rows[0][0] += " *"
    return [
        [
            "UTC",
            "Sec",
            "Active",
            "Output",
            "CPU %",
            "I/O %",
            "RAM GiB",
            "Lock GiB",
            "Disk %",
            "GPU Rx MB/s",
            "4 KiB p95 µs",
            "Gen × lanes",
        ],
        *sorted(rows),
    ]


def window_note(d):
    order = " / ".join(map(str, d["selected"])) or "unknown"
    return (
        f"* The primary sample drives the recommendation. GPU traffic and links follow device order {order}. "
        "Active is the ending request count. Output counts generated tokens over the interval. "
        "CPU and I/O show pressure, RAM is available, lock is verified Engram memory, disk is the busiest device "
        "before the probe. Compare conditions only. These windows do not control workload or cache state."
    )


def html_table(rows):
    lines = ['<div class="scroll"><table>']
    for i, row in enumerate(rows):
        cell = "th" if i == 0 else "td"
        start = '<tr class="active">' if row and str(row[0]).endswith(" *") else "<tr>"
        lines.append(start + "".join(f"<{cell}>{html.escape(str(v))}</{cell}>" for v in row) + "</tr>")
    return "".join(lines) + "</table></div>"


def budget_table(d):
    unit = "pages/rank" if d["profile"] == "fitq" else "tokens/replica"
    rows = [["Batch tokens", f"Need ({unit})", "Pool", "Window/client", "Screen"]]
    for row in d["advice"]["trials"]:
        rows.append([fmt(row[k], 0) for k in ("batch", "needed", "pool", "limit")] + [row["state"]])
    return rows


def aligned(rows):
    widths = [max(map(len, col)) for col in zip(*rows)]
    return ["  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip() for row in rows]


BUDGET_NOTE = (
    "Independent histories with output reserved. Assumes a fixed pool. "
    "Profile the actual pool at every step and clear blockers before testing."
)


def report_text(d):
    a = d["advice"]
    out = [
        f"vLLM calibration  ·  {d['host']}   {d['profile']}   {d['utc'][:19]} UTC",
        a["status"].upper(),
        a["priority"],
        "",
        *overview(d),
        "",
    ]
    out += aligned([HEAD, *table_rows(d)])
    out += [FOOT, ""]
    if d.get("other_windows"):
        out += ["Measured intervals", *aligned(windows(d)), window_note(d), ""]
    out += ["Prefill candidates", *aligned(budget_table(d)), BUDGET_NOTE, "", "Trial order"]
    for i in a["items"]:
        out += [f"[{i['level']}] {i['title']}  {i['text']}"]
    out += [
        "",
        PROTOCOL,
        "",
        HIST_NOTE,
        "Workload      Original        V1        V2    change   Cold TTFT original → V2",
    ]
    for name, b, c, v, t, _, u in HISTORY:
        out.append(f"{name:<12} {b:9.1f} {c:9.1f} {v:9.1f}  {(v / b - 1):+7.1%}    {t:6.2f} → {u:.2f} s")
    return "\n".join(out)


def report_html(d):
    def esc(s):
        return html.escape(str(s))

    a = d["advice"]
    cards = [
        ("Available RAM", f"{fmt(d['memory']['MemAvailable'])} GiB"),
        ("Selected GPUs", " · ".join(map(str, d["selected"])) or "Unknown"),
        ("Storage free", f"{fmt(d['storage']['free_gib'], 0)} GiB"),
        ("Requested window", f"{a['sequence']:,}"),
    ]
    doc = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>vLLM · Calibration report</title>
<style>
:root{--fg:#142835;--muted:#46606e;--soft:#d9e3e3;--green:#006357;--warn:#884111}
*{box-sizing:border-box}body{margin:0;background:#eff3f2;color:var(--fg);font:16px/1.54 system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:32px 4% 64px}header{border-top:5px solid var(--green);padding:21px 0}
h1,h2,h3,p{margin:0}h1{font-size:clamp(27px,4vw,44px);letter-spacing:-.045em;line-height:1.2;padding:8px 0}
h2{font-size:21px;letter-spacing:-.025em;margin-bottom:13px}h3{font-size:16px;margin:0 0 4px}
p,small{color:var(--muted)}small,.over{font-weight:650;font-size:12px;letter-spacing:.075em;text-transform:uppercase}
.over{color:var(--green)}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
section,.cards div{background:white;border:1px solid var(--soft);border-radius:12px}
.cards div{padding:14px 18px}.cards b{display:block;font-size:23px;font-variant-numeric:tabular-nums}
section{margin-top:16px;padding:22px}table{width:100%;border-collapse:collapse;text-align:left;white-space:nowrap;
font-variant-numeric:tabular-nums}td,th{font-size:14px;padding:9px 6px;border-bottom:1px solid var(--soft)}
th{color:var(--muted);font-size:12px}.scroll{overflow:auto;margin:10px 0}
tr.active{background:#e7f5f0}.row{display:grid;grid-template-columns:80px 1fr;gap:10px;border-top:1px solid var(--soft);padding:13px 0}
.item{padding:7px 0;overflow-wrap:anywhere;font-size:14px}.row small{color:var(--green)}small.WAIT,small.CHECK{color:var(--warn)}
small.BLOCK{color:#a41a30}.gain{color:var(--green);font-weight:700}.bar{display:inline-block;height:8px;background:#32917f;border-radius:8px}
.next{background:#e6f2ef;padding:12px 18px;margin:0 0 16px;border-left:4px solid var(--green)}
.next p{color:var(--fg)}#answer{font-weight:650;color:var(--green);margin-top:8px}#answer.warn{color:#a41a30}select,input{padding:6px;border:1px solid #9bb7b1;border-radius:6px;font:inherit;
color:var(--fg);background:white;max-width:150px}label{display:inline-grid;gap:5px;margin:0 16px 8px 0;font-size:14px}
@media(max-width:720px){main{padding:18px 12px}.cards{grid-template-columns:1fr 1fr}.cards div,section{padding:14px}.row{grid-template-columns:1fr;gap:2px}}
@media print{body{background:white}section,.row{break-inside:avoid}main{padding:0}.scroll{overflow:visible}td,th{font-size:10px;padding:4px}}
</style><main><header>""",
        f'<div class="over">vLLM &nbsp; / &nbsp; {esc(d["profile"])} &nbsp; / &nbsp; {esc(d["utc"][:19])} UTC</div>',
        f"<h1>{esc(d['host'])} · {esc(a['status'])}</h1><p>{esc(overview(d)[0])}</p></header>",
        f'<div class="next"><small>First experiment</small><p>{esc(a["priority"])}</p></div>',
        '<div class="cards">'
        + "".join(f"<div><small>{esc(k)}</small><b>{esc(v)}</b></div>" for k, v in cards)
        + "</div>",
        '<section><h2>GPU links</h2><div class="scroll"><table><thead><tr>',
        "".join(f"<th>{esc(x)}</th>" for x in HEAD) + "</tr></thead><tbody>",
    ]
    for row in table_rows(d):
        cls = ' class="active"' if row[0].endswith("*") else ""
        doc.append(f"<tr{cls}>" + "".join(f"<td>{esc(x)}</td>" for x in row) + "</tr>")
    doc += [
        "</tbody></table></div><p>" + esc(FOOT) + "</p></section>",
        "<section><h2>Measured on the host</h2>",
    ]
    doc.extend(f'<div class="item">{esc(s)}</div>' for s in overview(d)[1:])
    doc.append("</section>")
    if d.get("other_windows"):
        doc.append(
            "<section><h2>Measured intervals</h2>"
            + html_table(windows(d))
            + "<p>"
            + esc(window_note(d))
            + "</p></section>"
        )
    doc.append(
        "<section><h2>Prefill candidates</h2>"
        + html_table(budget_table(d))
        + f"<p>{esc(BUDGET_NOTE)}</p></section><section><h2>Trial order</h2>"
    )
    for item in a["items"]:
        tag = item["level"]
        doc.append(
            f'<div class="row"><small class="{esc(tag)}">{esc(tag)}</small><div><h3>'
            f"{esc(item['title'])}</h3><p>{esc(item['text'])}</p></div></div>"
        )
    doc.append(f"<p>{esc(PROTOCOL)}</p></section>")
    if d["profile"] == "fitq":
        batch = int(d["engine"].get("batch") or 1024)
        pool = int(a["pool"])
        choices = "".join(
            f'<option value="{n}"{" selected" if batch == n else ""}>{n:,}</option>'
            for n in sorted(set(a["batch_grid"] + [batch]))
        )
        doc.append(
            f"""<section><h2>FitQ 1214 · KV capacity calculator</h2>
<p>Try independent client windows using the 1214 TP3 geometry. This offline illustration uses
{pool:,} pages per rank. The default step is {batch:,} tokens. Only the result below updates.
Confirm the actual pool for each step.</p>
<p style="margin:12px 0"><label>Clients<input id="n" type="number" min="1" max="4" value="{int(a["clients"])}"></label>
<label>Prompt tokens<input id="p" type="number" min="1" value="{int(a["prompt"])}"></label>
<label>Reply tokens<input id="r" type="number" min="1" value="{int(a["reply"])}"></label>
<label>Batch tokens<select id="b">{choices}</select></label></p>
<div id="answer" aria-live="polite"></div><script>
const pool={pool};
"""
            + """function calculate(){
const [n,p,r]=['n','p','r'].map(k=>Number(document.getElementById(k).value)),out=document.querySelector('#answer');
const batch=Number(document.getElementById('b').value);out.className='warn';
if(![n,p,r].every(x=>Number.isInteger(x)&&x>0)||n>4||p+r>1048576){out.textContent='Use 1–4 clients and at most 1,048,576 positions per client.';return;}
const end=Math.min(1048576,p+r+16),grow=[64,128,128,128,256,512,512,512].reduce((t,w)=>t+Math.ceil(end/w),0);
const pages=64+n*(grow+3+43*(3+Math.ceil(2*batch/64)));
out.className=pages<=pool?'':'warn';
out.textContent=(pages<=pool?'Fits this page budget':'Over this page budget')+' · '+pages.toLocaleString()+
' pages needed · '+Math.abs(pool-pages).toLocaleString()+(pages<=pool?' left':' short');}
document.addEventListener('input',calculate);calculate();</script></section>"""
        )
    doc.append(
        "<section><h2>Original → V2 on EPYC</h2><p>" + esc(HIST_NOTE) + '</p><div class="scroll"><table>'
        "<tr><th>Workload</th><th>Original t/s</th><th>V1 t/s</th><th>V2 t/s</th><th>Gain</th>"
        "<th>Cold TTFT, seconds</th></tr>"
    )
    for name, b, c, v, t, _, u in HISTORY:
        doc.append(
            f"<tr><td>{name}</td><td>{b:.1f}</td><td>{c:.1f}</td><td>{v:.1f}</td>"
            f'<td class="gain"><i class="bar" style="width:{(v / b - 1) * 130:.1f}px"></i> +{v / b - 1:.1%}</td>'
            f"<td>{t:.2f} → {u:.2f}</td></tr>"
        )
    doc.append(
        "</table></div><p>Reference only. The EPYC long-context test retrieved all twelve labels. "
        "The separate unassisted edit test passed two of four cases.</p></section></main></html>"
    )
    return "\n".join(doc)


def bounded(kind, low, high):
    def parse(value):
        n = number(value, kind)
        if n is None or not low <= n <= high:
            raise argparse.ArgumentTypeError(f"expected {kind.__name__} in [{low}, {high}]")
        return n

    return parse


def indices(value):
    if not re.fullmatch(r"\d+(,\d+)*", value, re.ASCII):
        raise argparse.ArgumentTypeError("use comma-separated device indices")
    ids = [int(x) for x in value.split(",")]
    if len(ids) != len(set(ids)):
        raise argparse.ArgumentTypeError("duplicate device index")
    return ids


WORKLOAD = {
    "clients": (4, bounded(int, 1, 256), "independent histories (default 4)"),
    "prompt_tokens": (None, bounded(int, 1, 100000000), "per client (stock 4096, FitQ 262144)"),
    "reply_tokens": (None, bounded(int, 1, 100000000), "per client (stock 512, FitQ 8192)"),
    "model_gib": (None, bounded(float, 0.001, 100000), "total device-resident weights in GiB"),
    "kv_capacity": (
        None,
        bounded(int, 1, 100000000000),
        "stock full-attention replica KV tokens from the startup profiler",
    ),
    "reserve_gib": (16, bounded(float, 0, 1000000), "minimum host margin for FitQ (16)"),
    "lend_gib": (25, bounded(float, 0, ROWS), "leave at least this many GiB of FitQ rows reclaimable (25)"),
}


def parser():
    p = argparse.ArgumentParser(
        prog="vllm-calibrate",
        allow_abbrev=False,
        description="Survey a Linux NVIDIA rig, plan vLLM trials or score matched runs. "
        "No prompts, server changes or GPU benchmarks.",
        epilog="Replace HOST with a configured SSH alias. For general vLLM models select "
        "--profile stock and --storage with the target's actual weight or offload file.",
    )
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("--ssh", "--host", metavar="HOST", help="SSH alias or user@host, runs from stdin")
    sources.add_argument("--snapshot", type=Path, metavar="JSON", help="recalculate a saved report offline")
    sources.add_argument("--trials", type=Path, metavar="CSV", help="screen paired trial results offline")
    g = p.add_argument_group("collection on the target")
    g.add_argument(
        "--profile",
        choices=("auto", "stock", "fitq"),
        default="auto",
        help="auto recognizes the EPYC 1214 FitQ model ID and otherwise uses stock",
    )
    g.add_argument("--gpus", type=indices, help="comma-separated device indices in rank order")
    g.add_argument("--port", type=bounded(int, 0, 65535), help="vLLM loopback port, 0 to skip HTTP")
    g.add_argument("--storage", help="absolute Linux model path, existing file for direct reads")
    g.add_argument(
        "--seconds", type=bounded(int, 1, 30), help="passive collection interval, 1–30 seconds (default 2)"
    )
    g.add_argument(
        "--probe",
        action="store_true",
        help="if idle, copy RAM and read 32 MiB + 64 × 4 KiB directly from a local file",
    )
    g = p.add_argument_group("trial workload")
    for field, (_, parse, help_text) in WORKLOAD.items():
        g.add_argument("--" + field.replace("_", "-"), type=parse, help=help_text)
    g = p.add_argument_group("output on this machine")
    g.add_argument("--json", action="store_true", help="print JSON instead of text")
    g.add_argument(
        "--compare",
        action="append",
        type=Path,
        metavar="JSON",
        help="add a matching saved interval for context, repeatable",
    )
    g.add_argument("--save", type=Path, metavar="FILE", help="save JSON, new file only")
    g.add_argument("--html", type=Path, metavar="FILE", help="save offline survey report, new file only")
    return p


def remote(opts):
    if not re.fullmatch(r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9_][a-zA-Z0-9_.-]*", opts.ssh):
        raise ValueError("Use an SSH alias or user@host without options")
    # Only forward collection parameters. No output paths or nested SSH destinations.
    args = ["python3", "-IB", "-", "--json", "--profile", opts.profile, "--seconds", str(opts.seconds)]
    if opts.port is not None:
        args += ["--port", str(opts.port)]
    if opts.gpus is not None:
        args += ["--gpus", ",".join(map(str, opts.gpus))]
    if opts.storage:
        args += ["--storage", opts.storage]
    if opts.probe:
        args.append("--probe")
    ssh = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "ControlMaster=no",
        "-o",
        "ControlPath=none",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ForwardX11=no",
        opts.ssh,
        shlex.join(args),
    ]
    proc = subprocess.run(
        ssh, input=Path(__file__).resolve().read_bytes(), capture_output=True, timeout=opts.seconds + 100
    )
    if proc.returncode:
        raise ValueError("SSH collection failed. " + proc.stderr.decode("utf8", "replace").strip()[-1000:])
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise ValueError(
            "No valid survey returned. Check remote Python 3.10+ and shell startup output."
        ) from exc


def save_new(path, content):
    with open(
        path.expanduser(), "x", encoding="utf8", opener=lambda name, flags: os.open(name, flags, 0o600)
    ) as out:
        out.write(content + "\n")


def safe_terminal(text):
    return "".join(ch if ch.isprintable() or ch == "\n" else "?" for ch in text)


def main(argv=None):
    p = parser()
    opts = p.parse_args(argv)
    if opts.storage is not None and not opts.storage.startswith("/"):
        p.error("--storage must be an absolute path on the Linux target")
    if (opts.trials or opts.snapshot) and (
        opts.profile != "auto"
        or opts.gpus
        or opts.port is not None
        or opts.storage
        or opts.seconds
        or opts.probe
    ):
        p.error("offline mode does not accept collection options")
    if opts.trials and (opts.html or opts.compare or any(getattr(opts, k) is not None for k in WORKLOAD)):
        p.error("--trials accepts only --save and --json for output")
    try:
        if opts.html and opts.save and opts.html.expanduser().resolve() == opts.save.expanduser().resolve():
            raise ValueError("Use separate paths for HTML and JSON")
        for output in (opts.html, opts.save):
            if output and os.path.lexists(output.expanduser()):
                raise ValueError(f"Choose a new output file. Already exists: {output}")
        if opts.trials:
            result = score_trials(opts.trials.expanduser())
            summary = trial_text(result)
        else:
            opts.seconds = opts.seconds or 2
            if opts.snapshot:
                result = document(opts.snapshot.expanduser())
            elif opts.ssh:
                result = remote(opts)
            else:
                result = capture(opts)
            if (
                not isinstance(result, dict)
                or result.get("version") != 1
                or result.get("profile") not in ("stock", "fitq")
            ):
                raise ValueError("Expected a vllm-calibrate version 1 survey")
            saved = result.get("workload", {}) if opts.snapshot else {}
            for key, (fallback, parse, _) in WORKLOAD.items():
                value = getattr(opts, key)
                if value is None:
                    value = saved.get(key, fallback)
                    if value is None:
                        value = fallback
                    else:
                        value = parse(str(value))
                setattr(opts, key, value)
            if result["profile"] == "fitq" and opts.kv_capacity is not None:
                raise ValueError("FitQ uses hybrid pages. Omit --kv-capacity for this profile.")
            result["workload"] = {k: getattr(opts, k) for k in WORKLOAD}
            if opts.compare:
                result["other_windows"] = compare_windows(result, opts.compare)
            result["advice"] = recommend(result, opts)
            summary = report_text(result)
            if opts.html:
                save_new(opts.html, report_html(result))
        encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if opts.save:
            save_new(opts.save, encoded)
        print(encoded if opts.json else safe_terminal(summary))
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
        argparse.ArgumentTypeError,
        subprocess.TimeoutExpired,
        csv.Error,
    ) as exc:
        print("vllm-calibrate: " + safe_terminal(str(exc)), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
