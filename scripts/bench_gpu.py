#!/usr/bin/env python3
"""CPU (./dtree) vs GPU (./dtree_cuda) benchmark on whatever machine this runs on.

Standard library only (no sklearn/numpy), no hard-coded paths. Datasets that are not
present in data/processed/ are skipped. All runs are serial; each configuration runs
--runs times (default 3) and the median of every timing/memory field is kept.

Sections (results/<file>_<hostname>.csv):
  gpu_<host>.csv          section=dataset: every present dataset x metric x
                          {fully grown, --max-depth 10} on its 70/30 split. CPU
                          train/predict times, host peak RSS; GPU train/predict times,
                          the full train_ms breakdown, gpu_init_ms, transfer_ms, host
                          peak RSS, peak GPU memory (dtree_cuda's own allocations).
                          same_result=1 if both builds report identical
                          nodes/leaves/depth/accuracies (byte identity is tested by
                          make test-cuda).
                          section=scaling: covertype_10k ... covertype_581k (all
                          shuffled), trained on all rows, every metric.
  gpu_minrows_<host>.csv  --gpu-min-rows sweep (gini, fully grown) on covertype_200k
                          and covertype, to choose the hybrid cutoff on this machine.
  machine_<host>.txt      CPU, RAM, OS, GPU, CUDA, driver, compilers.

usage: bench_gpu.py [--runs 3] [--datasets a,b] [--skip-scaling] [--skip-sweep] [--timeout 1800]
"""
import argparse
import csv
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
RES = os.path.join(ROOT, "results")
CPU = os.path.join(ROOT, "dtree")
GPU = os.path.join(ROOT, "dtree_cuda")
DATASETS = ["mushroom", "chess", "connect4", "adult", "covertype_50k", "covertype_200k", "covertype"]
SCALING = ["covertype_10k", "covertype_25k", "covertype_50k", "covertype_100k", "covertype_200k",
           "covertype_400k", "covertype_581k"]
METRICS = ["gain", "gainratio", "gini"]
SWEEP = ["32", "128", "512", "2048", "8192"]
GPU_FIELDS = ["gpu_init_ms", "transfer_ms", "cpu_rank_ms", "hist_ms", "hist_kernel_ms", "hist_d2h_ms", "idx_h2d_ms",
              "hist_other_ms", "cpu_score_ms", "cpu_small_ms", "cpu_other_ms", "levels", "batches", "gpu_nodes",
              "cpu_subtrees", "gpu_min_rows", "gpu_mem_budget_mb", "gpu_peak_mb"]
TIMEOUT = 1800


def host():
    return re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname()) or "host"


def run(binary, args):
    p = subprocess.run([binary] + args, capture_output=True, text=True, timeout=TIMEOUT)
    if p.returncode != 0:
        raise RuntimeError(f"{os.path.basename(binary)} {' '.join(args)}: exit {p.returncode}: {p.stderr.strip()[-500:]}")
    out = {}
    for ln in p.stdout.splitlines():
        if ln.startswith("SUMMARY"):
            out.update(dict(t.split("=", 1) for t in ln.split()[1:]))
        elif ln.startswith("GPU name="):
            m = re.match(r'GPU name="(.*)" cc=(\S+) mem_total_mb=(\S+) mem_free_mb=(\S+)', ln)
            out.update(gpu_name=m.group(1), gpu_cc=m.group(2), gpu_mem_total_mb=m.group(3))
    return out


def median_of(runs, keys):
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in runs if r.get(k) not in (None, "", "NA")]
        out[k] = round(statistics.median(vals), 3) if vals else ""
    return out


def bench_pair(args, runs):
    cpu = [run(CPU, args) for _ in range(runs)]
    gpu = [run(GPU, args) for _ in range(runs)]
    c = median_of(cpu, ["train_ms", "predict_ms", "predict_test_ms", "load_ms", "peak_rss_kb"])
    g = median_of(gpu, ["train_ms", "predict_ms", "predict_test_ms", "load_ms", "peak_rss_kb"] + GPU_FIELDS)
    same = all(cpu[0][k] == gpu[0][k] for k in ("nodes", "leaves", "depth", "train_acc", "test_acc"))
    common = ("train_ms", "predict_ms", "predict_test_ms", "load_ms", "peak_rss_kb")
    row = {"nodes": cpu[0]["nodes"], "depth": cpu[0]["depth"], "train_rows": cpu[0]["train_rows"],
           "test_acc": cpu[0]["test_acc"], "same_result": int(same),
           **{f"cpu_{k}": v for k, v in c.items()},
           **{(f"gpu_{k}" if k in common else k): v for k, v in g.items()}}
    tr_c, tr_g = c["train_ms"], g["train_ms"]
    row["train_speedup"] = round(tr_c / tr_g, 3) if tr_g else ""
    # End to end: everything after loading the CSVs (CPU: train + predict; GPU: context
    # creation + upload + train + predict).
    e2e_c = tr_c + c["predict_ms"]
    e2e_g = g["gpu_init_ms"] + g["transfer_ms"] + tr_g + g["predict_ms"]
    row["cpu_e2e_ms"], row["gpu_e2e_ms"] = round(e2e_c, 3), round(e2e_g, 3)
    row["e2e_speedup"] = round(e2e_c / e2e_g, 3) if e2e_g else ""
    row["gpu_name"] = gpu[0].get("gpu_name", "")
    return row


def machine_info(gpu_line):
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return ""
    cpu_model = sh("lscpu | grep -m1 'Model name' | cut -d: -f2-").strip() or platform.processor()
    mem = sh("awk '/MemTotal/{printf \"%.1f GiB\", $2/1048576}' /proc/meminfo")
    osname = sh(". /etc/os-release 2>/dev/null && echo $PRETTY_NAME") or platform.platform()
    l4t = sh("cat /etc/nv_tegra_release 2>/dev/null | head -1")
    nvcc = sh("${NVCC:-nvcc} --version 2>/dev/null | tail -1") or sh("/usr/local/cuda/bin/nvcc --version | tail -1")
    hc = sh(f"{ROOT}/scripts/find_nvcc_host.sh ${{NVCC:-nvcc}}")
    host_cc = f"{hc} ({sh(hc + ' -dumpfullversion')})" if hc else ""
    lines = [
        f"date:          {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"hostname:      {socket.gethostname()}",
        f"cpu:           {cpu_model}  ({os.cpu_count()} logical CPUs; benchmarks are serial, dtree single-threaded)",
        f"ram:           {mem}",
        f"os:            {osname}  kernel {platform.release()}  arch {platform.machine()}",
    ]
    if l4t:
        lines.append(f"jetson l4t:    {l4t}")
        lines.append(f"power mode:    {sh('nvpmodel -q 2>/dev/null | head -2 | paste -sd \" \" -') or 'unknown (nvpmodel -q)'}")
    lines += [
        f"gpu:           {gpu_line}",
        f"cuda (nvcc):   {nvcc}",
        f"driver:        {sh('nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1') or 'n/a (no nvidia-smi; e.g. Jetson)'}",
        f"g++:           {sh('g++ --version | head -1')}  (host code of both builds)",
        f"nvcc host cc:  {host_cc or 'see make cuda output'}",
        f"dtree commit:  {sh('git -C ' + ROOT + ' rev-parse --short HEAD')}"
        + (" + uncommitted changes in src/" if sh('git -C ' + ROOT + ' status --porcelain -- src') else ""),
    ]
    return "\n".join(lines) + "\n"


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    global TIMEOUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--skip-scaling", action="store_true")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--timeout", type=int, default=TIMEOUT, help="seconds per single run")
    a = ap.parse_args()
    TIMEOUT = a.timeout
    for b in (CPU, GPU):
        if not os.access(b, os.X_OK):
            sys.exit(f"{b} missing: run `make dtree cuda` first")
    os.makedirs(RES, exist_ok=True)
    h = host()
    probe = subprocess.run([GPU, "--train", os.path.join(ROOT, "data/examples/buys_computer.csv"), "--metric", "gain"],
                           capture_output=True, text=True)
    gpu_line = next((ln for ln in probe.stdout.splitlines() if ln.startswith("GPU ")), "unknown")
    with open(os.path.join(RES, f"machine_{h}.txt"), "w") as fh:
        fh.write(machine_info(gpu_line))
    print(open(os.path.join(RES, f"machine_{h}.txt")).read())

    rows = []
    out_main = os.path.join(RES, f"gpu_{h}.csv")
    present = [d for d in a.datasets.split(",") if os.path.exists(os.path.join(PROC, f"{d}.train.csv"))]
    missing = [d for d in a.datasets.split(",") if d not in present]
    if missing:
        print(f"skipping missing datasets: {', '.join(missing)}")
    print(f"{'section':<8} {'dataset':<15} {'metric':<9} {'depth':<5} {'cpu ms':>9} {'gpu ms':>9} {'x':>6} "
          f"{'e2e x':>6}  breakdown (ms): hist kern/d2h/idx/oth | score | small | other | init+xfer")
    for ds in present:
        for depth in ("none", "10"):
            for metric in METRICS:
                args = ["--train", os.path.join(PROC, f"{ds}.train.csv"), "--test",
                        os.path.join(PROC, f"{ds}.test.csv"), "--metric", metric]
                if depth != "none":
                    args += ["--max-depth", depth]
                try:
                    r = bench_pair(args, a.runs)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    print(f"  FAILED {ds} {metric} depth={depth}: {e}")
                    rows.append({"section": "dataset", "dataset": ds, "metric": metric, "max_depth": depth,
                                 "status": str(e)[:200]})
                    continue
                rows.append({"section": "dataset", "dataset": ds, "metric": metric, "max_depth": depth,
                             "status": "ok", **r})
                print(f"dataset  {ds:<15} {metric:<9} {depth:<5} {r['cpu_train_ms']:>9.1f} {r['gpu_train_ms']:>9.1f} "
                      f"{r['train_speedup']:>6.2f} {r['e2e_speedup']:>6.2f}  "
                      f"{r['hist_kernel_ms']:.1f}/{r['hist_d2h_ms']:.1f}/{r['idx_h2d_ms']:.1f}/{r['hist_other_ms']:.1f} | "
                      f"{r['cpu_score_ms']:.1f} | {r['cpu_small_ms']:.1f} | {r['cpu_other_ms']:.1f} | "
                      f"{r['gpu_init_ms']:.0f}+{r['transfer_ms']:.1f}", flush=True)
                write(out_main, rows)

    if not a.skip_scaling:
        for ds in [d for d in SCALING if os.path.exists(os.path.join(PROC, f"{d}.csv"))]:
            for metric in METRICS:
                try:
                    r = bench_pair(["--train", os.path.join(PROC, f"{ds}.csv"), "--metric", metric], a.runs)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    print(f"  FAILED scaling {ds} {metric}: {e}")
                    rows.append({"section": "scaling", "dataset": ds, "metric": metric, "max_depth": "none",
                                 "status": str(e)[:200]})
                    continue
                rows.append({"section": "scaling", "dataset": ds, "metric": metric, "max_depth": "none",
                             "status": "ok", **r})
                print(f"scaling  {ds:<15} {metric:<9} none  {r['cpu_train_ms']:>9.1f} {r['gpu_train_ms']:>9.1f} "
                      f"{r['train_speedup']:>6.2f} {r['e2e_speedup']:>6.2f}  gpu_peak_mb={r['gpu_peak_mb']}", flush=True)
                write(out_main, rows)
    write(out_main, rows)
    print(f"-> {os.path.relpath(out_main, ROOT)}")

    if not a.skip_sweep:
        sweep = []
        for ds in [d for d in ("covertype_200k", "covertype") if os.path.exists(os.path.join(PROC, f"{d}.train.csv"))]:
            args = ["--train", os.path.join(PROC, f"{ds}.train.csv"), "--metric", "gini"]
            cpu_ms = median_of([run(CPU, args) for _ in range(a.runs)], ["train_ms"])["train_ms"]
            for mr in SWEEP:
                g = median_of([run(GPU, args + ["--gpu-min-rows", mr]) for _ in range(a.runs)],
                              ["train_ms"] + GPU_FIELDS)
                sweep.append({"dataset": ds, "gpu_min_rows": mr, "cpu_train_ms": cpu_ms, **g,
                              "train_speedup": round(cpu_ms / g["train_ms"], 3)})
                print(f"sweep    {ds:<15} min_rows={mr:<6} cpu {cpu_ms:8.1f}  gpu {g['train_ms']:8.1f}  "
                      f"x{cpu_ms / g['train_ms']:.2f}  (d2h {g['hist_d2h_ms']}, score {g['cpu_score_ms']}, "
                      f"small {g['cpu_small_ms']})", flush=True)
        if sweep:
            write(os.path.join(RES, f"gpu_minrows_{h}.csv"), sweep)
            print(f"-> results/gpu_minrows_{h}.csv")


if __name__ == "__main__":
    main()
