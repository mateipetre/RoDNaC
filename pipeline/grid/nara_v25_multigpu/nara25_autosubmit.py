#!/usr/bin/env python3
"""Bounded overnight SLURM launcher for an existing NARA v2.5 workspace."""
import argparse
import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path

NODES = ('dgxh100-precis-wn02', 'dgxh100-precis-wn03')


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S %z'), message, flush=True)


def queue():
    output = subprocess.check_output(
        ['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%T|%N'],
        text=True, timeout=30)
    return [tuple(x.strip() for x in line.split('|'))
            for line in output.splitlines() if line.strip()]


def choose(jobs, submitted, free, minimum):
    # No extra submissions when our queue is full or an allocation is pending.
    if len(jobs) >= 2 or any(state != 'RUNNING' for _, state, _ in jobs):
        return None
    # Current NARA jobs are single-node; do not guess placement for other jobs.
    if any(node not in NODES for _, _, node in jobs):
        return None
    busy = {node for _, _, node in jobs}
    options = [(2 * (min(8, max(0, free.get(node, 0))) // 2), node)
               for node in NODES if node not in busy and node not in submitted]
    options = [x for x in options if x[0] >= minimum]
    return max(options, default=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace', default='.')
    p.add_argument('--min-gpus', type=int, choices=[4, 6, 8], default=4)
    p.add_argument('--hours', type=float, default=24)
    p.add_argument('--interval', type=int, default=60)
    p.add_argument('--target', type=int, default=600)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not (0 < a.hours <= 48 and a.interval >= 60 and 30 <= a.target <= 1200):
        p.error('hours: (0,48], interval: >=60, target: 30..1200')
    ws = Path(a.workspace).resolve()
    sys.path.insert(0, str(ws))
    import nara25
    nara25.check_workspace(ws)
    os.environ.setdefault('OLLAMA_MODELS', str(Path.home() / 'rodnac/models/ollama'))
    submitted = set()
    deadline = time.monotonic() + a.hours * 3600
    with (ws / 'autosubmit.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another autosubmit instance is active; stopping.')
        log(f'START min={a.min_gpus}, target={a.target}, hours={a.hours}, max=2 (one per node)')
        while time.monotonic() < deadline and len(submitted) < 2:
            try:
                jobs = queue()
                free = {}
                if len(jobs) < 2 and all(s == 'RUNNING' for _, s, _ in jobs):
                    for node in NODES:
                        if node in submitted or node in {n for _, _, n in jobs}:
                            continue
                        try:
                            free[node] = nara25.available_gpus(node)
                        except (RuntimeError, subprocess.SubprocessError) as e:
                            log(f'Node check failed {node}: {e}')
                decision = choose(jobs, submitted, free, a.min_gpus)
                log(f'jobs={jobs} free={free} submitted_nodes={sorted(submitted)} decision={decision}')
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                log(f'Query failed; no submission: {e}')
                decision = None
            if a.dry_run:
                log('DRY RUN: no job submitted'); return 0
            if decision:
                gpus, node = decision
                cmd = [sys.executable, str(ws / 'nara25.py'), 'submit', '--workspace', str(ws),
                       '--node', node, '--gpus', str(gpus), '--target', str(a.target)]
                log(f'SUBMIT {node} {gpus} GPUs')
                # Explicit GPU count prevents a second auto check from dropping below 4.
                # Never retry an ambiguous submission: sbatch could already have accepted it.
                result = subprocess.run(cmd, cwd=ws, text=True, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT)
                print(result.stdout, flush=True)
                if result.returncode or not re.search(r'^JOB=\d+$', result.stdout, re.M):
                    log('SUBMISSION ERROR OR UNKNOWN RESULT: stopping, inspect squeue and log')
                    return 1
                submitted.add(node)
                log(f'ACCEPTED {node} {gpus} GPUs')
            if len(submitted) < 2:
                time.sleep(min(a.interval, max(0, deadline - time.monotonic())))
        log(f'STOP accepted={len(submitted)} nodes={sorted(submitted)}; no jobs cancelled')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
