"""Run a staged job's command steps inside the container, on one GPU or several.

Each step is a command list from run.json. "{out}" and "{run}" expand to the run's output and run
folders, "{runs}" to the folder holding all runs (to read another run of the same study on this server), and
"python" to this interpreter. Steps run from code/ with PYTHONPATH=code/src, so
repository-relative paths such as configs/study.yaml work unchanged. A finished step leaves
out/steps/NN.done, so restarting resumes at the unfinished steps. The project CLIs resume their own
partial work (inference and ladder batches are cached). out/status.json feeds the server tools' `status`.

Optional run.json fields:
- "env": {"NAME": "value"} added to every step's environment (e.g. SLM_DTYPE for a precision check);
- "after": {"7": [2, 4], "9": []} lists, by 1-based step number, the steps a step needs. A step not listed
  needs the step before it, so a run.json without "after" runs strictly in order, exactly as before.

GPUs: CUDA_VISIBLE_DEVICES (set by the job scheduler on a multi-GPU node) lists the GPUs of the job; each running step gets one of
them, so steps whose needs are met run at the same time, one per GPU. Without the variable (the A6000 server's
container sees exactly one GPU) there is one lane. With one lane, step output goes to this process's output as
before; with several, each step writes out/steps/NN.log and this process logs starts and finishes.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write_status(path, **fields):
    fields["updated"] = time.time()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(fields))
    os.replace(temporary, path)


def needs(spec):
    """1-based step number -> set of step numbers it needs."""
    n = len(spec["steps"])
    after = {int(k): set(v) for k, v in spec.get("after", {}).items()}
    out = {}
    for i in range(1, n + 1):
        out[i] = after.get(i, {i - 1} if i > 1 else set())
        bad = [d for d in out[i] if not 1 <= d < i]
        if bad:
            raise SystemExit(f"run.json: step {i} needs {bad}; a step may only need earlier steps")
    return out


def lanes():
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    return visible or [None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--poll", type=float, default=5.0)
    args = parser.parse_args()
    run = args.run_dir
    spec = json.loads((run / "run.json").read_text())
    out, code = run / "out", run / "code"
    marks = out / "steps"
    marks.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    base_env = dict(os.environ, PYTHONPATH=str(code / "src"), **{k: str(v) for k, v in spec.get("env", {}).items()})
    steps, need = spec["steps"], needs(spec)
    total = len(steps)
    gpus = lanes()
    single = len(gpus) == 1
    if spec.get("env"):
        print(f"== run environment: {spec['env']}", flush=True)
    if not single:
        print(f"== {time.strftime('%F %T')} {len(gpus)} GPUs: {','.join(gpus)}", flush=True)

    def mark(i):
        return marks / f"{i:02d}.done"

    def command(i):
        argv = [sys.executable if part == "python" else part.replace("{out}", str(out)).replace("{runs}", str(run.parent)).replace("{run}", str(run))
                for part in steps[i - 1]]
        return argv, " ".join(argv[1:] if argv[0] == sys.executable else argv)

    done = {i for i in range(1, total + 1) if mark(i).exists()}
    running, failed = {}, []  # step -> (process, gpu, started, log handle)
    while True:
        free = [g for g in gpus if g not in {r[1] for r in running.values()}]
        ready = [i for i in range(1, total + 1) if i not in done and i not in running and need[i] <= done]
        while ready and free and not failed:
            i, gpu = ready.pop(0), free.pop(0)
            argv, shown = command(i)
            env = dict(base_env)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            where = "" if single else f" on GPU {gpu}"
            print(f"== {time.strftime('%F %T')} step {i}/{total}{where}: {shown}", flush=True)
            log = None if single else open(marks / f"{i:02d}.log", "a")
            process = subprocess.Popen(argv, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT if log else None)
            running[i] = (process, gpu, time.time(), log)
        current = "; ".join(command(i)[1] for i in sorted(running))
        if running:
            write_status(status, state="running", done=len(done), total=total, current=current,
                         running=sorted(running), gpus=len(gpus))
        for i, (process, gpu, started, log) in list(running.items()):
            code_ = process.poll()
            if code_ is None:
                continue
            if log:
                log.close()
            del running[i]
            if code_:
                failed.append((i, code_))
                print(f"== step {i} failed with code {code_}" + ("" if single else f" (log: out/steps/{i:02d}.log)"), flush=True)
            else:
                mark(i).write_text(json.dumps({"finished": time.strftime("%F %T"), "seconds": round(time.time() - started, 1),
                                               "gpu": gpu}))
                done.add(i)
                if not single:
                    print(f"== {time.strftime('%F %T')} step {i}/{total} finished", flush=True)
        if running:
            time.sleep(args.poll)
            continue
        if failed:
            i, code_ = failed[0]
            write_status(status, state="failed", done=len(done), total=total, current=command(i)[1],
                         error=f"step {i} exited with code {code_}")
            sys.exit(code_)
        if len(done) == total:
            break
        if not [i for i in range(1, total + 1) if i not in done and need[i] <= done]:
            write_status(status, state="failed", done=len(done), total=total, error="no step can start")
            sys.exit(2)
    write_status(status, state="done", done=total, total=total)
    print(f"== {time.strftime('%F %T')} all {total} steps finished", flush=True)


if __name__ == "__main__":
    main()
