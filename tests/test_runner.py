"""Step runner (pipeline/run.py): order, GPU lanes, failure, resume, environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "pipeline" / "run.py"


def step(name, seconds=0.0, fail=False):
    """A step that records its start/end time, its GPU and SLM_TEST to {out}/<name>.json."""
    code = (f"import json,os,time,sys; t=time.time(); time.sleep({seconds}); "
            f"json.dump(dict(start=t,end=time.time(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),"
            f"env=os.environ.get('SLM_TEST')),open(sys.argv[1],'w')); sys.exit({1 if fail else 0})")
    return ["python", "-c", code, "{out}/" + name + ".json"]


def run(tmp_path, spec, gpus=None):
    (tmp_path / "code" / "src").mkdir(parents=True, exist_ok=True)
    (tmp_path / "run.json").write_text(json.dumps(spec))
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    result = subprocess.run([sys.executable, str(RUNNER), "--run-dir", str(tmp_path), "--poll", "0.05"],
                            env=env, capture_output=True, text=True)
    return result, json.loads((tmp_path / "out" / "status.json").read_text())


def times(tmp_path, name):
    return json.loads((tmp_path / "out" / f"{name}.json").read_text())


def test_without_after_runs_in_order_on_one_lane(tmp_path):
    result, status = run(tmp_path, {"steps": [step("a", 0.2), step("b", 0.2), step("c")]}, gpus="0,1,2")
    assert result.returncode == 0 and status["state"] == "done"
    a, b, c = (times(tmp_path, n) for n in "abc")
    assert a["end"] <= b["start"] and b["end"] <= c["start"]


def test_independent_steps_share_gpus(tmp_path):
    spec = {"steps": [step("a", 0.6), step("b", 0.6), step("c")], "after": {"2": [], "3": [1, 2]}}
    result, status = run(tmp_path, spec, gpus="4,7")
    assert result.returncode == 0, result.stdout + result.stderr
    a, b, c = (times(tmp_path, n) for n in "abc")
    assert b["start"] < a["end"] and a["start"] < b["end"]  # overlapped
    assert {a["gpu"], b["gpu"]} == {"4", "7"}
    assert c["start"] >= max(a["end"], b["end"])
    assert (tmp_path / "out" / "steps" / "01.log").exists()


def test_single_gpu_streams_output_and_keeps_order(tmp_path):
    spec = {"steps": [step("a"), step("b")], "after": {"2": []}}
    result, _ = run(tmp_path, spec)
    assert result.returncode == 0 and not (tmp_path / "out" / "steps" / "01.log").exists()
    assert times(tmp_path, "a")["gpu"] is None


def test_failure_stops_new_steps_and_resume_skips_done(tmp_path):
    spec = {"steps": [step("a"), step("b", fail=True), step("c")]}
    result, status = run(tmp_path, spec)
    assert result.returncode == 1 and status["state"] == "failed" and "step 2" in status["error"]
    assert not (tmp_path / "out" / "c.json").exists()
    first = times(tmp_path, "a")["start"]
    spec["steps"][1] = step("b")
    result, status = run(tmp_path, spec)
    assert result.returncode == 0 and status["state"] == "done"
    assert times(tmp_path, "a")["start"] == first  # step 1 was not rerun


def test_environment_and_bad_needs(tmp_path):
    result, _ = run(tmp_path, {"steps": [step("a")], "env": {"SLM_TEST": "float32"}})
    assert result.returncode == 0 and times(tmp_path, "a")["env"] == "float32"
    (tmp_path / "run.json").write_text(json.dumps({"steps": [step("a"), step("b")], "after": {"1": [2]}}))
    bad = subprocess.run([sys.executable, str(RUNNER), "--run-dir", str(tmp_path)], capture_output=True, text=True)
    assert bad.returncode != 0 and "only need earlier steps" in bad.stderr


def test_runs_placeholder_points_at_the_runs_folder(tmp_path):
    run_dir = tmp_path / "runs" / "r1"
    spec = {"steps": [["python", "-c", "import sys,pathlib; pathlib.Path(sys.argv[2]).write_text(sys.argv[1])",
                       "{runs}/other/out", "{out}/where.txt"]]}
    result, status = run(run_dir, spec)
    assert result.returncode == 0 and status["state"] == "done"
    assert (run_dir / "out" / "where.txt").read_text() == str(tmp_path / "runs" / "other" / "out")
