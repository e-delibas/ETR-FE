"""ETR-FE reproduction entry point."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.request

ROOT = Path(__file__).resolve().parent
CONFIG = tomllib.loads((ROOT / "config.toml").read_text())
ARCHIVES = {
    "Divvy_Trips_2019_Q3.zip": ("https://divvy-tripdata.s3.amazonaws.com/", "5f4423f41ec7f4c004c55e05b9d510baaed25db63554c7df3da0879677f8f3da"),
    "Divvy_Trips_2019_Q4.zip": ("https://divvy-tripdata.s3.amazonaws.com/", "71160ef9a5803f107547aa95791c842b409fdf99f2fbdfe137ea120bbb157004"),
    "201908-bluebikes-tripdata.zip": ("https://s3.amazonaws.com/hubway-data/", "ff089f1a43affee2cddd65e3b3839a35717b1e44afdc1aa33cac8460bbba75c9"),
    "201909-bluebikes-tripdata.zip": ("https://s3.amazonaws.com/hubway-data/", "559bfa0c381e54fa11c96a369f9bfdc2360827eefbe45ac1fb1381b47d43367a"),
    "201910-bluebikes-tripdata.zip": ("https://s3.amazonaws.com/hubway-data/", "0f9e9983ad265f019f80cef8928ac09ceb7d819c4ca018fb8116738de583d90f"),
}
CITIES = ("Chicago", "Boston")
ORDER = tuple(CONFIG["execution"]["experiments"])
DEPS = {"event_baselines": ("ablation",), "horizon_sensitivity": ("event_baselines",),
        "diagnostics": ("horizon_sensitivity",), "feature_decomposition": ("ablation",),
        "candidate_indicator": ("trigger_controls",)}
REPORTS = json.loads((ROOT / "results/report_map.json").read_text())
TWO_CITY = {"trigger_controls", "individual_baselines", "one_minute_baseline",
            "parameter_sensitivity", "mechanism_analysis", "mobility_baseline",
            "deep_sets", "seed_crossfitting", "forward_holdout"}
LOCKED = dict(reference="2019-08-01/07", training="2019-08-08/21",
              validation="2019-08-22/31", test="2019-09-01/30",
              forward_test="2019-10-01/31", horizon_seconds=180,
              departure_window_seconds=180, seed=42, bootstrap_draws=5000)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_config():
    if CONFIG["protocol"] != LOCKED:
        raise ValueError("The published protocol is locked. Do not modify the protocol section.")
    if set(ORDER) != set(TWO_CITY)|{"ablation","event_baselines","horizon_sensitivity","diagnostics","feature_decomposition","classifier_comparison","candidate_indicator"} or len(ORDER) != 16:
        raise ValueError("Invalid experiment list.")


def verify():
    check_config()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(ROOT / name) != expected:
            raise ValueError(f"Integrity check failed: {name}")
    print("Package integrity verified.")


def resolve(path):
    return (ROOT / path).resolve()


def download(data):
    data.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ARCHIVES.items():
        path = data / name
        if not path.exists():
            temp = path.with_suffix(".part")
            for attempt in range(3):
                try:
                    print("Downloading", name, flush=True)
                    with urllib.request.urlopen(url + name, timeout=120) as src, temp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if sha(temp) != expected:
                        raise ValueError(f"Source digest mismatch: {name}")
                    temp.replace(path)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
                finally:
                    temp.unlink(missing_ok=True)
        if sha(path) != expected:
            raise ValueError(f"Source digest mismatch: {path}")
        print("Verified", name)


def plan(selection):
    todo = []
    def add(name):
        if name not in ORDER:
            raise ValueError(f"Unknown experiment: {name}")
        for dep in DEPS.get(name, ()):
            add(dep)
        if name not in todo:
            todo.append(name)
    for name in (ORDER if "all" in selection else selection):
        add(name)
    return todo


def preflight(todo):
    if sys.version_info[:2] != (3, 12) or not __debug__:
        raise RuntimeError("Use Python 3.12 with assertions enabled.")
    errors = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if "==" not in line:
            continue
        name, expected = line.strip().split("==")
        if name == "torch" and not set(todo)&{"classifier_comparison", "deep_sets"}:
            continue
        try:
            found = version(name)
        except PackageNotFoundError:
            found = "missing"
        if found != expected:
            errors.append(f"{name}: {found}; expected {expected}")
    if errors:
        raise RuntimeError("Install the pinned requirements:\n" + "\n".join(errors))
    if not shutil.which("g++"):
        raise RuntimeError("GCC C++17/OpenMP toolchain is required.")


def prepare(data, run_dir):
    verify()
    # Verify input archives before creating a working dataset view.
    for name, (_, expected) in ARCHIVES.items():
        if not (data / name).is_file():
            raise FileNotFoundError(f"{data / name}: run download first")
        if sha(data / name) != expected:
            raise ValueError(f"Source digest mismatch: {name}")
    work = run_dir / "work"
    signature = sha(ROOT / "SHA256SUMS")
    provenance = work / ".package_sha256"
    if work.exists():
        if not provenance.exists() or provenance.read_text().strip() != signature:
            raise RuntimeError("Existing run belongs to another code version; use a fresh --run-dir.")
        for source in [*(ROOT/"src").glob("*"), *(ROOT/"experiments").glob("*.py")]:
            if source.is_file() and sha(source) != sha(work/source.name):
                raise ValueError(f"Modified run source: {source.name}")
        for name, (_, expected) in ARCHIVES.items():
            if sha(work/name) != expected:
                raise ValueError(f"Modified run data: {name}")
        for src in (ROOT/"reference").glob("*"):
            if sha(src) != sha(work/"reference"/src.name):
                raise ValueError(f"Modified reference: {src.name}")
        for src in (ROOT/"models").rglob("*"):
            if src.is_file() and sha(src)!=sha(work/"frozen_models"/src.relative_to(ROOT/"models")):
                raise ValueError(f"Modified frozen model: {src.name}")
        if sha(work/"LOCK.md") != sha(ROOT/"reference/LOCK.md"):
            raise ValueError("Modified forward-test lock")
        return work
    work.mkdir(parents=True)
    for source in [*(ROOT/"src").glob("*"), *(ROOT/"experiments").glob("*.py")]:
        if source.is_file():
            target = work/source.name
            if target.exists():
                raise ValueError(f"Duplicate source: {source.name}")
            shutil.copy2(source, target)
    shutil.copytree(ROOT/"reference", work/"reference")
    shutil.copytree(ROOT/"models", work/"frozen_models")
    shutil.copy2(ROOT/"reference/LOCK.md", work/"LOCK.md")
    # Only pre-holdout development reports are seeded; no result is pre-populated.
    (work/"reports").mkdir()
    for f in (ROOT/"reference").glob("0[1-4]_*.json"):
        shutil.copy2(f, work/"reports"/f.name)
    for name in ARCHIVES:
        (work/name).symlink_to(data/name)
    provenance.write_text(signature+"\n")
    return work


def output_names(name):
    if name == "classifier_comparison":
        return ["classifier_comparison_chicago.json", "classifier_comparison_boston.json"]
    if name in TWO_CITY or name == "candidate_indicator":
        keys = [name]
        if name == "seed_crossfitting":
            keys.append("crossfitting_details")
        if name == "forward_holdout":
            keys.append("forward_feature_audit")
        return [f"{key}_{city}.json" for key in keys for city in CITIES]
    return [name+".json"]


def link_primary(work):
    # Reuse audited predictions, never replace the immutable deployment models.
    dest = work/"events07"
    dest.mkdir(exist_ok=True)
    for city in CITIES:
        path=dest/city
        if not path.exists():
            path.symlink_to(work/"extensions"/f"07_{city}_180", target_is_directory=True)


def execute(todo, data, run_dir):
    preflight(todo)
    work = prepare(data, run_dir)
    out = run_dir/"results"
    out.mkdir(exist_ok=True)
    markers = run_dir/"completed"
    markers.mkdir(exist_ok=True)
    for name in todo:
        outputs = output_names(name)
        # Re-run in a new directory for a fresh independent computation.
        marker = markers/(name+".json")
        if marker.exists():
            recorded = json.loads(marker.read_text())
            if set(recorded) != set(outputs) or any(not (out / f).is_file() or sha(out/f)!=recorded[f] for f in recorded):
                raise ValueError(f"Completed result altered: {name}")
            print("Completed:", name, flush=True)
            continue
        scripts = ["classifier_comparison_chicago","classifier_comparison_boston"] if name == "classifier_comparison" else [name]
        for script in scripts:
            print("\nExperiment:", script, flush=True)
            subprocess.run([sys.executable, str(work/(script+".py"))],cwd=work,check=True)
        if name=="ablation":
            link_primary(work)
        for filename in outputs:
            src = work / REPORTS[filename]
            if not src.is_file():
                raise FileNotFoundError(f"Experiment did not produce {src}")
            json.loads(src.read_text())
            shutil.copy2(src, out/filename)
        marker.write_text(json.dumps({f:sha(out/f) for f in outputs},indent=2)+"\n")
        print("Saved:", ", ".join(outputs), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    sub.add_parser("verify")
    d = sub.add_parser("download")
    d.add_argument("--data-dir",type=Path,default=Path(CONFIG["paths"]["data"]))
    r = sub.add_parser("run")
    r.add_argument("--experiment",nargs="+",choices=("all",*ORDER),default=["all"])
    r.add_argument("--data-dir",type=Path,default=Path(CONFIG["paths"]["data"]))
    r.add_argument("--run-dir",type=Path,default=Path(CONFIG["paths"]["run"]))
    r.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    check_config()
    if args.action=="verify":
        verify()
    elif args.action=="download":
        download(resolve(args.data_dir))
    else:
        todo=plan(args.experiment)
        if args.dry_run:
            print("\n".join(todo))
        else:
            execute(todo,resolve(args.data_dir),resolve(args.run_dir))


if __name__=="__main__":
    main()
