"""Compare generated scientific values with published archived reports."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Exclude runtime measurements and volatile provenance, not scientific metrics.
EXCLUDE = {"versions","costs","preparation","base_preparation_seconds","relational_seconds",
           "base_seconds","group_seconds","artifacts","source_hashes","input_hashes",
           "script_sha256","source07_sha256","max_abs_brier_replay_error",
           "august_replay_brier_diff","training_bce","validation_curve","torch"}


def numerical(obj, path=()):
    if isinstance(obj, dict):
        for k,v in obj.items():
            if k not in EXCLUDE:
                yield from numerical(v,(*path,k))
    elif isinstance(obj,list):
        for n,v in enumerate(obj):
            yield from numerical(v,(*path,str(n)))
    elif isinstance(obj,(float,int)) and not isinstance(obj,bool):
        yield path,float(obj)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=ROOT/"runs/default")
    p.add_argument("--tolerance",type=float,default=1e-7)
    p.add_argument("--strict",action="store_true",help="Nonzero exit if any generated report differs or is incomplete.")
    args=p.parse_args()
    failures=0
    for ref in sorted((ROOT/"results/expected").glob("*.json")):
        actual=args.run_dir/"results"/ref.name
        if not actual.exists():
            print(f"{ref.name}: not generated")
            continue
        expected=dict(numerical(json.loads(ref.read_text())))
        got=dict(numerical(json.loads(actual.read_text())))
        common=set(expected)&set(got)
        diffs=sorted(((abs(expected[k]-got[k]),"/".join(k)) for k in common),reverse=True)
        bad=sum(not math.isfinite(x) or x>args.tolerance for x,_ in diffs)
        missing=len(set(expected)-set(got))
        failures+=bad+missing
        worst=diffs[0] if diffs else (0.0,"n/a")
        print(f"{ref.name}: {len(common)}/{len(expected)} values; "
              f"max delta={worst[0]:.6g} ({worst[1]}); above tolerance={bad}; missing={missing}")
    if args.strict and failures:
        raise SystemExit(1)


if __name__=="__main__":
    main()
