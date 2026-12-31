# ETR-FE

Event-Triggered Relational Feature Engineering for Short-Horizon Return Prediction in Bike-Sharing Systems.

## Reproduction

Linux, Python 3.12, GCC with C++17/OpenMP. Sufficient RAM and disk space are required for the trip-level arrays.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py verify
python run.py download
python run.py run
python compare.py
```

The original raw [Divvy](https://divvybikes.com/system-data) and [Bluebikes](https://bluebikes.com/system-data) archives are retrieved from their official servers and checked against SHA-256 digests. They are not redistributed.

Run only the main CatBoost ablation with `python run.py run --experiment ablation`; list the complete execution plan with `python run.py run --dry-run`. Dependencies are resolved automatically. Use `--run-dir runs/fresh` for a new independent run.

| Directory | Contents |
|---|---|
| `src/` | Feature construction, individual return estimation, probability evaluation and compiled kernels |
| `experiments/` | Executable experiments named by scientific purpose |
| `reference/` | Immutable protocol inputs and pre-analysis lock |
| `models/` | Original August-fitted A/B3 models for the locked forward test |
| `results/expected/` | Archived reports |
| `runs/` | Generated reports, intermediate artifacts and logs printed to the terminal |

The fixed configuration is in `config.toml`. The reference period is August 1–7, 2019; training August 8–21; validation August 22–31; September test; locked October forward test. The main horizon and departure window are both 180 seconds. Sensitivity experiments retain their own prescribed settings.

The single environment uses the recorded versions of the later experiments. Earlier classifier comparisons originally used Python 3.12.3, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0 and PyTorch 2.12.1+cu130 on CUDA; the unified CPU environment may yield different neural-network values. The original audit and CatBoost replay assertions remain enabled. The checksum-locked main implementation is retained verbatim. The archived reports are not copied as newly generated results. Fresh numerical equivalence across the full unified workflow has not yet been established.

```bash
python -m unittest discover -s tests
```
