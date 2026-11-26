# CellGuard V3 fault classification

Causal single-fault and compound-fault experiments. Labels are commanded injections, not verified natural faults.

The official test split was already used by the team report, V1, and V2. V3 selects models on validation and scores the frozen candidates once.

```text
python scripts/run_v3.py --data <cellguard-fault-final.zip>
python scripts/run_v3_remaining.py
```

The second command waits until the first process exits, then runs the families that pass does not cover. It scores the validation-chosen finalists once.

Completed rows in `results/experiment_registry.csv` are skipped on the next run. The raw zip path is not stored.

V1 and V2 directories are inputs and are not modified. Team weights were not found, so the saved team edge model is not claimed as reproduced.
