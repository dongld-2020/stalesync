# `code/` — incomplete in this snapshot

This directory holds only the modules that were exchanged as patches while the
experiments were being run. The full working tree lives on the machine the runs were
executed on, at `~/stalebank/code_stalebank`. **Copy it over this directory before the
first push**, so that the repository is self-contained:

```bash
rsync -a --delete \
  --exclude 'runs/' --exclude 'data/' --exclude '.git/' \
  --exclude '__pycache__/' --exclude '*.pyc' --exclude 'wandb/' \
  ~/stalebank/code_stalebank/   /path/to/stalesync/code/
```

The copy overwrites the files below with the authoritative versions, which matters for
`scripts/make_abl2.py` and `scripts/make_stage2.py`: the versions here predate the three
fixes applied during the ablation and stage-2 runs (the `min_size = 5` client sweep, a
strategy override replacing rather than merging the strategy block, and the FEMNIST
`femnist_writers = 100` / `val_size = 1500` memory settings). `scripts/fix_abl2.py` is
the first of those fixes, kept for the record.

Present here:

```
stalebank/simulator.py       buffered async event loop, Downlink, SystemModel cost model
stalebank/sparsify.py        per-tensor top-K, error feedback, QSGD, byte accounting
stalebank/config.py          config schema, defaults, downlink construction
stalebank/data.py            partitioning, FEMNIST loader with the validation hold-out
stalebank/metrics.py         evaluation and per-device-class accuracy
stalebank/backend.py         device and dtype handling
stalebank/client_common.py   local SGD loop
proto/tests/                 downlink and simulation unit tests
scripts/                     config generators and run drivers for every stage
analysis/select_best.py      hyper-parameter selection from the pilot logs
run_experiment.py            single-run entry point
```

Missing until the copy above is made: the strategy implementations (`stalebank/strategies/`),
the models, the method YAML files under `configs/methods/`, and the package metadata.
