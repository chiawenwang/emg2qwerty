# Experiment records by group member

## Part B: GRU / CNN+GRU

- [Architecture comparison results](gru_architecture/README.md): archived executed Colab notebook, Hydra training logs for GRU ablations and CNN+GRU, original TensorBoard scalar event files, final test logs, checkpoint provenance, and metric summary. The public archive excludes raw HDF5 recordings and large model checkpoints.

## Part A: experiment records

## TDS baseline (100% training sessions)

- `tds_baseline/emg2qwerty.log`: original Hydra training run from 2026-11-23 08:31:09, 40 epochs, seed 1501, batch size 32, 16 training sessions and official validation/test split.
- `tds_baseline/hydra_configs/`: original configuration, Hydra runtime settings and overrides.
- `tds_baseline/lightning_logs/version_0/`: original TensorBoard event files and hyperparameters. To inspect them, run `tensorboard --logdir results/tds_baseline/lightning_logs` from the repository root.
- `tds_baseline/tds_conv_ctc_final_test.log`: independent evaluation on 2026-11-30 using `tds_best.ckpt` (evaluation only, `train: false`).

## Full-session error analysis

- `error_analysis/metrics_check.csv`: original numerical output from 2026-12-05, including character counts, CER, component error rates and agreement with the original test CER for all three models.
- `error_analysis/metadata.json`: original run metadata, code revision, checkpoint paths and decoder. The historical TDS checkpoint is `epoch=39-step=4800.ckpt`. Historical Drive paths document provenance and need to be adapted for reproduction.

| Model | Validation CER (%) | Test CER (%) |
|---|---:|---:|
| TDS baseline | 22.308374 | 23.924789 |

The raw IER/DER fields in the original emg2qwerty test log are computed in prediction-to-reference direction. The error-analysis CSV uses reference-to-prediction operations (conventional deletion/insertion definitions). Total CER is unchanged. These are original experimental artifacts, not newly executed experiments.

See [notebooks](../notebooks/README.md) for execution instructions and [Part C](../experiments/tds_data_efficiency/README.md) for reduced-data experiments. Large checkpoints, HDF5 recordings and complete ground-truth/prediction texts and alignment CSVs are not published in this public repository. Original outputs remain in the group's Drive for authorized course verification.
