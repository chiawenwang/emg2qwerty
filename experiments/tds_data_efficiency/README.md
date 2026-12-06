# TDS Training Data Efficiency

This directory contains the TDS training-data-efficiency experiment for the UCLA ECE C147A/C247A sEMG keystroke-decoding project. It compares nested subsets of **4, 8, and 16 training sessions** for participant **89335547**, using the official emg2qwerty train/validation/test split.

The 4- and 8-session models were trained from random initialization for 40 epochs. The 16-session result reuses the team's previously trained full-data TDS baseline. Final test evaluation of the two reduced-data checkpoints has been completed.

## 1. Files and directory layout

Place this directory at `experiments/tds_data_efficiency/` inside the shared repository.

| Relative path | Contents |
|---|---|
| `TDS_Data_Efficiency_C_part.ipynb` | Working Colab notebook: setup, session sampling, configuration, training, evaluation, and analysis |
| `sampling_manifest.json` | Sampling seed and exact session lists used for the nested subsets |
| `configs/user/c_tds_25.yaml` | Four-session training configuration |
| `configs/user/c_tds_50.yaml` | Eight-session training configuration |
| `data/tds_final_results.csv` | Final validation and test CER, session/window counts, and optimizer-update budgets |
| `final_tests/tds_25_*/` | Saved 25% evaluation records |
| `final_tests/tds_50_*/` | Saved 50% evaluation records |
| `figures/tds_data_efficiency_final.pdf` | Data-efficiency figure showing validation and test CER |
| `make_data_figure.py` | Plotting script that reads the result CSV; it does not train or evaluate a model |

Keep each test run's `test_results.json`, `command.json`, and `console.log` together in its original run directory. Their names repeat across runs, so the two experiments must remain in separate subdirectories.

**The `data/` directory in this experiment package contains a small results CSV. Raw sEMG `.hdf5` recordings are stored separately in the course dataset location.**

## 2. Experimental protocol and results

- Official split: 16 training sessions, one validation session, and one test session.
- Model: the provided TDS convolutional CTC model (`model=tds_conv_ctc`).
- Sampling: NumPy random permutation with seed 1501; select its first 4 and first 8 training sessions. The smaller subset is contained in the larger subset. Use the saved manifest and YAML files for the exact session identities.
- Training: 40 epochs, batch size 32, Adam with learning rate 0.001, and training seed 1501.
- Schedule: the inherited 10-epoch warmup followed by cosine annealing.
- Preprocessing, augmentation, CTC loss, and greedy decoding: inherited from the TDS baseline.
- Model selection: lowest CER on the official validation set. The test set is used for final evaluation after checkpoint selection.
- Validation uses the original padded windows; official testing feeds the complete held-out recording as one sequence without windowing or context padding.

| Training sessions used | Sessions | Windows | Actual windows used (%) | Epochs | Optimizer updates | Validation CER (%) | Test CER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25% | 4 | 967 | 25.215 | 40 | 1,240 | 88.08 | 88.80 |
| 50% | 8 | 1,918 | 50.013 | 40 | 2,400 | 46.43 | 46.90 |
| 100% baseline | 16 | 3,835 | 100.000 | 40 | 4,800 | 22.31 | 23.92 |

CER is an error rate in percent; lower is better. The labels 25% and 50% denote fractions of training **sessions**, whereas the figure's horizontal axis uses the actual fraction of training **windows**. The CSV retains more numerical precision than this table.

## 3. Source, dependencies, and paths

Shared source repository: [chiawenwang/emg2qwerty](https://github.com/chiawenwang/emg2qwerty).

Recorded model/training source revision: [`fc657b119ea42e4c59fb67e4d842b68c01f1d122`](https://github.com/chiawenwang/emg2qwerty/tree/fc657b119ea42e4c59fb67e4d842b68c01f1d122), on `feature/gru-model` at the time of the experiments. This experiment explicitly selects TDS, even though that branch also contains recurrent models. The experiment package is an addition to the repository; its notebook and result files were not part of that historical source revision.

The recorded working environment includes Python 3.12.13, PyTorch 2.3.0, PyTorch Lightning 1.8.6, NumPy 1.26.4, and h5py 3.11.0. The supplementary tests used CUDA-enabled PyTorch 2.3.0 with CUDA 12.1. Use the repository's pinned dependencies and the notebook's setup instructions.

From the repository root, the recorded dependency-installation command is:

```bash
python -m pip install -r requirements.txt torchvision==0.18.0
```

Restart the Colab Python session after replacing core packages. Then mount Drive again and verify the package imports and CUDA availability. Plotting additionally requires Matplotlib.

The original mounted-Drive project layout was:

| Location | Purpose |
|---|---|
| `/content/drive/MyDrive/Courses/ECE247_project/emg2qwerty` | Repository checkout |
| `/content/drive/MyDrive/Courses/ECE247_project/data` | Raw session `.hdf5` files or the working shortcut to them |
| `/content/drive/MyDrive/Courses/ECE247_project/C_experiments` | Original generated configurations, training runs, checkpoints, and test records |

Update the notebook's `project`, `repo`, `data_dir`, and `output_dir` settings, and any saved checkpoint paths, to match the account and storage layout used for reproduction. Opening a shared folder in a browser does not by itself make it available at the mounted filesystem path. Obtain the raw dataset through the course-provided source.

## 4. Reproduction workflow

### A. Run through the notebook

1. Open `TDS_Data_Efficiency_C_part.ipynb` in Google Colab. Use a GPU runtime for model training and full-session evaluation.
2. Run the environment setup and Drive/path checks. Verify access to all official session files.
3. Run the data-efficiency inventory, sampling, and configuration cells. Match the generated subsets against `sampling_manifest.json`; keep the official validation and test sessions unchanged.
4. To retrain, run the formal TDS 25% and 50% training cells after their helper definitions. The helper calls are `run_tds(25)` and `run_tds(50)`. Each call creates a fresh training run. The one-epoch smoke test is a separate installation/configuration check and is not a final result.
5. To evaluate saved weights, use the final-test cells with `train=False` and the corresponding validation-selected checkpoint. These cells load weights and run validation/testing without additional training.
6. Use the final recorded results to produce the data-efficiency table and figure.

The notebook includes historical setup and other architecture/reference experiments. Run the intended data-efficiency and final-test cells in dependency order; running every historical training cell is not required to reproduce this experiment.

### B. Equivalent command-line training

Run from the repository root in a Bash/Colab environment after installing dependencies. The following example assumes the package is under `experiments/tds_data_efficiency/` and uses the original Drive dataset/output paths; adjust those paths if needed.

```bash
TDS_PACKAGE_DIR="$(pwd)/experiments/tds_data_efficiency"
TDS_DATA_DIR=/content/drive/MyDrive/Courses/ECE247_project/data
TDS_OUTPUT_DIR=/content/drive/MyDrive/Courses/ECE247_project/C_experiments
TDS_PERCENT=25
TDS_RUN_DIR="$TDS_OUTPUT_DIR/formal_runs/tds_${TDS_PERCENT}_reproduction_$(date -u +%Y%m%d_%H%M%S)_UTC"

python -u -m emg2qwerty.train \
  --config-dir "$TDS_PACKAGE_DIR/configs" \
  "user=c_tds_${TDS_PERCENT}" model=tds_conv_ctc decoder=ctc_greedy \
  train=True checkpoint=null seed=1501 batch_size=32 num_workers=2 \
  optimizer.lr=0.001 trainer.max_epochs=40 \
  trainer.accelerator=gpu trainer.devices=1 \
  ++trainer.limit_train_batches=1.0 ++trainer.limit_val_batches=1.0 \
  ++trainer.limit_test_batches=0 ++trainer.enable_progress_bar=False \
  "dataset.root=$TDS_DATA_DIR" \
  "hydra.run.dir=$TDS_RUN_DIR" hydra.job.chdir=True
```

Set `TDS_PERCENT=50` for the eight-session configuration. Test batches are disabled during training/model selection. A fresh run directory is used because the training entry point can resume from checkpoints already present in an existing run directory.

### C. Evaluate an existing checkpoint

Set `TDS_CHECKPOINT` to the full path of the selected checkpoint. Run from the repository root with `TDS_DATA_DIR` and `TDS_OUTPUT_DIR` set as above.

```bash
TDS_PERCENT=25
TDS_CHECKPOINT="$TDS_OUTPUT_DIR/formal_runs/tds_25_20261201_052005_628218_UTC/checkpoints/epoch=34-step=1085.ckpt"
TDS_EVAL_DIR="$TDS_OUTPUT_DIR/final_tests/tds_${TDS_PERCENT}_reproduction_$(date -u +%Y%m%d_%H%M%S)_UTC"

python -u -m emg2qwerty.train \
  user=single_user model=tds_conv_ctc decoder=ctc_greedy \
  train=False "checkpoint=\"$TDS_CHECKPOINT\"" \
  seed=1501 batch_size=32 num_workers=2 \
  trainer.accelerator=gpu trainer.devices=1 \
  ++trainer.limit_val_batches=1.0 ++trainer.limit_test_batches=1.0 \
  ++trainer.enable_progress_bar=False \
  "dataset.root=$TDS_DATA_DIR" \
  "hydra.run.dir=$TDS_EVAL_DIR" hydra.job.chdir=True
```

For 50%, change both `TDS_PERCENT` and `TDS_CHECKPOINT` to the matching run/checkpoint listed below. Preserve the quotes around the checkpoint value: the filenames contain `=` characters. The full `single_user` configuration is used here because validation and test sessions are identical across the subsets and no training is performed.

The saved notebook evaluation wrapper also writes `command.json`, `console.log`, and `test_results.json`. The bare command-line example above prints metrics and uses Hydra's run directory; it does not itself generate the wrapper's `test_results.json` file. For the recorded executions, consult the archived `final_tests` records.

### D. Redraw the figure without training

From this experiment directory:

```bash
python make_data_figure.py
```

If Matplotlib is not available in the plotting environment, install it with `python -m pip install matplotlib` first.

The script reads `data/tds_final_results.csv` and writes `figures/tds_data_efficiency_final.pdf` and a PNG version. It reads the window fraction from `training_window_pct` (this archive) or the compatible alternative `window_pct`, and reads CER from `validation_CER_pct` and `test_CER_pct`. Keep the CSV filename exactly `tds_final_results.csv`, without a download suffix such as `(1)`. A GPU and checkpoint files are not needed for plotting the recorded measurements.

## 5. Checkpoints and archived evaluations

Raw recordings and model checkpoints are stored separately in the team's Google Drive. Access to saved weights is through the team's existing shared-folder link. This package records their locations; it does not include the checkpoint binaries or an embedded Drive sharing URL.

The selected reduced-data checkpoints are located relative to the original project root as follows:

| Setting | Checkpoint path |
|---|---|
| 25% | `C_experiments/formal_runs/tds_25_20261201_052005_628218_UTC/checkpoints/epoch=34-step=1085.ckpt` |
| 50% | `C_experiments/formal_runs/tds_50_20261201_054705_382558_UTC/checkpoints/epoch=39-step=2400.ckpt` |

Select these validation-best checkpoints when reproducing the reported test scores; `last.ckpt` can refer to a different epoch. The full-data baseline checkpoint and its original evaluation belong to the team's baseline experiment.

Recorded final-test directories:

- `tds_25_20261205_203908_010415_UTC/`
- `tds_50_20261205_204444_010044_UTC/`

These names use UTC timestamps. Their copied records are grouped under this package's `final_tests/` directory. The saved commands/logs contain the original machine's absolute paths; update those paths when rerunning rather than treating them as portable paths.

## 6. Interpretation and metric notes

This is a **fixed-epoch** comparison, not a matched-update-budget experiment. More training sessions also yield more optimizer updates: 1,240, 2,400, and 4,800. The trend therefore does not separate the effect of data quantity from the effect of additional optimization. The runs use one subject, one sampling seed, one training seed, and one held-out test session; variation across seeds was not measured.

The inherited metric computes edit operations from prediction to reference. Accordingly, the raw logged `IER` corresponds to conventional reference-based deletions, and raw `DER` corresponds to conventional insertions. **Total CER is unchanged.** Preserve the raw records and use the corrected interpretation when discussing error types.

## 7. Source references

- [Recorded repository revision](https://github.com/chiawenwang/emg2qwerty/tree/fc657b119ea42e4c59fb67e4d842b68c01f1d122)
- [Official single-user split at that revision](https://github.com/chiawenwang/emg2qwerty/blob/fc657b119ea42e4c59fb67e4d842b68c01f1d122/config/user/single_user.yaml)
- [TDS configuration](https://github.com/chiawenwang/emg2qwerty/blob/fc657b119ea42e4c59fb67e4d842b68c01f1d122/config/model/tds_conv_ctc.yaml)
- [Training/evaluation entry point](https://github.com/chiawenwang/emg2qwerty/blob/fc657b119ea42e4c59fb67e4d842b68c01f1d122/emg2qwerty/train.py)
- [Metric implementation](https://github.com/chiawenwang/emg2qwerty/blob/fc657b119ea42e4c59fb67e4d842b68c01f1d122/emg2qwerty/metrics.py)
