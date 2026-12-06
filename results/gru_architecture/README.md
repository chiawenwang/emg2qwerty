# Part B: GRU / CNN+GRU architecture comparison

## Contents

- [Executed experiment notebook](../../notebooks/B_GRU_Architecture_Experiments.ipynb) (archived copy of B's Colab notebook; contains training cells, output excerpts and testing commands).
- [metrics.csv](metrics.csv): best validation CER and final full-session test CER in percent. Earlier GRU widths and learning-rate ablation document optimization history; the two final architecture candidates are **GRU512** and **CNN+GRU512**.
- `logs/<experiment>/emg2qwerty.log`: original Hydra training logs from Google Drive (configuration/initialization metadata). These original logger files **do not contain full epoch-by-epoch console output**.
- `logs/gru512_final_test.log` and `logs/cnn_gru512_final_test.log`: complete final evaluation stdout/stderr including validation and test metrics. The original notebook also retains selected training console output.
- `tensorboard/<experiment>/events.out.tfevents.*`: original TensorBoard scalar event stream for 40-epoch experiments, with the one short CNN+GRU 384 smoke-test event under `cnn_gru384_smoke/`.

View scalars using `tensorboard --logdir results/gru_architecture/tensorboard` from the repository root. Run names identify architecture and hyperparameters; TensorBoard files preserve original log values and were not recomputed or modified. Some run directories had additional tiny post-training event files; only the principal scalar event per run is archived here. Full directories including checkpoint, Hydra config and other events remain in Google Drive.

## Results (CER, percent; lower is better)

| Model | Best validation CER | Final official-session test CER |
|---|---:|---:|
| TDS baseline (Part A, [source](../tds_baseline/)) | 22.30837 | 23.92479 |
| GRU 128 | 82.01152 | not evaluated here |
| GRU 256 | 28.88791 | not evaluated here |
| GRU 256, LR=0.0003 | ~94.86 | not evaluated here |
| GRU 384 | 23.39389 | not evaluated here |
| GRU 512 | **20.80195** | 70.60731 |
| CNN+GRU 512 | 22.46345 | **23.36287** |

Model selection was performed on official validation data; test metrics are evaluation-only and should not be used to retroactively tune hyperparameters. The major validation/test gap for pure GRU 512 needs interpretation; do not assume a proven cause. The original `metrics.py` edit-operation direction can interchange the *labels* IER and DER; total CER is unaffected. Part A's [error analysis](../error_analysis/) addresses this for common test-session comparisons.

## Reproducibility and checkpoints

- Code: [GRU](../../emg2qwerty/gru_lightning.py), [CNN+GRU](../../emg2qwerty/cnn_gru_lightning.py), [GRU config](../../config/model/gru_ctc.yaml), [CNN+GRU config](../../config/model/cnn_gru_ctc.yaml), and official [single-user split](../../config/user/single_user.yaml).
- Original Colab: https://colab.research.google.com/drive/15eHjd48Sh1xmpQOHjV_ugKmOnSwHBgLh — use **File → Save a copy in Drive** before running; adjust project, data and checkpoint paths.
- Full GRU512 run: https://drive.google.com/drive/folders/1iSj6ku8hm5LisT2FJP1gFkthVMkDo7uh ; checkpoint `epoch=36-step=4440.ckpt`: https://drive.google.com/file/d/1knYFeMVbt_C5YSPtFT-vTZ5AxbiGI_c0/view
- Full CNN+GRU512 run: https://drive.google.com/drive/folders/1d_G8WrnQmXdD6t8KrArNYR7QWK0FjqBQ ; checkpoint `epoch=34-step=4200.ckpt`: https://drive.google.com/file/d/1ug3fHDA704UBWAbVNGbb_eJ_iL4OBUIc/view
- Official subject 89335547 HDF5 dataset is not in this public repository. Obtain access through the course-provided source and use the existing official train/val/test split. The training notebooks used `/content/drive/MyDrive/Courses/ECE247_project/data`, which is environment-specific.
- The public repository intentionally excludes raw HDF5, large .ckpt model weights, and full decoded text samples. No new model training or inference was performed to prepare this archive.

**Note:** Source `config/model/gru_ctc.yaml` defaults to hidden_size=128 and `cnn_gru_ctc.yaml` defaults to hidden_size=384; final 512 variants were trained with command-line override `module.hidden_size=512`. Both final models were trained for 40 epochs with Adam LR 0.001, two bidirectional GRU layers, seed 1501 and full official training split. Follow the exact historical Hydra config inside each linked Drive run for a strict reproduction.
