# Course project notebooks

## Contents

- [A_TDS_Baseline.ipynb](A_TDS_Baseline.ipynb): original single-user TDS training experiment (40 epochs).
- [A_Error_Analysis.ipynb](A_Error_Analysis.ipynb): full-session inference, CER verification and reference-aligned qualitative error analysis for TDS, GRU and CNN+GRU.
- [C: Training data efficiency](../experiments/tds_data_efficiency/README.md): 25% and 50% training-session experiments, notebook, sampling manifest and evaluation results.
- [B_GRU_Architecture_Experiments.ipynb](B_GRU_Architecture_Experiments.ipynb): member B's original executed GRU and CNN+GRU training and testing notebook (public archive with raw text examples omitted). Reproduction log and scalar files: [Part B results](../results/gru_architecture/README.md).

## Reproduction prerequisites

Obtain the course-provided subject 89335547 HDF5 files and preserve the official train/validation/test split in `config/user/single_user.yaml`. Set the dataset root and checkpoint paths to your own locations. The original notebooks use Google Drive under `Courses/ECE247_project/`.

The successful inference runtime was Colab T4, Python 3.12.13, PyTorch 2.3.0+cu121, torchvision 0.18.0+cu121, PyTorch Lightning 1.8.6, packaging 25.0. Install repository requirements with the compatible pip version specified therein. Restart the session after dependency installation; if packaging imports fail, reinstall packaging==25.0 and restart.

For a fresh error-analysis runtime, clone the repository before running the notebook, for example `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/chiawenwang/emg2qwerty.git /content/emg2qwerty_error_analysis`. The original inference used commit `fc657b119ea42e4c59fb67e4d842b68c01f1d122`, which may be checked out for exact reproduction. Mount Drive before accessing dataset/checkpoint paths. Obtain the three selected checkpoints from the group or reproduce training; checkpoints and raw data are not added by these notebook commits. The baseline notebook's final testing example contains a placeholder checkpoint path: replace it and set `dataset.root` and `trainer.devices=1` before executing. See C's README for the reduced-data procedure.

## Reported results (CER, percent)

| Experiment | Validation | Test |
|---|---:|---:|
| TDS 100% | 22.31 | 23.92 |
| GRU 512 | 20.80 | 70.61 |
| CNN+GRU 512 | 22.46 | 23.36 |
| TDS 25% | 88.08 | 88.80 |
| TDS 50% | 46.43 | 46.90 |

The inference notebook uses reference-to-prediction edit operations for conventional deletion and insertion rates; the upstream metric implementation uses prediction-to-reference operations. Total CER is unaffected. The public notebook copies retain selected numerical outputs but omit raw decoded text displays, private checkpoint links and unnecessary runtime metadata. Original executed notebooks remain in Drive. The published copies have not been rerun end-to-end after this cleanup.
