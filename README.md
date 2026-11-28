# CDSM-Net

CDSM-Net is a deep learning model for joint earthquake detection and P- and S-wave phase picking. It combines a bidirectional continuous dynamic modeling module with a bidirectional state-space module to represent local waveform variations and long-range temporal dependencies. Separate decoder branches produce detection, P-wave, and S-wave outputs.

This repository provides a common interface for training, evaluation, and single-waveform visualization on the Stanford Earthquake Dataset (STEAD) and the Italian Seismic Dataset for Machine Learning (INSTANCE).

## Repository structure

```text
CDSM-Net/
├── Model/
│   ├── model.py                       # Model architecture
│   ├── stead_20260507_best_model_loss.pt  # STEAD checkpoint
│   └── instance_best_model_loss.pt        # INSTANCE checkpoint
├── configs/
│   └── instance_training.json         # INSTANCE experiment settings
├── datasets/
│   └── README.md                      # Processed data format
├── processing_data/
│   ├── processing_data_stead.py       # STEAD preprocessing
│   └── processing_data_instance.py    # INSTANCE preprocessing
├── src/                               # Optional accelerated kernels
├── augmentation.py                    # Waveform augmentation
├── dataset.py                         # Dataset loader
├── engine.py                          # Training and validation loops
├── loss.py                            # Multitask loss
├── plot.py                            # Visualization
├── train.py                           # Training
├── val.py                             # Evaluation
├── test.py                            # Single-waveform visualization
├── utils.py                           # Precision and reproducibility
├── requirements.txt
└── LICENSE
```

## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.7.0, and CUDA 12.8. Training requires a compatible NVIDIA GPU. The `mamba-ssm` and `causal-conv1d` packages require compatible prebuilt wheels or a suitable CUDA toolkit and compiler.

```bash
conda create -n cdsm python=3.10 -y
conda activate cdsm
pip install torch==2.7.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install --no-build-isolation -r requirements.txt
```

## Data

Both datasets use three-component waveforms sampled at 100 Hz.

| Dataset | Samples per waveform | Dataset option |
| --- | ---: | --- |
| STEAD | 6,000 | `--dataset stead` |
| INSTANCE | 12,000 | `--dataset instance` |

Processed data are available separately at [Hugging Face](https://huggingface.co/datasets/ziye0013/CDSM). Check the repository and the original datasets for applicable access and use terms. Waveform data are not included in this Git repository.

The HDF5 file should contain a `waveforms` array with shape `[N, 3, 6000]` for STEAD or `[N, 3, 12000]` for INSTANCE. The split CSV files require the columns `h5_index`, `p_arrival_sample`, and `s_arrival_sample`; `coda_end_sample` is optional. Missing phase arrivals may be empty or NaN. Single-waveform visualization also requires `trace_name`.

For STEAD, set the source and output paths at the top of `processing_data/processing_data_stead.py`, then run:

```bash
python processing_data/processing_data_stead.py
```

For INSTANCE, place `Instance_events_counts.hdf5`, `Instance_noise.hdf5`, `metadata_Instance_events_v3.csv`, and `metadata_Instance_noise.csv` in one input directory. Then run:

```bash
python processing_data/processing_data_instance.py \
  --input-dir /path/to/raw_instance \
  --output-dir /path/to/processed_instance
```

The INSTANCE script selects 12,000-sample, 100 Hz records and splits them by source ID. It refuses to overwrite existing output files and requires substantial disk space.

## Model checkpoints

| Path | Description |
| --- | --- |
| `Model/instance_best_model_loss.pt` | INSTANCE-trained checkpoint used in the original INSTANCE experiment |
| `Model/stead_20260507_best_model_loss.pt` | Checkpoint from a separate STEAD training run |

The correspondence between the STEAD checkpoint and the final manuscript results has not been established. Use the checkpoint trained for the dataset being evaluated. These files contain serialized PyTorch model objects; only load checkpoints from trusted sources.

## Training

Run training from the repository root. For STEAD:

```bash
WANDB_MODE=offline python train.py \
  --dataset stead \
  --train_csv /path/to/stead/train.csv \
  --val_csv /path/to/stead/val.csv \
  --hdf5 /path/to/stead/merge.h5 \
  --batch_size 64 --num_workers 2 --epochs 60 --fp32
```

For INSTANCE:

```bash
WANDB_MODE=offline python train.py \
  --dataset instance \
  --train_csv /path/to/instance/train.csv \
  --val_csv /path/to/instance/val.csv \
  --hdf5 /path/to/instance/processed_instance.h5 \
  --batch_size 160 --num_workers 8 --epochs 60 --fp32
```

Adjust the batch size and number of workers for the available hardware. The learning rate scales with batch size. Training outputs are saved under `runs/` by default, including `last.pt`, `best_model.pt` selected by validation F1, and `best_model_loss.pt` selected by validation loss. Set `WANDB_MODE=disabled` to disable W&B logging. `configs/instance_training.json` records experiment settings; it is not automatically loaded by the training script. Use `python train.py --help` for all options.

## Evaluation

For STEAD:

```bash
python val.py \
  --dataset stead \
  --checkpoint Model/stead_20260507_best_model_loss.pt \
  --val_csv /path/to/stead/test.csv \
  --hdf5 /path/to/stead/merge.h5 \
  --det_thresh 0.5 --p_thresh 0.4 --s_thresh 0.35 \
  --time_tol 0.5 --fp32
```

For INSTANCE:

```bash
python val.py \
  --dataset instance \
  --checkpoint Model/instance_best_model_loss.pt \
  --val_csv /path/to/instance/test.csv \
  --hdf5 /path/to/instance/processed_instance.h5 \
  --det_thresh 0.5 --p_thresh 0.4 --s_thresh 0.35 \
  --time_tol 0.5 --fp32
```

The script saves a metric report and figures under `eval_results/` by default. It selects the highest-probability sample independently for each phase when the corresponding threshold is met. A pick is correct when its absolute error is strictly less than the tolerance; an out-of-tolerance prediction counts as both a false positive and a false negative. `MAE all` includes reference arrivals with predictions even when the error exceeds the tolerance, and excludes missing predictions. `MAE TP` uses matched picks only.

The unified evaluator derives reference picks from generated label maxima, whereas the original INSTANCE evaluation used CSV arrival times directly. Full-test equivalence, including the effect of fractional-sample labels, has not yet been verified.

## Single-waveform visualization

Provide a trace name present in the CSV file:

```bash
python test.py \
  --dataset_format stead \
  --trace_name YOUR_TRACE_NAME \
  --model_path Model/stead_20260507_best_model_loss.pt \
  --csv_path /path/to/stead/test.csv \
  --hdf5_path /path/to/stead/merge.h5 \
  --save_dir inference_results
```

For INSTANCE, set `--dataset_format instance` and use the INSTANCE checkpoint, CSV, and HDF5 paths. The generated figure contains the waveform, reference arrivals, and predicted probability curves.

## Optional Triton acceleration

For compatible CUDA and Triton installations, pass `--cfc_backend triton_seq --fp32` to `train.py` or `val.py`. The `--fast_kernels` option also enables optimized depthwise and loss implementations. The native backend is the default. Check numerical results and performance on the target hardware.

## Citation and license

When using this project, please cite the CDSM-Net manuscript and the original datasets used in your work. The code is distributed under the [GPL-3.0 license](LICENSE). Datasets and third-party packages have their own licenses and citation requirements.

