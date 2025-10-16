# FMSE: Flow Matching-Based Speech Enhancement

Repository maintainer and developer: **Dev Desai**

Research foundation: this repository implements a **FlowSE-style single-flow speech enhancement pipeline** built around flow matching, complex STFT features, and ODE-based reverse-time generation. The core method follows the FlowSE paper, while the attached Interspeech 2025 paper is a **related follow-up reference** on a cascaded two-flow extension and is cited at the end of this README.

## What This Project Is

This project enhances noisy speech by learning a **conditional vector field** in the time-frequency domain and then integrating that field backward with an ODE solver to reconstruct a cleaner waveform.

At a high level, the repository:

1. Loads paired `clean/*.wav` and `noisy/*.wav` speech files.
2. Converts waveforms to complex STFT spectrograms.
3. Trains a neural network to predict the vector field required by a flow-matching formulation.
4. Runs reverse-time ODE sampling to transform noisy-conditioned latent states into enhanced speech.
5. Evaluates output quality with objective speech metrics such as PESQ, ESTOI, and SI-SDR.

## Why Flow Matching Is Used Here

Flow matching is used to reduce the sampling burden that typically comes with diffusion-based speech enhancement.

- Diffusion-based enhancement often needs many function evaluations (NFEs).
- This repository uses a flow-matching formulation so the reverse process can be solved with a lightweight ODE sampler.
- In practice, the codebase is designed around low-step Euler integration for faster inference.

That makes the project useful when you want a generative enhancement model but still care about inference efficiency.

## What Is Implemented in This Repository

The code currently implements:

- A **single conditional flow-matching model** registered as `flowmatching`
- A **PyTorch Lightning** training wrapper in `flowmse/model.py`
- Two selectable backbones:
  - `ncsnpp` (default)
  - `dcunet`
- A **white-box Euler ODE solver** for enhancement-time sampling
- Complex spectrogram preprocessing and reconstruction utilities
- Evaluation scripts that export enhanced audio and summary metrics

The code does **not** implement the cascaded two-flow architecture from the attached Interspeech 2025 paper. That paper is best read as a follow-up research reference connected to this repo's FlowSE direction, not as a line-by-line description of the code here.

## Technical Stack

### Core libraries

- **PyTorch**: tensor computation, model definition, optimization
- **PyTorch Lightning**: training loop orchestration, checkpoints, logging integration
- **torchaudio** and **soundfile**: waveform loading and saving
- **torch-ema**: exponential moving average of model parameters for stabler evaluation
- **Weights & Biases (W&B)**: experiment logging in `train.py`
- **pandas**: evaluation result tables
- **pesq** and **pystoi**: objective speech quality and intelligibility metrics

### Why each part is used

- **Complex STFT domain**: speech enhancement is easier to model when both magnitude and phase information are preserved in a frequency-time representation.
- **NCSN++ / DCUNet backbones**: these architectures are well suited to 2D spectrogram processing and conditional denoising/generative tasks.
- **Flow matching objective**: directly supervises the vector field between a noisy-conditioned path and the clean target.
- **EMA**: reduces checkpoint noise and makes validation/inference more stable.
- **Euler ODE solver**: simple, cheap, and consistent with the low-NFE design goal of FlowSE-style enhancement.

## Repository Structure

```text
FMSE/
|- train.py                          # training entry point
|- evaluate.py                       # offline enhancement + metric export
|- requirements.txt                  # environment snapshot / dependency list
|- utils.py                          # SI-SDR family metrics and helpers
|- flowmse/
|  |- model.py                       # LightningModule wrapper around the vector field model
|  |- data_module.py                 # paired clean/noisy dataset loading and STFT transforms
|  |- odes.py                        # flow-matching path definition and registry
|  |- drift_diffusion.py             # helper for deriving drift/diffusion from the ODE
|  |- sampling/
|  |  |- __init__.py                 # white-box and black-box solver factories
|  |  |- odesolvers.py               # Euler ODE solver
|  |- backbones/
|  |  |- ncsnpp.py                   # default backbone
|  |  |- dcunet.py                   # alternative backbone
|  |  |- shared.py                   # registries and time-embedding utilities
|  |- util/
|     |- inference.py                # validation-time enhancement metrics
|     |- other.py                    # padding and metric helpers
|     |- registry.py                 # generic registry utility
|     |- tensors.py                  # tensor helpers
```

## Data Layout

### Training / validation layout

`train.py` expects:

```text
<base_dir>/
|- train/
|  |- clean/
|  |- noisy/
|- valid/
|  |- clean/
|  |- noisy/
|- test/                            # optional for training, used by evaluation workflows
   |- clean/
   |- noisy/
```

Every clean file must have a matching noisy file with the same filename.

### Evaluation layout

`evaluate.py` expects:

```text
<test_dir>/
|- test/
   |- clean/
   |- noisy/
```

## How the Data Pipeline Works

`flowmse/data_module.py` is responsible for the entire feature pipeline.

### Waveform loading

- Loads paired waveform files with `torchaudio.load`
- Supports the default directory structure only
- Crops or zero-pads utterances to a fixed frame budget for batching

### STFT representation

Default settings:

- `n_fft=510`
- `hop_length=128`
- `num_frames=256`
- `window=hann`
- `center=True`

These settings produce a complex spectrogram representation that the model treats as the working space for enhancement.

### Spectrogram transform

The repository supports three input transforms:

- `exponent` (default)
- `log`
- `none`

The default path uses:

- `spec_factor=0.15`
- `spec_abs_exponent=0.5`

This compressed complex-spectrogram representation is used to make training numerically friendlier while still allowing reconstruction back to waveform space through inverse STFT.

### Normalization

By default, each pair is normalized by the maximum absolute value of the **noisy** waveform:

- `normalize=noisy`

This keeps clean/noisy pairs on the same scale during training and evaluation.

## How the Model Works

### 1. Conditional path definition

The implemented ODE is in `flowmse/odes.py` under the registered name `flowmatching`.

The conditional path uses:

- Mean: linear interpolation from clean spectrogram `x0` to noisy-conditioned target `y`
- Standard deviation: linear schedule from `sigma_min` to `sigma_max`

Default values:

- `sigma_min = 0.00`
- `sigma_max = 0.487`

### 2. Vector field learning

`flowmse/model.py` defines `VFModel`, which:

- samples a random time `t` in `[t_eps, T_rev]`
- samples a perturbed point `x_t` from the conditional path
- computes the target conditional vector field analytically
- predicts the vector field with a neural network
- minimizes either MSE or MAE between target and prediction

Default training-side hyperparameters:

- `lr = 1e-4`
- `ema_decay = 0.999`
- `t_eps = 0.03`
- `T_rev = 1.0`
- `loss_type = mse`
- `num_eval_files = 10`

### 3. Conditioning strategy

The model conditions on:

- current state `x_t`
- noisy spectrogram `y`
- time step `t`

In `VFModel.forward`, `x_t` and `y` are concatenated channel-wise before being passed into the backbone.

## Backbones

### NCSN++

The default backbone is `ncsnpp` in `flowmse/backbones/ncsnpp.py`.

Why it is used:

- strong prior for score-based and generative spectrogram modeling
- multi-resolution residual design
- attention support at selected resolutions
- effective time conditioning with Gaussian Fourier embeddings

How it is used here:

- complex spectrogram channels are split into real/imaginary components
- `x_t` and `y` become four real-valued channels
- the network predicts a two-channel output corresponding to the complex vector field

### DCUNet

An alternative backbone is implemented in `flowmse/backbones/dcunet.py`.

Why it is included:

- U-Net-style spectrogram encoder-decoder models are common and effective for speech enhancement
- it provides a more explicitly enhancement-oriented architecture alternative to NCSN++

How it is used:

- supports several DCUNet variants such as `DilDCUNet-v2`
- supports different time-embedding strategies
- directly operates on complex spectrogram structures through wrapped complex-valued layers

## Training Flow

The training entry point is `train.py`.

### What happens during training

1. The script parses dynamic arguments from the selected backbone and ODE class.
2. `VFModel` is created with the selected backbone and data module.
3. W&B logging is initialized under the `FLOWSE` project.
4. PyTorch Lightning runs training and validation.
5. Checkpoints are saved for:
   - latest epoch
   - best PESQ
   - best SI-SDR

### Minimal command

```bash
python train.py --base_dir /path/to/dataset
```

### Important implementation details

- Training is configured with `DDPPlugin(find_unused_parameters=False)`.
- The script currently hard-codes `accelerator='gpu'` and `gpus=[1]`.
- Validation-time enhancement metrics are computed by actually running enhancement on a subset of validation files.
- W&B logging is always used in the current script even though `--no_wandb` is defined.

If you run this on a machine with a different GPU layout, `train.py` will likely need a small configuration edit or launch argument refactor.

## Inference and Evaluation Flow

The enhancement/evaluation entry point is `evaluate.py`.

### What the evaluation script does

1. Loads a saved Lightning checkpoint with `VFModel.load_from_checkpoint`
2. Reads every noisy waveform under `<test_dir>/test/noisy`
3. Converts the noisy waveform to the model's STFT representation
4. Builds a white-box Euler ODE sampler
5. Integrates backward from `T_rev` to `t_eps`
6. Converts the enhanced spectrogram back to waveform
7. Saves enhanced `.wav` files and summary metrics

### Minimal command

```bash
python evaluate.py \
  --test_dir /path/to/test_dataset \
  --folder_destination /absolute/path/to/output \
  --ckpt /path/to/checkpoint.ckpt \
  --N 5
```

### Default evaluation behavior

- `odesolver_type = white`
- `odesolver = euler`
- `reverse_starting_point = 1.0`
- `last_eval_point = 0.03`
- `N = 5`

### Output files

The evaluation script writes:

- `files/*.wav` for enhanced audio
- `_results.csv` for file-level metrics
- `_avg_results.txt` for aggregate mean and standard deviation
- `_settings.txt` for inference configuration details

### Metrics used

- PESQ
- ESTOI
- SI-SDR
- SI-SIR
- SI-SAR

## Why the Design Looks Like This

This repository is clearly optimized around the following research trade-offs:

- **Generative quality over plain regression**: the model learns a conditional generative transport path instead of directly predicting a clean spectrogram in one shot.
- **Low NFE inference**: the white-box Euler solver keeps inference cheap compared with heavier diffusion samplers.
- **Strong spectrogram priors**: NCSN++ and DCUNet are both well suited to structured 2D time-frequency inputs.
- **Stable evaluation**: EMA and validation-time enhancement metrics help checkpoint selection track perceptual quality, not just training loss.

## Reproducibility Notes and Caveats

This repository is usable, but a few practical details matter:

- `requirements.txt` looks like a full environment export and contains machine-specific `@ file://` entries from Conda, so it may need cleanup on a fresh system.
- `train.py` imports `TensorBoardLogger` but does not currently use it.
- `--no_wandb` is parsed but not respected by the current logger setup.
- The current training script assumes a GPU device indexed as `1`.
- The repository includes generated cache files locally; those are not part of the source design and should not be versioned.

## Reported Results Relevant to This Repository

This repository does not ship experiment logs or checkpoints that prove reproduced metrics inside the repo itself. However, the attached follow-up Interspeech 2025 paper reports **FlowSE baseline** results that are directly relevant to this codebase's modeling direction.

The following values are taken from the **FlowSE rows** in Table 1 of the attached paper and should be read as **paper-reported reference results**, not as results automatically reproduced by this repository snapshot:

| Dataset | NFE | Main score | ESTOI | SI-SDR |
| --- | ---: | ---: | ---: | ---: |
| WSJ0+CHiME3 (H) | 6 | WB-PESQ 3.02 +- 0.04 | 0.93 +- 0.00 | 18.71 +- 0.34 |
| WSJ0+CHiME3 (L) | 5 | PESQ 2.64 +- 0.05 | 0.89 +- 0.01 | 15.34 +- 0.33 |
| WSJ0+Reverb | 9 | PESQ 2.51 +- 0.03 | 0.85 +- 0.00 | 4.01 +- 0.35 |
| VB-DMD | 5 | PESQ 2.98 +- 0.05 | 0.87 +- 0.01 | 18.97 +- 0.23 |

## Recommended Usage Summary

Use this repository if you want to:

- study a FlowSE-style speech enhancement implementation
- train a conditional flow-matching model on paired clean/noisy speech
- experiment with low-NFE ODE-based enhancement
- compare NCSN++ and DCUNet backbones for complex spectrogram generation

## Authorship and Project Credit

- **Project maintainer / repository developer**: Dev Desai
- **Original FlowSE research direction**: Seonggyu Lee, Sein Cheong, Sangwook Han, and Jong Won Shin
- **Related follow-up research on cascaded flows**: Seonggyu Lee, Sein Cheong, Sangwook Han, Kihyuk Kim, and Jong Won Shin

This README reflects the current repository contents and distinguishes repository maintenance from the original academic authorship of the underlying method.

## References

1. Seonggyu Lee, Sein Cheong, Sangwook Han, and Jong Won Shin. *FlowSE: Flow Matching-based Speech Enhancement*. ICASSP 2025. Available via IEEE Xplore: https://ieeexplore.ieee.org/document/10888274
2. Seonggyu Lee, Sein Cheong, Sangwook Han, Kihyuk Kim, and Jong Won Shin. *Speech Enhancement based on cascaded two flows*. Interspeech 2025. This is the attached paper provided for project reference.
