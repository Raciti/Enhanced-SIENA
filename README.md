<h1 align="center">Enhanced-SIENA</h1>

<p align="center">
  <strong>Revisiting SIENA: A Component-Wise Evaluation of Longitudinal Brain Atrophy Estimation</strong>
</p>

<p align="center">
  <a href="https://github.com/Raciti/Enhanced-SIENA"><img src="https://img.shields.io/badge/Venue-IEEE%20JBHI-00629B?style=flat-square" alt="IEEE JBHI"></a>
  <a href="containers/README.md"><img src="https://img.shields.io/badge/Docker-CPU%20%26%20CUDA%20GPU-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker"></a>
  <a href="#post-paper-update-supersynth-extension"><img src="https://img.shields.io/badge/Extension-SuperSynth%20(PyTorch)-7C3AED?style=flat-square" alt="SuperSynth Extension"></a>
</p>

<p align="center">
  <img src="assets/enhanced_siena_overview.png" alt="Enhanced-SIENA Pipeline Architecture Overview" width="100%">
</p>

Official implementation and reproducible Docker containers for **"Revisiting SIENA: A Component-Wise Evaluation of Longitudinal Brain Atrophy Estimation"** (*Riccardo Raciti, Lemuel Puglisi, Francesco Guarnera, Daniele Ravì, Sebastiano Battiato* — IEEE Journal of Biomedical and Health Informatics), together with a **post-paper PyTorch SuperSynth extension**.

---

## Overview

**SIENA** (*Structural Image Evaluation, using Normalisation, of Atrophy*, part of FSL) estimates whole-brain longitudinal atrophy as Percentage Brain Volume Change (**PBVC**) between paired structural T1-weighted MRI scans. Its front-end relies on classical intensity-based algorithms—**BET2** for skull stripping and **FAST** for tissue segmentation—whose errors can propagate through halfway-space registration and boundary-shift estimation.

In our IEEE JBHI paper, we perform a controlled $2 \times 2$ component-wise substitution study across **1,006 ADNI** and **633 PPMI** participants, replacing **BET2** with **SynthStrip** (coupled with automated skull-surface reconstruction via `findskull.py`) and **FAST** with **SynthSeg v2** (`--robust`), separately and jointly, while keeping SIENA's registration (`FLIRT`) and boundary-shift formulation intact.

> [!NOTE]
> **Repository Versioning & Post-Paper Update**
> This branch introduces reproducible **Docker containers (CPU & CUDA GPU)** for every pipeline variant, fixes path-handling and naming issues (`SEINA-SS-SEG` → `SIENA-SS-SEG`), and adds two **post-paper SuperSynth variants** (`SIENA-SuperSynth` and `SIENA-SS-SuperSynth`) developed **after** the IEEE JBHI paper. The original initial code snapshot from the paper remains preserved on the `main` branch (`0aa6aa4`).

---

## Pipeline Variants

### 1. Paper Configurations (IEEE JBHI)

| Variant | Brain Extraction | Tissue Segmentation | Script | Docker Image | Highlight |
| --- | --- | --- | --- | --- | --- |
| **`SIENA Vanilla`** | BET2 (default) | FAST | [`pipe/SIENA_VANILLA`](pipe/SIENA_VANILLA) | `enhanced-siena/siena-vanilla` | Unmodified FSL SIENA baseline |
| **`SIENA-f1`** | BET2 (`-B -f 0.1`) | FAST | [`pipe/SIENA-f1`](pipe/SIENA-f1) | `enhanced-siena/siena-f1` | Popescu et al. (2012) BET2 parameterization |
| **`SIENA-f3`** | BET2 (`-B -f 0.3`) | FAST | [`pipe/SIENA-f3`](pipe/SIENA-f3) | `enhanced-siena/siena-f3` | Popescu et al. (2012) BET2 parameterization |
| **`SIENA-SS`** | **SynthStrip** + `findskull.py` | FAST | [`pipe/SIENA-SS`](pipe/SIENA-SS) | `enhanced-siena/siena-ss` | **Strongest ADNI clinical correlations** |
| **`SIENA-SEG`** | BET2 (default) | **SynthSeg v2** (`--robust`) | [`pipe/SIENA-SEG`](pipe/SIENA-SEG) | `enhanced-siena/siena-seg` | Isolated tissue-segmentation replacement |
| **`SIENA-SS-SEG`** | **SynthStrip** + `findskull.py` | **SynthSeg v2** (`--robust`) | [`pipe/SIENA-SS-SEG`](pipe/SIENA-SS-SEG) | `enhanced-siena/siena-ss-seg` | **Lowest scan-order residual (MFRR)** |

### 2. Post-Paper Update: SuperSynth Extension

> [!IMPORTANT]
> **Developed After the IEEE JBHI Paper**
> `SIENA-SuperSynth` and `SIENA-SS-SuperSynth` are **post-paper extensions** introduced after the publication/submission of the IEEE JBHI study. They are **not** included in the original paper's ADNI/PPMI evaluation tables; they are provided here as a modern PyTorch upgrade to the SynthSeg v2 segmentation stage.

| Variant | Brain Extraction | Tissue Segmentation | Script | Docker Image | Key Upgrade |
| --- | --- | --- | --- | --- | --- |
| **`SIENA-SuperSynth`** | BET2 (default) | **SuperSynth** (PyTorch) | [`pipe/SIENA-SUPERSYNTH`](pipe/SIENA-SUPERSYNTH) | `enhanced-siena/siena-supersynth` | Replaces TensorFlow SynthSeg v2 with FreeSurfer SuperSynth |
| **`SIENA-SS-SuperSynth`** | **SynthStrip** + `findskull.py` | **SuperSynth** (PyTorch) | [`pipe/SIENA-SS-SUPERSYNTH`](pipe/SIENA-SS-SUPERSYNTH) | `enhanced-siena/siena-ss-supersynth` | Unified PyTorch stack (SynthStrip + SuperSynth, no TensorFlow) |

#### What Changed in `supersynth.py`?
- **Model & Protocol**: Runs FreeSurfer's PyTorch **SuperSynth** (`SuperSynth_August_2025.pth`) in `invivo` mode with official test-time left-right flipping and CUDA FP16 autocast.
- **Complete Parenchymal Label Mapping**: Maps all **35 parenchymal SuperSynth labels** into GM (26 cortical, cerebellar, subcortical, and hypothalamic labels) and WM (9 cerebral/cerebellar WM, brainstem, WM-hypointensity, and optic-chiasm labels) plus 7 CSF labels—preventing internal holes when `siena_diff` binarizes `seg > 1.5`.
- **Trilinear Posterior Resampling**: Aggregates the 56-class softmax posteriors into 4 tissue probability maps (`BG`, `CSF`, `GM`, `WM`) on SuperSynth's 1 mm RAS grid and resamples them via **trilinear interpolation** back onto the exact input halfway voxel grid before `argmax`, avoiding nearest-neighbor staircase jitter on oblique halfway-space or thick-slice scans.
- **No TensorFlow Dependency**: Both `SIENA-SuperSynth` and `SIENA-SS-SuperSynth` run purely on PyTorch (`CPU` or `CUDA 12.8`).

---

## Key Findings from the IEEE JBHI Paper

Summary across **ADNI** ($N = 1006$) and **PPMI** ($N = 633$) longitudinal cohorts (Tables III, VI, and Fig. 3 of the manuscript):

| Pipeline | ADNI $\Delta$CDR-SB ($r$) | ADNI $\Delta$MMSE ($r$) | ADNI $\Delta$ADAS-13 ($r$) | ADNI MFRR (pp) | PPMI MFRR (pp) | Mean Runtime (CPU / GPU) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SIENA Vanilla` | $-0.258$ | $-0.226$ | $-0.254$ | $0.379 \pm 0.881$ | $0.246 \pm 1.861$ | $1855\text{ s}$ / — |
| `SIENA-f1` (`-B -f 0.1`) | $-0.537$ | $-0.446$ | $-0.475$ | $0.161 \pm 1.120$ | $0.003 \pm 0.008$ | $2819\text{ s}$ / — |
| `SIENA-f3` (`-B -f 0.3`) | $-0.583$ | $-0.482$ | $-0.519$ | $0.129 \pm 1.308$ | $0.002 \pm 0.006$ | $2731\text{ s}$ / — |
| **`SIENA-SS`** | **$-0.608$** | **$-0.497$** | **$-0.524$** | $0.067 \pm 0.208$ | **$0.002 \pm 0.004$** | $1827\text{ s}$ / $1791\text{ s}$ |
| `SIENA-SEG` | $-0.290$ | $-0.252$ | $-0.271$ | $0.307 \pm 0.719$ | $0.111 \pm 0.316$ | $1851\text{ s}$ / **$1002\text{ s}$** |
| **`SIENA-SS-SEG`** | $-0.453$ | $-0.384$ | $-0.405$ | **$0.046 \pm 0.161$** | **$0.002 \pm 0.003$** | $1849\text{ s}$ / $1166\text{ s}$ |

- Replacing **BET2 with SynthStrip** (`SIENA-SS`) more than doubled the correlation magnitude with $\Delta$CDR-SB in ADNI ($r = -0.258 \to -0.608$, Steiger's $Z = -11.98$, adjusted $p < 0.001$) while maintaining CPU runtimes comparable to `SIENA Vanilla` (whereas `SIENA-f1`/`SIENA-f3` increased CPU runtime by 47–52%).
- Scan-order inconsistency (Mean Forward–Reverse Residual, $\text{MFRR} = \frac{1}{N}\sum |\text{PBVC}(A,B) + \text{PBVC}(B,A)|$) dropped from $0.379 \to 0.067\text{ pp}$ (`SIENA-SS`) and $0.046\text{ pp}$ (`SIENA-SS-SEG`) in ADNI, and from $0.246 \to 0.002\text{ pp}$ in PPMI.

---

## Quickstart with Docker (Recommended)

Every variant has its own standalone, reproducible `Dockerfile` under [`containers/`](containers/README.md) with both **CPU** and **CUDA GPU** build targets.

### 1. Prepare Official Model Weights (Only for SynthSeg / SuperSynth Variants)

`siena-vanilla`, `siena-f1`, `siena-f3`, and `siena-ss` need **no external downloads**. For SynthSeg v2 or SuperSynth images, download and SHA-256-verify the official FreeSurfer assets once:

```bash
# Download assets for all variants, or specify e.g. --target synthseg / --target supersynth
python3 containers/prepare.py --target all
```

### 2. Build Container Images

```bash
# Build all CPU images (enhanced-siena/<variant>:latest)
bash containers/build.sh

# Or build a specific variant (CPU or CUDA GPU)
bash containers/build.sh siena-ss
bash containers/build.sh --cuda siena-ss-supersynth
```

### 3. Run on a Longitudinal MRI Pair

Inputs must be **whole-head 3D T1-weighted NIfTI images** (`.nii` or `.nii.gz`) in **baseline → follow-up** order:

```bash
# Paper's recommended configuration (SIENA-SS, CPU)
mkdir -p results/sub01_siena_ss
docker run --rm --init --network none \
  --user "$(id -u):$(id -g)" \
  -v /path/to/mris:/data:ro \
  -v "$PWD/results/sub01_siena_ss:/output" \
  enhanced-siena/siena-ss:latest \
  /data/baseline.nii.gz /data/followup.nii.gz --verbose

# Post-paper SuperSynth extension (SIENA-SS-SuperSynth, CUDA GPU)
mkdir -p results/sub01_siena_ss_supersynth
docker run --rm --init --network none --gpus all \
  --user "$(id -u):$(id -g)" \
  -v /path/to/mris:/data:ro \
  -v "$PWD/results/sub01_siena_ss_supersynth:/output" \
  enhanced-siena/siena-ss-supersynth:cuda \
  /data/baseline.nii.gz /data/followup.nii.gz --gpu --verbose
```

By default, only the final `pbvc.txt` is published to `/output`. Add `--verbose` to retain `report.siena`, `report.html`, boundary-shift renders, masks, flow maps, and `metrics.json`. See [`containers/README.md`](containers/README.md) for full build options, resource limits, custom BET options (`--bet-opts`), and multi-container GPU locking.

---

## Native (Non-Docker) Installation & Usage

If you prefer running directly on a workstation with local **FSL** and **FreeSurfer** installations:

### Prerequisites
- **FSL** (`$FSLDIR` set; tested with FSL v6.0.7.17 / `fsl-siena 2111.1`)
- **FreeSurfer** (`$FREESURFER_HOME` set; v7.4.1 for `mri_synthstrip` and `mri_synthseg`; SuperSynth checkpoint + code for the post-paper SuperSynth variants)
- **Python 3.10+** with `numpy`, `scipy`, `nibabel` (plus `torch` for SuperSynth variants)

### Compile `siena_diff` (Required for `SIENA-SEG`, `SIENA-SS-SEG`, `SIENA-SuperSynth`, `SIENA-SS-SuperSynth`)

Because precompiled binaries are tied to the host FSL C++ ABI, compile `siena_diff_x_siena_diff.cc` locally against your `$FSLDIR`:

```bash
bash code/pipe_scripts/build_siena_diff.sh
```

### Execute Any Pipeline Variant

All scripts in `pipe/` can be invoked from any directory using standard FSL `siena` arguments (plus `-gpu` for DL variants):

```bash
# Paper configurations
./pipe/SIENA_VANILLA   baseline.nii.gz followup.nii.gz -o out_vanilla
./pipe/SIENA-f1        baseline.nii.gz followup.nii.gz -o out_f1
./pipe/SIENA-f3        baseline.nii.gz followup.nii.gz -o out_f3
./pipe/SIENA-SS        baseline.nii.gz followup.nii.gz -o out_ss -gpu
./pipe/SIENA-SEG       baseline.nii.gz followup.nii.gz -o out_seg -gpu
./pipe/SIENA-SS-SEG    baseline.nii.gz followup.nii.gz -o out_ss_seg -gpu

# Post-paper SuperSynth extensions (set SUPERSYNTH_DIR and SUPERSYNTH_MODEL_FILE if non-default)
./pipe/SIENA-SUPERSYNTH    baseline.nii.gz followup.nii.gz -o out_supersynth -gpu
./pipe/SIENA-SS-SUPERSYNTH baseline.nii.gz followup.nii.gz -o out_ss_supersynth -gpu
```

---

## Repository Structure

```text
Enhanced-SIENA/
├── assets/
│   └── enhanced_siena_overview.png      # Architecture & variant overview diagram
├── pipe/                                # Native shell pipelines (FSL SIENA CLI-compatible)
│   ├── SIENA_VANILLA                    # BET2 + FAST
│   ├── SIENA-f1                         # BET2 (-B -f 0.1) + FAST
│   ├── SIENA-f3                         # BET2 (-B -f 0.3) + FAST
│   ├── SIENA-SS                         # SynthStrip + FAST
│   ├── SIENA-SEG                        # BET2 + SynthSeg v2
│   ├── SIENA-SS-SEG                     # SynthStrip + SynthSeg v2
│   ├── SIENA-SUPERSYNTH                 # [Post-Paper] BET2 + SuperSynth
│   └── SIENA-SS-SUPERSYNTH              # [Post-Paper] SynthStrip + SuperSynth
├── code/pipe_scripts/
│   ├── findskull.py                     # Automated skull-surface reconstruction from SynthStrip mask
│   ├── synthseg.py                      # SynthSeg v2 (--robust) 3-class tissue adapter
│   ├── supersynth.py                    # [Post-Paper] SuperSynth 4-class posterior resampling adapter
│   ├── siena_diff_x_siena_diff.cc       # Modified SIENA edge-displacement & segmentation C++ driver
│   ├── siena_cal_sienadiff              # Modified SIENA self-calibration wrapper
│   └── build_siena_diff.sh              # Local C++ build helper against $FSLDIR
├── containers/                          # Standalone Dockerfiles (CPU & CUDA) for every variant
│   ├── README.md                        # Full container build & execution documentation
│   ├── prepare.py                       # SHA-256-verified FreeSurfer asset downloader
│   ├── build.sh                         # One-command multi-variant builder
│   ├── common/                          # Shared runner, CUDA launcher, FSL/Python/asset locks
│   ├── siena-vanilla/Dockerfile         # Targets: siena-vanilla, siena-f1, siena-f3
│   ├── siena-ss/Dockerfile              # Targets: cpu, cuda
│   ├── siena-seg/Dockerfile             # Targets: cpu, cuda
│   ├── siena-ss-seg/Dockerfile          # Targets: cpu, cuda
│   ├── siena-supersynth/Dockerfile      # [Post-Paper] Targets: cpu, cuda
│   └── siena-ss-supersynth/Dockerfile   # [Post-Paper] Targets: cpu, cuda
└── tests/
    └── test_repo.py                     # Automated validation tests (scripts, locks, Dockerfiles, adapters)
```

---

## Citation

If you use this codebase or containers in your research, please cite our IEEE JBHI paper:

```bibtex
@article{raciti2026revisiting,
  author  = {Raciti, Riccardo and Puglisi, Lemuel and Guarnera, Francesco and Rav{\`i}, Daniele and Battiato, Sebastiano},
  title   = {Revisiting {SIENA}: A Component-Wise Evaluation of Longitudinal Brain Atrophy Estimation},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026}
}
```

Please also cite the underlying neuroimaging tools used by each variant:
- **FSL / SIENA / BET2 / FLIRT / FAST**: Smith et al., *NeuroImage* (2002, 2004); Jenkinson (2005); Zhang et al., *IEEE TMI* (2001).
- **SynthStrip**: Hoopes et al., *NeuroImage* (2022).
- **SynthSeg v2**: Billot et al., *Medical Image Analysis* (2023).
- **SuperSynth** *(post-paper extension)*: Iglesias et al., FreeSurfer SuperSynth (2025).

---

## License

Pipeline scripts derived from FSL SIENA retain the original **FSL non-commercial research licence** (University of Oxford / Oxford University Innovation). FreeSurfer tools and model weights (SynthStrip, SynthSeg v2, SuperSynth) are governed by the **FreeSurfer Software License**. Original scripts, adapters, and container definitions in this repository are provided for academic and non-commercial research use.
