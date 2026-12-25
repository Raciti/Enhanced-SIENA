# Enhanced-SIENA Docker Containers

Every variant of **Enhanced-SIENA** ships with its own self-contained, reproducible `Dockerfile` (`linux/amd64`), pinned by digest and SHA-256 package/model checksums. Each container compiles `siena_diff_x_siena_diff.cc` directly against the locked FSL C++ ABI, runs as a non-root user (`65534:65534`), mounts input MRIs read-only, and publishes the final Percentage Brain Volume Change (`PBVC`) atomically to `/output/pbvc.txt`.

---

## Available Container Images

### Paper Configurations (IEEE JBHI)

| Variant | Brain Extraction | Tissue Segmentation | Dockerfile | Targets | Model Assets Needed |
| --- | --- | --- | --- | --- | --- |
| **`siena-vanilla`** | BET2 (default) | FAST | `containers/siena-vanilla/Dockerfile` | `siena-vanilla` (CPU) | None |
| **`siena-f1`** | BET2 (`-B -f 0.1`) | FAST | `containers/siena-vanilla/Dockerfile` | `siena-f1` (CPU) | None |
| **`siena-f3`** | BET2 (`-B -f 0.3`) | FAST | `containers/siena-vanilla/Dockerfile` | `siena-f3` (CPU) | None |
| **`siena-ss`** *(Recommended)* | SynthStrip | FAST | `containers/siena-ss/Dockerfile` | `cpu`, `cuda` | None (bundled in base image) |
| **`siena-seg`** | BET2 | SynthSeg v2 (`--robust`) | `containers/siena-seg/Dockerfile` | `cpu`, `cuda` | `synthseg` (~215 MB) |
| **`siena-ss-seg`** | SynthStrip | SynthSeg v2 (`--robust`) | `containers/siena-ss-seg/Dockerfile` | `cpu`, `cuda` | `synthseg` (~215 MB) |

### Post-Paper Extensions (PyTorch SuperSynth)

> **Note:** The two SuperSynth variants below were developed **after** the original IEEE JBHI manuscript to replace the TensorFlow-based SynthSeg v2 segmentation stage with FreeSurfer's PyTorch **SuperSynth** (August 2025 checkpoint). They are not part of the original paper's ADNI/PPMI evaluation tables.

| Variant | Brain Extraction | Tissue Segmentation | Dockerfile | Targets | Model Assets Needed |
| --- | --- | --- | --- | --- | --- |
| **`siena-supersynth`** | BET2 | SuperSynth (PyTorch) | `containers/siena-supersynth/Dockerfile` | `cpu`, `cuda` | `supersynth` (~1.07 GB) |
| **`siena-ss-supersynth`** | SynthStrip | SuperSynth (PyTorch) | `containers/siena-ss-supersynth/Dockerfile` | `cpu`, `cuda` | `supersynth` (~1.07 GB) |

---

## 1. Download Verified Model Assets

`siena-vanilla`, `siena-f1`, `siena-f3`, and `siena-ss` require **no prior download**.

For the SynthSeg v2 and/or SuperSynth containers, run `containers/prepare.py` (pure Python standard library; verifies every SHA-256 checksum against `containers/common/assets.lock.json`):

```bash
# Download all model assets (SynthSeg v2 + SuperSynth)
python3 containers/prepare.py

# Or download only the assets for a specific variant / model family
python3 containers/prepare.py --target synthseg
python3 containers/prepare.py --target supersynth
python3 containers/prepare.py --target siena-ss-supersynth
```

Assets are cached under `.cache/enhanced-siena-assets/` (git-ignored).

---

## 2. Build Container Images

All builds must be invoked from the **repository root** with Docker BuildKit enabled (default in Docker 23+).

### Using the Build Helper Script

```bash
# Build all CPU images (enhanced-siena/<variant>:latest)
bash containers/build.sh

# Build a single CPU image
bash containers/build.sh siena-ss

# Build a CUDA GPU image (enhanced-siena/<variant>:cuda)
bash containers/build.sh --cuda siena-ss-supersynth

# Build both CPU and CUDA images for all variants
bash containers/build.sh --both all
```

### Direct `docker build` Examples

```bash
# SIENA Vanilla / SIENA-f1 / SIENA-f3 (CPU only)
docker build --platform linux/amd64 --target siena-vanilla -f containers/siena-vanilla/Dockerfile -t enhanced-siena/siena-vanilla:latest .
docker build --platform linux/amd64 --target siena-f1      -f containers/siena-vanilla/Dockerfile -t enhanced-siena/siena-f1:latest .
docker build --platform linux/amd64 --target siena-f3      -f containers/siena-vanilla/Dockerfile -t enhanced-siena/siena-f3:latest .

# SIENA-SS (CPU or CUDA)
docker build --platform linux/amd64 --target cpu  -f containers/siena-ss/Dockerfile -t enhanced-siena/siena-ss:latest .
docker build --platform linux/amd64 --target cuda -f containers/siena-ss/Dockerfile -t enhanced-siena/siena-ss:cuda .

# SIENA-SEG / SIENA-SS-SEG (CPU or CUDA)
docker build --platform linux/amd64 --target cpu  -f containers/siena-seg/Dockerfile    -t enhanced-siena/siena-seg:latest .
docker build --platform linux/amd64 --target cuda -f containers/siena-ss-seg/Dockerfile -t enhanced-siena/siena-ss-seg:cuda .

# Post-paper extensions: SIENA-SuperSynth / SIENA-SS-SuperSynth (CPU or CUDA)
docker build --platform linux/amd64 --target cuda -f containers/siena-supersynth/Dockerfile    -t enhanced-siena/siena-supersynth:cuda .
docker build --platform linux/amd64 --target cuda -f containers/siena-ss-supersynth/Dockerfile -t enhanced-siena/siena-ss-supersynth:cuda .
```

---

## 3. Running a Container

Inputs must be **whole-head 3D T1-weighted NIfTI scans** (`.nii` or `.nii.gz`) with millimeter spatial units, passed in **baseline then follow-up** order. Do not pass pre-skull-stripped scans because SIENA requires skull surfaces to constrain affine registration.

### CPU Run (Default — retains only `pbvc.txt`)

```bash
mkdir -p results/sub01_siena_ss
docker run --rm --init --network none \
  --user "$(id -u):$(id -g)" \
  --cpus 2 --memory 8g \
  -v /path/to/mris:/data:ro \
  -v "$PWD/results/sub01_siena_ss:/output" \
  enhanced-siena/siena-ss:latest \
  /data/sub01_t0.nii.gz /data/sub01_t1.nii.gz \
  --threads 2
```

### CUDA GPU Run (e.g., Post-Paper `SIENA-SS-SuperSynth`)

```bash
mkdir -p results/sub01_siena_ss_supersynth
docker run --rm --init --network none --gpus all \
  --user "$(id -u):$(id -g)" \
  --cpus 2 --memory 16g \
  -v /path/to/mris:/data:ro \
  -v "$PWD/results/sub01_siena_ss_supersynth:/output" \
  enhanced-siena/siena-ss-supersynth:cuda \
  /data/sub01_t0.nii.gz /data/sub01_t1.nii.gz \
  --gpu --threads 2 --verbose
```

> **Tip:** CUDA images can also run on CPU simply by omitting `--gpus all` and `--gpu`.

### Runner CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `baseline followup` | *(required)* | Whole-head 3D T1 MRI paths inside the container (e.g. `/data/t0.nii.gz /data/t1.nii.gz`). |
| `--output-dir DIR` | `/output` | Output directory where `pbvc.txt` (and verbose folder) is written. |
| `--output-name FILE` | `pbvc.txt` | Output filename inside `--output-dir`. Never overwrites an existing file. |
| `--work-dir DIR` | `/work` | Temporary scratch directory (mount a fast host disk if needed). |
| `--threads N` | `1` | CPU threads for FSL/OpenBLAS/PyTorch/TensorFlow. |
| `--gpu` | `false` | Enable CUDA GPU acceleration (requires `:cuda` image and `--gpus all`). |
| `--verbose` | `false` | Retain full SIENA outputs (`report.siena`, `report.html`, renders, masks, flows, `metrics.json`, `console.log`) in `<output-dir>/<variant>/`. |
| `--bet-opts "..."` | *(none)* | Custom BET2 option string for BET2-based variants (`siena-vanilla`, `siena-seg`, `siena-supersynth`), e.g. `--bet-opts "-B -f 0.3"`. |
| `--siena-opts "..."` | *(none)* | Additional SIENA flags forwarded verbatim (e.g. `--siena-opts "-2 -t2"`). |

---

## 4. Resource Guidelines & Multi-Container GPU Locking

| Variant | Suggested RAM Limit | GPU VRAM (if `--gpu`) | Notes |
| --- | --- | --- | --- |
| `siena-vanilla` / `-f1` / `-f3` | 4–8 GiB | — | CPU-only |
| `siena-ss` | 8–12 GiB | ~2 GiB | SynthStrip accelerated on GPU |
| `siena-seg` / `siena-ss-seg` | 16–24 GiB | ~6–8 GiB | SynthSeg v2 `--robust` can exceed 16 GiB RAM on large/thick-slice 1 mm resampled volumes |
| `siena-supersynth` / `siena-ss-supersynth` | 12–16 GiB | ~8–12 GiB | Pure PyTorch (`fp16` autocast on CUDA) |

### Optional GPU Serialization for Batch Processing

When running multiple SIENA GPU containers concurrently on a single GPU (so their CPU FLIRT/boundary-shift stages overlap while GPU neural network inference is serialized), mount a shared empty lock file and set `GPU_LOCK_FILE`:

```bash
touch /tmp/siena_gpu0.lock
docker run --rm --gpus '"device=0"' \
  -v /tmp/siena_gpu0.lock:/run/gpu.lock:ro \
  -e GPU_LOCK_FILE=/run/gpu.lock \
  ...
```

Both `mri_synthstrip` and `supersynth.py` automatically acquire an exclusive `flock` around GPU inference only, releasing the GPU immediately for other workers during FSL registration and edge-displacement stages.

---

## 5. Reproducibility & Licensing Notes

- **FSL stack**: Locked via `containers/common/linux-64.lock` (`fsl-siena 2111.1`, `fsl-bet2`, `fsl-fast4`, `fsl-flirt`, `fsl-avwutils`). Standard-space MNI152 atlases (`-m`/`-t`/`-b`) are omitted to keep images compact; default whole-head SIENA execution does not use them.
- **C++ compilation**: `siena_diff_x_siena_diff.cc` is compiled inside the container image against the exact locked FSL shared libraries (`containers/common/build_siena_diff.py`), avoiding host/container ABI mismatches.
- **Non-commercial research licences**: Built images bundle components from [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html) and [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense) (SynthStrip, SynthSeg v2, SuperSynth). Please adhere to their respective research licences when building or distributing containers.
