#!/usr/bin/env python3
"""SuperSynth tissue-segmentation drop-in for Enhanced-SIENA (Post-Paper Extension).

Replaces FreeSurfer SynthSeg v2 with FreeSurfer SuperSynth (August 2025 checkpoint,
in-vivo mode with test-time left-right flipping) while preserving the exact
Enhanced-SIENA tissue-map contract:
    <stem>_{pve_0,pve_1,pve_2,pveseg,seg}.nii.gz on the exact input halfway grid.

NOTE: This module was developed after the IEEE JBHI paper ("Revisiting SIENA: A
Component-Wise Evaluation of Longitudinal Brain Atrophy Estimation") as a faster,
PyTorch-native successor to SynthSeg v2.

Key design details:
  1. Maps all 35 parenchymal SuperSynth labels into GM (class 2) and WM (class 3)
     and 7 ventricular/extracerebral CSF labels into CSF (class 1), preventing
     internal subcortical/hypothalamic/WM-hypointensity holes when siena_diff
     binarizes seg > 1.5.
  2. Aggregates the 56-class softmax posteriors into 4 tissue posteriors
     (Background, CSF, GM, WM) on SuperSynth's 1 mm RAS grid and resamples them
     via trilinear interpolation onto the exact input voxel grid before argmax,
     avoiding nearest-neighbor staircase artifacts on oblique halfway-space or
     thick-slice scans.
  3. Supports optional GPU serialization via the GPU_LOCK_FILE environment
     variable so multiple parallel container runs can overlap CPU registration
     and boundary-shift stages without GPU memory contention.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

# All 7 CSF labels in SuperSynth's whole-brain FreeSurfer label set.
CSF_LABELS = frozenset({4, 5, 14, 15, 24, 43, 44})

# All 26 cortical, cerebellar, subcortical, and hypothalamic GM labels.
GM_LABELS = frozenset({
    3, 8, 10, 11, 12, 13, 17, 18, 26,
    42, 47, 49, 50, 51, 52, 53, 54, 58,
    819, 820, 843, 844, 865, 866, 869, 870,
})

# All 9 cerebral/cerebellar WM, brainstem, WM-hypointensity, and optic-chiasm labels.
WM_LABELS = frozenset({2, 7, 16, 41, 46, 77, 85, 821, 822})

assert len(GM_LABELS | WM_LABELS) == 35
assert not (CSF_LABELS & GM_LABELS)
assert not (CSF_LABELS & WM_LABELS)
assert not (GM_LABELS & WM_LABELS)


def default_supersynth_dir() -> str:
    env_dir = os.environ.get("SUPERSYNTH_DIR")
    if env_dir:
        return env_dir
    if Path("/opt/SuperSynth").is_dir():
        return "/opt/SuperSynth"
    fs_home = os.environ.get("FREESURFER_HOME", "/freesurfer")
    candidate = Path(fs_home) / "python/packages/SuperSynth"
    if candidate.is_dir():
        return str(candidate)
    return "/opt/SuperSynth"


def default_model_file() -> str:
    env_model = os.environ.get("SUPERSYNTH_MODEL_FILE")
    if env_model:
        return env_model
    fs_home = os.environ.get("FREESURFER_HOME", "/freesurfer")
    return str(Path(fs_home) / "models/SuperSynth_August_2025.pth")


def default_mni_qc_seg(supersynth_dir: str) -> str:
    env_qc = os.environ.get("SUPERSYNTH_MNI_QC_SEG")
    if env_qc:
        return env_qc
    return str(Path(supersynth_dir) / "atlas/atlas.qc_seg.nii.gz")


class _FileLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None

    def __enter__(self):
        self._fh = self.path.open("r")
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None


def infer_four_class_posteriors(
    mri_path: str,
    use_gpu: bool,
    threads: int,
    supersynth_dir: str,
    model_file: str,
    mni_qc_seg: str,
):
    import torch
    from torch.nn.functional import softmax

    if supersynth_dir not in sys.path:
        sys.path.insert(0, supersynth_dir)

    from SuperSynth.frugal_models import frugal_models
    from SuperSynth.utils import (
        MRIread,
        align_volume_to_ref,
        get_label_lists_etc,
        torch_resize,
    )

    torch.set_num_threads(max(1, threads))
    if use_gpu and not torch.cuda.is_available():
        print("Warning: --gpu 1 requested, but CUDA is unavailable; falling back to CPU.", flush=True)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

    lists = get_label_lists_etc()
    whole_fs = lists[0]
    vflip_invivo = lists[16]

    csf_idx = [i for i, lab in enumerate(whole_fs) if lab in CSF_LABELS]
    gm_idx = [i for i, lab in enumerate(whole_fs) if lab in GM_LABELS]
    wm_idx = [i for i, lab in enumerate(whole_fs) if lab in WM_LABELS]
    bg_idx = [
        i
        for i, lab in enumerate(whole_fs)
        if lab not in CSF_LABELS and lab not in GM_LABELS and lab not in WM_LABELS
    ]
    assert len(csf_idx) + len(gm_idx) + len(wm_idx) + len(bg_idx) == len(whole_fs)

    im_np, aff = MRIread(mri_path, im_only=False, dtype="float")

    lock_env = os.environ.get("GPU_LOCK_FILE", "")
    lock_path = Path(lock_env) if lock_env else None
    lock_ctx = (
        _FileLock(lock_path)
        if (device.type == "cuda" and lock_path is not None and lock_path.exists())
        else nullcontext()
    )

    with lock_ctx:
        with torch.no_grad():
            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_ctx:
                im = torch.tensor(np.squeeze(im_np), dtype=torch.float32, device=device)
                while im.ndim > 3:
                    im = im.mean(dim=-1)
                im = torch.nan_to_num(im, nan=0.0, posinf=0.0, neginf=0.0)
                im, aff = torch_resize(im, aff, 1.0, device)
                im, aff = align_volume_to_ref(im, aff, aff_ref=np.eye(4), return_aff=True, n_dims=3)
                mx = float(im.max().item())
                if mx > 0.0:
                    im = im / mx

                shape_1mm = im.shape
                W = (np.ceil(np.array(shape_1mm) / 16.0) * 16).astype(int)
                idx = np.floor((W - np.array(shape_1mm)) / 2).astype(int)
                S = torch.zeros(*W, dtype=torch.float32, device=device)
                S[
                    idx[0] : idx[0] + shape_1mm[0],
                    idx[1] : idx[1] + shape_1mm[1],
                    idx[2] : idx[2] + shape_1mm[2],
                ] = im

                nets = frugal_models(model_file, mni_qc_seg, device)
                pred = nets.ssynth_inference(S[None, None, ...])
                logits = pred["seg"][
                    0,
                    :,
                    idx[0] : idx[0] + shape_1mm[0],
                    idx[1] : idx[1] + shape_1mm[1],
                    idx[2] : idx[2] + shape_1mm[2],
                ]
                seg = softmax(logits.float(), dim=0)

                # Test-time left-right flipping (official SuperSynth in-vivo protocol).
                S_flip = torch.flip(S, [0])
                pred_f = nets.ssynth_inference(S_flip[None, None, ...])
                act_f = torch.flip(pred_f["seg"][0, ...], [1])[
                    :,
                    idx[0] : idx[0] + shape_1mm[0],
                    idx[1] : idx[1] + shape_1mm[1],
                    idx[2] : idx[2] + shape_1mm[2],
                ]
                act_f = act_f[vflip_invivo, ...]
                seg = 0.5 * seg + 0.5 * softmax(act_f.float(), dim=0)

                p_bg = seg[bg_idx].sum(dim=0).detach().cpu().numpy().astype(np.float32)
                p_csf = seg[csf_idx].sum(dim=0).detach().cpu().numpy().astype(np.float32)
                p_gm = seg[gm_idx].sum(dim=0).detach().cpu().numpy().astype(np.float32)
                p_wm = seg[wm_idx].sum(dim=0).detach().cpu().numpy().astype(np.float32)

                del nets, pred, pred_f, logits, act_f, seg, S, S_flip, im
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    return (p_bg, p_csf, p_gm, p_wm), aff


def resample_to_target(
    vol: np.ndarray,
    src_aff: np.ndarray,
    tgt_shape: tuple[int, int, int],
    tgt_aff: np.ndarray,
    cval: float,
) -> np.ndarray:
    if vol.shape == tgt_shape and np.allclose(src_aff, tgt_aff, atol=1e-4):
        return vol.astype(np.float32, copy=False)
    m = np.linalg.inv(src_aff) @ tgt_aff
    out = affine_transform(
        vol.astype(np.float32, copy=False),
        matrix=m[:3, :3],
        offset=m[:3, 3],
        output_shape=tgt_shape,
        order=1,
        mode="constant",
        cval=cval,
    )
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def save_nifti(data: np.ndarray, affine: np.ndarray, out_path: Path, dtype) -> None:
    img = nib.Nifti1Image(data.astype(dtype, copy=False), affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(out_path))


def strip_nifti_ext(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def main() -> int:
    default_threads = int(os.environ.get("ENHANCED_SIENA_THREADS", os.cpu_count() or 1))
    parser = argparse.ArgumentParser(
        description="SuperSynth 3-class tissue segmentation adapter for Enhanced-SIENA."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to input MRI (.nii or .nii.gz).")
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help="Number of CPU threads (0 uses all available cores).",
    )
    parser.add_argument("--output_path", type=str, default="./", help="Output directory.")
    parser.add_argument("--s", type=int, default=3, choices=(2, 3), help="Number of tissue classes (2 or 3).")
    parser.add_argument("--gpu", type=int, required=True, choices=(0, 1), help="Enable CUDA GPU (1) or CPU (0).")
    parser.add_argument("--supersynth_dir", type=str, default=None, help="Path to FreeSurfer SuperSynth code directory.")
    parser.add_argument("--model_file", type=str, default=None, help="Path to SuperSynth_August_2025.pth checkpoint.")
    args = parser.parse_args()

    mri_path = Path(args.input)
    out_dir = Path(args.output_path)
    if not mri_path.exists():
        print(f"Error: input MRI not found: {mri_path}", file=sys.stderr)
        return 1
    if not out_dir.exists():
        print(f"Error: output path not found: {out_dir}", file=sys.stderr)
        return 1

    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    use_gpu = (args.gpu == 1) and (os.environ.get("ENHANCED_SIENA_FORCE_CPU", "0") != "1")

    supersynth_dir = args.supersynth_dir or default_supersynth_dir()
    model_file = args.model_file or default_model_file()
    mni_qc_seg = default_mni_qc_seg(supersynth_dir)

    if not Path(model_file).exists():
        print(f"Error: SuperSynth checkpoint not found: {model_file}", file=sys.stderr)
        return 1

    tgt_img = nib.load(str(mri_path))
    tgt_shape = tuple(int(x) for x in tgt_img.shape[:3])
    tgt_aff = tgt_img.affine

    print(f"SuperSynth segmentation on {mri_path} (gpu={use_gpu}, threads={threads})", flush=True)
    (p_bg_1mm, p_csf_1mm, p_gm_1mm, p_wm_1mm), src_aff = infer_four_class_posteriors(
        str(mri_path),
        use_gpu=use_gpu,
        threads=threads,
        supersynth_dir=supersynth_dir,
        model_file=model_file,
        mni_qc_seg=mni_qc_seg,
    )

    p_bg = resample_to_target(p_bg_1mm, src_aff, tgt_shape, tgt_aff, cval=1.0)
    p_csf = resample_to_target(p_csf_1mm, src_aff, tgt_shape, tgt_aff, cval=0.0)
    p_gm = resample_to_target(p_gm_1mm, src_aff, tgt_shape, tgt_aff, cval=0.0)
    p_wm = resample_to_target(p_wm_1mm, src_aff, tgt_shape, tgt_aff, cval=0.0)

    stack = np.stack([p_bg, p_csf, p_gm, p_wm], axis=0)
    seg = np.argmax(stack, axis=0).astype(np.int16)
    if args.s == 2:
        # 2-class mode: merge GM+WM into class 2.
        seg = np.where(seg >= 2, 2, seg).astype(np.int16)

    stem = strip_nifti_ext(mri_path.name)
    save_nifti(p_csf, tgt_aff, out_dir / f"{stem}_pve_0.nii.gz", np.float32)
    save_nifti(p_gm, tgt_aff, out_dir / f"{stem}_pve_1.nii.gz", np.float32)
    save_nifti(p_wm, tgt_aff, out_dir / f"{stem}_pve_2.nii.gz", np.float32)
    save_nifti(seg, tgt_aff, out_dir / f"{stem}_pveseg.nii.gz", np.int16)
    save_nifti(seg, tgt_aff, out_dir / f"{stem}_seg.nii.gz", np.int16)
    print(f"Saved SuperSynth tissue maps for {stem} (brain voxels={int((seg >= 2).sum())})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
