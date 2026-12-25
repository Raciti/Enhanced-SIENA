#!/usr/bin/env python3
"""SynthSeg v2 (--robust) tissue-segmentation adapter for Enhanced-SIENA."""

import argparse
import os
import shutil
import subprocess
import sys

import nibabel as nib
import numpy as np


def load_mri(mri_path):
    print("Load MRI.", flush=True)
    mri_d = nib.load(mri_path)
    mri = mri_d.get_fdata()
    return mri, mri_d


def resolve_synthseg_bin():
    fs_home = os.environ.get("FREESURFER_HOME", "")
    if fs_home:
        candidate = os.path.join(fs_home, "bin", "mri_synthseg")
        if os.path.exists(candidate):
            return candidate
    found = shutil.which("mri_synthseg")
    return found or "mri_synthseg"


def seg(mri, output_path, threads, gpu_flag):
    cmd = [
        resolve_synthseg_bin(),
        "--i",
        mri,
        "--o",
        output_path,
        "--threads",
        str(threads),
        "--robust",
    ]
    if gpu_flag == "--cpu":
        cmd.append("--cpu")
    try:
        print(f"Executing mri_synthseg on {mri}", flush=True)
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during mri_synthseg execution: {e}", file=sys.stderr)
        sys.exit(1)


def get_grayMatter(mri):
    print("Extracting Gray Matter", flush=True)
    return np.where(
        (mri == 3) | (mri == 10) | (mri == 11) | (mri == 12) | (mri == 13) | (mri == 17) | (mri == 18)
        | (mri == 42) | (mri == 49) | (mri == 50) | (mri == 51) | (mri == 52) | (mri == 53) | (mri == 54)
        | (mri == 8) | (mri == 26) | (mri == 28) | (mri == 47) | (mri == 58) | (mri == 60),
        1,
        0,
    )


def get_whiteMatter(mri):
    print("Extracting White Matter", flush=True)
    return np.where((mri == 2) | (mri == 7) | (mri == 16) | (mri == 41) | (mri == 46), 1, 0)


def get_csf(mri):
    print("Extracting CSF", flush=True)
    return np.where(
        (mri == 24) | (mri == 4) | (mri == 5) | (mri == 14) | (mri == 15) | (mri == 43) | (mri == 44),
        1,
        0,
    )


def get_union(csf, gm, wm, classes=3):
    print("Merging tissue masks", flush=True)
    gm_lbl = np.where(gm == 1, 2, 0)
    wm_lbl = np.where(wm == 1, 2 if classes == 2 else 3, 0)
    return csf + gm_lbl + wm_lbl


def strip_nifti_ext(name):
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def save(mri, d, suffix, output_path, mri_name):
    mri_ni = nib.Nifti1Image(mri, d.affine, d.header)
    name = f"{strip_nifti_ext(mri_name)}_{suffix}.nii.gz"
    nib.save(mri_ni, os.path.join(output_path, name))


def main():
    default_threads = int(os.environ.get("ENHANCED_SIENA_THREADS", os.cpu_count() or 1))
    parser = argparse.ArgumentParser(
        description="SynthSeg v2 3-class tissue segmentation adapter for Enhanced-SIENA."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to input MRI.")
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help="Number of CPU threads (0 uses all available cores).",
    )
    parser.add_argument("--output_path", type=str, default="./", help="Output directory.")
    parser.add_argument("--s", type=int, default=3, choices=(2, 3), help="Number of tissue classes (2 or 3).")
    parser.add_argument("--gpu", type=int, required=True, choices=(0, 1), help="Use GPU (1) or CPU (0).")

    args = parser.parse_args()
    mri = args.input
    output_path = args.output_path
    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    s = args.s
    gpu = args.gpu

    if not os.path.exists(mri):
        print(f"Error: input path does not exist: {mri}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(output_path):
        print(f"Error: output path does not exist: {output_path}", file=sys.stderr)
        sys.exit(1)

    if gpu == 0 or os.environ.get("ENHANCED_SIENA_FORCE_CPU", "0") == "1":
        print("GPU not used", flush=True)
        gpu_flag = "--cpu"
    else:
        print("GPU used", flush=True)
        gpu_flag = ""

    print("Segmentation phase", flush=True)
    mri_basename = os.path.basename(mri)
    seg_path_out = os.path.join(output_path, f"{strip_nifti_ext(mri_basename)}_seg_tot.nii.gz")
    seg(mri, seg_path_out, threads, gpu_flag)
    mri_seg, mri_d = load_mri(seg_path_out)
    pve_0 = get_csf(mri_seg)
    pve_1 = get_grayMatter(mri_seg)
    pve_2 = get_whiteMatter(mri_seg)
    pve_seg = get_union(pve_0, pve_1, pve_2, classes=s)

    print("Save phase", flush=True)
    save(pve_0, mri_d, "pve_0", output_path, mri_basename)
    save(pve_1, mri_d, "pve_1", output_path, mri_basename)
    save(pve_2, mri_d, "pve_2", output_path, mri_basename)
    save(pve_seg, mri_d, "pveseg", output_path, mri_basename)
    save(pve_seg, mri_d, "seg", output_path, mri_basename)


if __name__ == "__main__":
    main()
