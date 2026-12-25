#!/usr/bin/env python3
"""Unified containerized runner for all Enhanced-SIENA pipeline variants.

Supports:
  Paper configurations (IEEE JBHI):
    - siena-vanilla      (BET2 + FAST)
    - siena-f1           (BET2 -B -f 0.1 + FAST)
    - siena-f3           (BET2 -B -f 0.3 + FAST)
    - siena-ss           (SynthStrip + FAST)
    - siena-seg          (BET2 + SynthSeg v2)
    - siena-ss-seg       (SynthStrip + SynthSeg v2)

  Post-paper extensions (PyTorch SuperSynth):
    - siena-supersynth    (BET2 + SuperSynth)
    - siena-ss-supersynth (SynthStrip + SuperSynth)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time

VARIANTS = {
    "siena-vanilla": {"script": "SIENA_VANILLA", "gpu_supported": False, "bet_supported": True, "post_paper": False},
    "siena-f1": {"script": "SIENA-f1", "gpu_supported": False, "bet_supported": False, "post_paper": False},
    "siena-f3": {"script": "SIENA-f3", "gpu_supported": False, "bet_supported": False, "post_paper": False},
    "siena-ss": {"script": "SIENA-SS", "gpu_supported": True, "bet_supported": False, "post_paper": False},
    "siena-seg": {"script": "SIENA-SEG", "gpu_supported": True, "bet_supported": True, "post_paper": False},
    "siena-ss-seg": {"script": "SIENA-SS-SEG", "gpu_supported": True, "bet_supported": False, "post_paper": False},
    "siena-supersynth": {"script": "SIENA-SUPERSYNTH", "gpu_supported": True, "bet_supported": True, "post_paper": True},
    "siena-ss-supersynth": {"script": "SIENA-SS-SUPERSYNTH", "gpu_supported": True, "bet_supported": False, "post_paper": True},
}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_input(path: Path) -> Path:
    import nibabel as nib
    import numpy as np

    path = path.resolve(strict=True)
    if not path.is_file() or not os.access(path, os.R_OK):
        raise ValueError(f"unreadable image: {path}")
    if not (path.name.endswith(".nii") or path.name.endswith(".nii.gz")):
        raise ValueError(f"expected .nii or .nii.gz input: {path}")
    image = nib.load(str(path))
    if len(image.shape) != 3 or min(image.shape) < 2 or not np.isfinite(image.affine).all():
        raise ValueError(f"expected a 3D MRI with valid affine, got shape={image.shape}: {path}")
    unit = image.header.get_xyzt_units()[0] if hasattr(image.header, "get_xyzt_units") else "mm"
    if unit != "mm":
        raise ValueError(f"MRI inputs must declare millimeter spatial units (got {unit!r}): {path}")
    return path


def parse_siena(text: str) -> float:
    calibration = re.findall(r"^corr1=([+\-\d.eE]+) corr2=([+\-\d.eE]+) corr=([+\-\d.eE]+)\s*$", text, re.M)
    if len(calibration) != 1:
        raise ValueError("missing or ambiguous SIENA self-calibration line in report.siena")
    c1, c2, c = map(float, calibration[0])
    if not all(math.isfinite(x) and x > 0 for x in (c1, c2, c)) or not math.isclose(c, (c1 + c2) / 2, rel_tol=0, abs_tol=2e-9):
        raise ValueError("invalid SIENA self-calibration values")
    final = re.findall(r"^finalPBVC\s+([+-]?[\d.eE]+)\s*%", text, re.M)
    directional = re.findall(r"^PBVC\s+([+-]?[\d.eE]+)", text, re.M)
    if len(final) != 1 or len(directional) < 2:
        raise ValueError("missing or ambiguous PBVC values in report.siena")
    v = float(final[0])
    b, f = map(float, directional[-2:])
    if not all(math.isfinite(x) for x in (v, b, f)) or abs(v - (f - b) / 2) > 2e-5:
        raise ValueError("inconsistent directional and final PBVC values")
    return v


def stop(process: subprocess.Popen | None) -> None:
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            process.wait()


def interrupted(signum, _frame):
    raise InterruptedError(signum)


def publish_pbvc(output_file: Path, value: float) -> None:
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=output_file.parent, prefix=".pbvc-", delete=False) as stream:
            staged = Path(stream.name)
            os.fchmod(stream.fileno(), 0o644)
            stream.write(f"{value:.12g}\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, output_file)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def tail_file(path: Path, size: int = 12000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - size))
        return stream.read().decode(errors="replace")


def run(args) -> None:
    import nibabel as nib
    import numpy as np

    variant = args.variant or os.environ.get("ENHANCED_SIENA_VARIANT", "")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of: {', '.join(VARIANTS)}")
    spec = VARIANTS[variant]

    use_gpu = bool(args.gpu) or (os.environ.get("ENHANCED_SIENA_GPU") == "1")
    if use_gpu and not spec["gpu_supported"]:
        raise ValueError(f"variant {variant!r} is CPU-only and does not support --gpu")
    if use_gpu and os.environ.get("ENHANCED_SIENA_IMAGE_HAS_CUDA", "0") != "1":
        raise ValueError(
            f"GPU requested (--gpu), but this container image for {variant!r} was built without CUDA. "
            f"Build/use the ':cuda' image target and pass '--gpus all'."
        )

    if args.bet_opts and not spec["bet_supported"]:
        raise ValueError(f"--bet-opts is only supported for BET2-based variants, not {variant!r}")

    baseline = validate_input(args.baseline)
    followup = validate_input(args.followup)

    output_dir = args.output_dir.resolve(strict=True)
    if not output_dir.is_dir():
        raise ValueError(f"output directory does not exist: {output_dir}")
    pbvc_file = output_dir / args.output_name
    if pbvc_file.exists() or pbvc_file.is_symlink():
        raise ValueError(f"output already exists (refusing to overwrite): {pbvc_file}")

    retained = (output_dir / variant) if args.verbose else None
    if retained is not None and (retained.exists() or retained.is_symlink()):
        raise ValueError(f"verbose output directory already exists: {retained}")

    root = Path(os.environ.get("ENHANCED_SIENA_ROOT", "/opt/enhanced-siena"))
    script_path = root / "pipe" / spec["script"]
    if not script_path.is_file():
        raise ValueError(f"pipeline script not found: {script_path}")

    env = os.environ.copy()
    env.update(
        FSLDIR=env.get("FSLDIR", "/opt/fsl"),
        FSLOUTPUTTYPE="NIFTI_GZ",
        FSLMULTIFILEQUIT="TRUE",
        LC_ALL="C",
        PYTHONUNBUFFERED="1",
        ENHANCED_SIENA_ROOT=str(root),
        ENHANCED_SIENA_PYTHON=env.get("ENHANCED_SIENA_PYTHON", sys.executable),
        ENHANCED_SIENA_THREADS=str(args.threads),
        ENHANCED_SIENA_GPU="1" if use_gpu else "0",
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(args.threads),
        TF_NUM_INTRAOP_THREADS=str(args.threads),
        TF_NUM_INTEROP_THREADS="1",
    )
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    fsl_lib = Path(env["FSLDIR"]) / "lib"
    if fsl_lib.is_dir():
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(fsl_lib), env.get("LD_LIBRARY_PATH"))))

    with tempfile.TemporaryDirectory(prefix=f"{variant}-", dir=str(args.work_dir.resolve(strict=True))) as scratch:
        work = Path(scratch)
        env["TMPDIR"] = scratch
        folder = retained if retained is not None else (work / "run")
        folder.mkdir(parents=True, exist_ok=True)
        analysis_dir = folder / "analysis"

        for name, img_path in (("baseline", baseline), ("followup", followup)):
            suffix = ".nii.gz" if img_path.name.endswith(".nii.gz") else ".nii"
            (work / f"{name}{suffix}").symlink_to(img_path)

        command = ["/bin/sh", str(script_path), "baseline", "followup", "-o", str(analysis_dir), "-d"]
        if args.bet_opts:
            command.extend(["-B", args.bet_opts])
        if use_gpu:
            command.append("-gpu")
        if args.siena_opts:
            command.extend(shlex.split(args.siena_opts))

        metadata = {
            "variant": variant,
            "post_paper_extension": spec["post_paper"],
            "status": "running",
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "threads": args.threads,
            "gpu": use_gpu,
            "bet_opts": args.bet_opts,
            "command": command,
            "inputs": [
                {"visit": "baseline", "path": str(baseline), "sha256": digest(baseline)},
                {"visit": "followup", "path": str(followup), "sha256": digest(followup)},
            ],
        }
        write_json(folder / "metrics.json", metadata)

        process = None
        console_log = folder / "console.log"
        started = time.perf_counter()
        try:
            with console_log.open("wb") as stream:
                process = subprocess.Popen(
                    command,
                    cwd=str(work),
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                status = process.wait()
            elapsed = time.perf_counter() - started
            if status != 0:
                raise RuntimeError(f"{variant} pipeline exited with status {status}")

            report_file = analysis_dir / "report.siena"
            if not report_file.is_file():
                raise RuntimeError(f"missing SIENA report: {report_file}")
            pbvc = parse_siena(report_file.read_text(encoding="utf-8", errors="replace"))

            for direction in ("A_to_B_flow.nii.gz", "B_to_A_flow.nii.gz"):
                flow_path = analysis_dir / direction
                if not flow_path.is_file():
                    raise RuntimeError(f"missing expected flow image: {flow_path}")
                flow = nib.load(str(flow_path))
                if not np.isfinite(np.asarray(flow.dataobj)).all():
                    raise RuntimeError(f"non-finite values in SIENA flow image: {direction}")

            metadata.update(
                status="complete",
                finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                elapsed_seconds=round(elapsed, 3),
                pbvc_percent=pbvc,
            )
            write_json(folder / "metrics.json", metadata)
            publish_pbvc(pbvc_file, pbvc)
            print(format(pbvc, ".12g"), flush=True)
        except BaseException:
            stop(process)
            metadata["status"] = "failed"
            metadata["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            try:
                write_json(folder / "metrics.json", metadata)
            except OSError:
                pass
            for log_path in (console_log, analysis_dir / "report.siena"):
                content = tail_file(log_path)
                if content:
                    print(f"--- {log_path.name} (tail) ---\n{content}", file=sys.stderr)
            raise
        finally:
            stop(process)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline", type=Path, help="Baseline whole-head 3D T1 MRI (.nii or .nii.gz)")
    parser.add_argument("followup", type=Path, help="Follow-up whole-head 3D T1 MRI (.nii or .nii.gz)")
    parser.add_argument("--output-dir", type=Path, default=Path("/output"), help="Output directory (default: /output)")
    parser.add_argument("--output-name", type=str, default="pbvc.txt", help="PBVC filename inside output-dir (default: pbvc.txt)")
    parser.add_argument("--work-dir", type=Path, default=Path("/work"), help="Scratch directory (default: /work)")
    parser.add_argument("--threads", type=positive_int, default=1, help="Number of CPU threads (default: 1)")
    parser.add_argument("--gpu", action="store_true", default=False, help="Enable CUDA GPU acceleration (requires :cuda image + --gpus all)")
    parser.add_argument("--verbose", action="store_true", default=False, help="Retain full SIENA report, HTML, renders, and intermediates")
    parser.add_argument("--bet-opts", type=str, default=None, help="Custom BET2 options string, e.g. '-B -f 0.1'")
    parser.add_argument("--siena-opts", type=str, default=None, help="Additional SIENA options string, e.g. '-2 -t2'")
    parser.add_argument("--variant", choices=tuple(VARIANTS), default=None, help="Override ENHANCED_SIENA_VARIANT (for multi-variant images)")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        run(args)
    except InterruptedError as error:
        return 128 + error.args[0]
    except Exception as error:
        print(f"enhanced-siena: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
