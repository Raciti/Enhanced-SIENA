"""Repository integrity and unit tests for Enhanced-SIENA (no FSL/Docker required)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestEnhancedSienaRepo(unittest.TestCase):
    def test_shell_scripts_syntax_and_executable(self):
        sh_scripts = [
            REPO / "pipe/SIENA_VANILLA",
            REPO / "pipe/SIENA-f1",
            REPO / "pipe/SIENA-f3",
            REPO / "pipe/SIENA-SS",
            REPO / "pipe/SIENA-SEG",
            REPO / "pipe/SIENA-SS-SEG",
            REPO / "pipe/SIENA-SUPERSYNTH",
            REPO / "pipe/SIENA-SS-SUPERSYNTH",
            REPO / "code/pipe_scripts/siena_cal_sienadiff",
            REPO / "containers/common/mri_synthseg",
        ]
        bash_scripts = [
            REPO / "code/pipe_scripts/build_siena_diff.sh",
            REPO / "containers/build.sh",
        ]
        for script in sh_scripts:
            self.assertTrue(script.is_file(), f"Missing {script}")
            self.assertTrue(os.access(script, os.X_OK), f"Not executable: {script}")
            res = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"sh -n failed on {script}: {res.stderr}")
        for script in bash_scripts:
            self.assertTrue(script.is_file(), f"Missing {script}")
            self.assertTrue(os.access(script, os.X_OK), f"Not executable: {script}")
            res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n failed on {script}: {res.stderr}")

    def test_python_scripts_compile(self):
        py_files = [
            REPO / "code/pipe_scripts/findskull.py",
            REPO / "code/pipe_scripts/synthseg.py",
            REPO / "code/pipe_scripts/supersynth.py",
            REPO / "containers/prepare.py",
            REPO / "containers/common/runner.py",
            REPO / "containers/common/cuda_launch.py",
            REPO / "containers/common/extract_fsl.py",
            REPO / "containers/common/build_siena_diff.py",
            REPO / "containers/common/mri_synthstrip",
        ]
        for py_file in py_files:
            self.assertTrue(py_file.is_file(), f"Missing {py_file}")
            res = subprocess.run([sys.executable, "-m", "py_compile", str(py_file)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"py_compile failed on {py_file}: {res.stderr}")

    def test_cli_help_entrypoints(self):
        for script in (
            REPO / "containers/common/runner.py",
            REPO / "containers/prepare.py",
        ):
            res = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"--help failed on {script}: {res.stderr}")

    def test_runner_parse_siena_and_variants(self):
        runner = load_module("enhanced_siena_runner", REPO / "containers/common/runner.py")
        for variant, spec in runner.VARIANTS.items():
            script_path = REPO / "pipe" / spec["script"]
            self.assertTrue(script_path.is_file(), f"Variant {variant} missing script {script_path}")

        valid_report = (
            "corr1=1.0100000000 corr2=1.0300000000 corr=1.0200000000\n"
            "PBVC 1.2000000000 %\n"
            "PBVC -1.2400000000 %\n"
            "finalPBVC -1.2200000000 %\n"
        )
        self.assertAlmostEqual(runner.parse_siena(valid_report), -1.22, places=6)

        bad_report = (
            "corr1=1.01 corr2=1.03 corr=1.02\n"
            "PBVC 1.20 %\n"
            "PBVC -1.24 %\n"
            "finalPBVC -0.50 %\n"
        )
        with self.assertRaises(ValueError):
            runner.parse_siena(bad_report)

    def test_cuda_launch_detection(self):
        launcher = load_module("enhanced_siena_cuda_launch", REPO / "containers/common/cuda_launch.py")
        self.assertFalse(launcher.gpu_requested(["a.nii.gz", "b.nii.gz"], {}))
        self.assertTrue(launcher.gpu_requested(["a.nii.gz", "b.nii.gz", "--gpu"], {}))
        self.assertTrue(launcher.gpu_requested(["a.nii.gz", "b.nii.gz"], {"ENHANCED_SIENA_GPU": "1"}))

    def test_assets_lock_valid(self):
        lock = json.loads((REPO / "containers/common/assets.lock.json").read_text(encoding="utf-8"))
        self.assertIn("synthseg", lock["groups"])
        self.assertIn("supersynth", lock["groups"])
        for group, rels in lock["groups"].items():
            self.assertGreater(len(rels), 0, f"Empty asset group {group}")
            for rel in rels:
                self.assertIn(rel, lock["files"], f"Group {group} references missing file {rel}")
        for rel, entry in lock["files"].items():
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$", f"Invalid sha256 for {rel}")
            self.assertTrue(entry["url"].startswith("https://"), f"Non-HTTPS URL for {rel}")
            self.assertGreaterEqual(entry["size"], 0)

    def test_dockerfiles_copy_sources_exist(self):
        lock = json.loads((REPO / "containers/common/assets.lock.json").read_text(encoding="utf-8"))
        asset_keys = set(lock["files"].keys())
        dockerfiles = sorted((REPO / "containers").glob("*/Dockerfile"))
        expected_dirs = {
            "siena-vanilla",
            "siena-ss",
            "siena-seg",
            "siena-ss-seg",
            "siena-supersynth",
            "siena-ss-supersynth",
        }
        self.assertEqual({df.parent.name for df in dockerfiles}, expected_dirs)

        for df in dockerfiles:
            content = df.read_text(encoding="utf-8")
            for line in content.splitlines():
                stripped = line.strip()
                if not stripped.startswith("COPY "):
                    continue
                tokens = stripped.split()[1:]
                # Filter out --from=..., --chmod=..., --link flags.
                if any(t.startswith("--from=") for t in tokens):
                    continue
                paths = [t for t in tokens if not t.startswith("--")]
                sources = paths[:-1]
                for src in sources:
                    if src.startswith(".cache/enhanced-siena-assets/"):
                        rel = src.removeprefix(".cache/enhanced-siena-assets/")
                        if "*" in rel:
                            pattern = "^" + re.escape(rel).replace(r"\*", ".*") + "$"
                            matched = [k for k in asset_keys if re.match(pattern, k)]
                            self.assertGreater(len(matched), 0, f"{df}: glob {src} matches no asset in assets.lock.json")
                        else:
                            # Exact file or directory prefix in assets.lock.json.
                            matched = [k for k in asset_keys if k == rel or k.startswith(rel + "/")]
                            self.assertGreater(len(matched), 0, f"{df}: {src} missing from assets.lock.json")
                    else:
                        self.assertTrue((REPO / src).exists(), f"{df}: COPY source missing: {src}")

    def test_supersynth_label_invariants_static(self):
        # Verify label sets directly from AST/source even if nibabel/scipy aren't installed locally.
        src = (REPO / "code/pipe_scripts/supersynth.py").read_text(encoding="utf-8")
        self.assertIn("assert len(GM_LABELS | WM_LABELS) == 35", src)
        self.assertIn("SuperSynth_August_2025.pth", src)
        self.assertIn("order=1", src)

    def test_readme_overview_image_exists(self):
        img = REPO / "assets/enhanced_siena_overview.png"
        self.assertTrue(img.is_file(), "Missing assets/enhanced_siena_overview.png")
        self.assertGreater(img.stat().st_size, 50_000)


if __name__ == "__main__":
    unittest.main()
