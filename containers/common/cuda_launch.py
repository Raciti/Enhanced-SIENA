#!/usr/local/bin/python
"""Activate the CUDA library overlay only when GPU execution is requested."""

import os
from pathlib import Path
import subprocess
import sys


def gpu_requested(argv, env) -> bool:
    return ("--gpu" in argv) or (env.get("ENHANCED_SIENA_GPU") == "1")


def main() -> int:
    env = os.environ.copy()
    if gpu_requested(sys.argv[1:], env):
        env["ENHANCED_SIENA_GPU"] = "1"
        overlay = Path("/opt/enhanced-siena/cuda")
        if env.get("CUDA_VISIBLE_DEVICES") == "-1":
            env.pop("CUDA_VISIBLE_DEVICES", None)
        env["PYTHONPATH"] = ":".join(filter(None, (str(overlay), env.get("PYTHONPATH"))))
        libraries = [str(path) for path in sorted(overlay.glob("nvidia/*/lib"))]
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (*libraries, env.get("LD_LIBRARY_PATH"))))
        env.update(TF_USE_LEGACY_KERAS="1", TF_FORCE_GPU_ALLOW_GROWTH="true")

        frameworks = env.get("ENHANCED_SIENA_CUDA_FRAMEWORKS", "torch")
        checks = {
            "torch": "import torch; assert torch.cuda.is_available(); torch.ones(1, device='cuda'); torch.cuda.synchronize()",
            "tensorflow": (
                "import tensorflow as tf\n"
                "tf.config.set_soft_device_placement(False)\n"
                "with tf.device('/GPU:0'):\n"
                "    tf.linalg.matmul(tf.ones((1, 1)), tf.ones((1, 1))).numpy()"
            ),
        }
        keys = tuple(checks.keys()) if frameworks == "both" else (frameworks,)
        for key in keys:
            if subprocess.run([sys.executable, "-c", checks[key]], env=env).returncode != 0:
                print(
                    f"CUDA is unavailable for {key}; ensure the container is launched with "
                    f"'--gpus all' and a compatible NVIDIA driver / Container Toolkit.",
                    file=sys.stderr,
                )
                return 1
    else:
        env["ENHANCED_SIENA_GPU"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = "-1"

    os.execve(sys.executable, [sys.executable, "/opt/enhanced-siena/runner.py", *sys.argv[1:]], env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
