"""Compile code/pipe_scripts/siena_diff_x_siena_diff.cc against the container FSL ABI."""

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

ARMAWRAP_URL = "https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/linux-64/fsl-armawrap-0.7.0-hc1c3352_2.tar.bz2"
ARMAWRAP_SHA256 = "5fd899a62186cc8aa9d55221a4b78750b5f0b2d83872dfce3739f84634ef9b8b"

archive = Path("/tmp/armawrap.tar.bz2")
urllib.request.urlretrieve(ARMAWRAP_URL, archive)
actual_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
if actual_sha != ARMAWRAP_SHA256:
    raise RuntimeError(f"armawrap archive checksum mismatch: {actual_sha} != {ARMAWRAP_SHA256}")

headers = Path("/build/armawrap")
headers.mkdir(parents=True, exist_ok=True)
with tarfile.open(archive) as source:
    for member in source:
        if member.isfile() and member.name.startswith("include/"):
            target = headers / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.extractfile(member).read())

code = Path("/build/siena_diff_x_siena_diff.cc")
out = Path("/opt/enhanced-siena/bin")
out.mkdir(parents=True, exist_ok=True)
binary = out / "siena_diff"

command = [
    "g++",
    "-std=c++17",
    "-O2",
    "-DNDEBUG",
    "-I/opt/fsl/include",
    "-I/build/armawrap/include",
    str(code),
    "-o",
    str(binary),
    "-L/opt/fsl/lib",
    "-Wl,-rpath,/opt/fsl/lib",
    "-lfsl-newimage",
    "-lfsl-miscmaths",
    "-lfsl-NewNifti",
    "-lfsl-znz",
    "-lfsl-cprob",
    "-lfsl-utils",
    "-l:libopenblas.so.0",
    "-l:libz.so.1",
    "-l:libstdc++.so.6",
]
subprocess.run(command, check=True)
binary.chmod(0o755)

ldd_out = subprocess.check_output(["ldd", str(binary)], text=True)
if "not found" in ldd_out:
    raise RuntimeError(f"Unresolved shared libraries in compiled siena_diff:\n{ldd_out}")

report = {
    "source_sha256": hashlib.sha256(code.read_bytes()).hexdigest(),
    "compiled_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    "command": command,
    "armawrap_headers": {"url": ARMAWRAP_URL, "sha256": ARMAWRAP_SHA256},
}
(out / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
print("Compiled siena_diff successfully:", report["compiled_binary_sha256"])
