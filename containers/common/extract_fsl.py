"""Select the minimal FSL SIENA command chain and shared ELF libraries."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

source = Path("/opt/fsl")
out = Path("/opt/fsl-min")
(out / "bin").mkdir(parents=True)
(out / "lib").mkdir()

names = set(
    "dc siena siena_diff siena_cal siena_flirt bet bet2 pairreg flirt "
    "convert_xfm avscale rmsdiff fslmaths fslstats fslval fslhd fslorient "
    "fslswapdim fslroi overlay slicer pngappend imtest imcp imrm imglob remove_ext".split()
)
seen = set()
libraries = {}
manifest = {}

while names - seen:
    name = sorted(names - seen)[0]
    seen.add(name)
    p = source / "bin" / name
    if not p.exists():
        raise RuntimeError(f"Required FSL command missing: {name}")
    shutil.copyfile(p, out / "bin" / name)
    (out / "bin" / name).chmod(0o755)
    manifest[f"bin/{name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    if p.read_bytes()[:4] == b"\x7fELF":
        listing = subprocess.check_output(["ldd", str(p)], text=True)
        if "not found" in listing:
            raise RuntimeError(listing)
        for soname, path in re.findall(r"^\s*(\S+)\s+=>\s+(/\S+)", listing, re.M):
            if path.startswith("/opt/fsl/"):
                libraries[soname] = Path(path)
    else:
        text = p.read_text(errors="replace")
        names.update(re.findall(r"\$\{?FSLDIR\}?/bin/([a-zA-Z0-9_]+)", text))

for name, p in libraries.items():
    shutil.copyfile(p, out / "lib" / name)
    manifest[f"lib/{name}"] = hashlib.sha256(p.read_bytes()).hexdigest()

canonical = {p.resolve(): name for name, p in libraries.items()}
for alias in (source / "lib").glob("*.so*"):
    p = alias.resolve()
    if p in canonical and not (out / "lib" / alias.name).exists():
        (out / "lib" / alias.name).symlink_to(canonical[p])

# Point FSL Python entrypoints to the container's single Python 3.10 runtime.
(out / "bin/python3.12").symlink_to("/usr/local/bin/python")
(out / "bin/python").symlink_to("/usr/local/bin/python")
site = source / "lib/python3.12/site-packages"
shutil.copytree(site / "fsl", out / "python/fsl", ignore=shutil.ignore_patterns("__pycache__"))
for p in site.glob("fslpy-*.dist-info"):
    shutil.copytree(p, out / "python" / p.name)

for directory in ("etc/flirtsch", "etc/luts", "etc/fonts", "doc"):
    if (source / directory).exists():
        shutil.copytree(source / directory, out / directory, symlinks=True)

(out / "provenance").mkdir()
(out / "provenance/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
shutil.copytree(source / "conda-meta", out / "provenance/conda-meta")
shutil.copyfile("/tmp/linux-64.lock", out / "provenance/linux-64.lock")
print(f"Selected {len(seen)} FSL commands and {len(libraries)} shared libraries.")
