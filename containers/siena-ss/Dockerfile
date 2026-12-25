# syntax=docker/dockerfile:1
# Enhanced-SIENA: SIENA-SS (SynthStrip + FAST)
# Paper's recommended configuration for clinical studies (IEEE JBHI).
#
# Build targets:
#   --target cpu   (default, lightweight CPU-only image)
#   --target cuda  (adds PyTorch CUDA 12.8 overlay for GPU-accelerated SynthStrip)

FROM mambaorg/micromamba:2.3.3@sha256:800e7ade3ffe29c9a9ac2026163131495f8197c3852e572c5835beb4e8a33cd6 AS fsl-build
USER root
ARG TARGETARCH
COPY containers/common/linux-64.lock /tmp/linux-64.lock
COPY containers/common/extract_fsl.py /build/extract_fsl.py
RUN test "$TARGETARCH" = amd64 \
    && micromamba create --yes --no-rc --prefix /opt/fsl --file /tmp/linux-64.lock \
    && /opt/fsl/bin/python /build/extract_fsl.py

FROM python:3.10.18-slim-trixie@sha256:594ef156eb80e7992517eadae6c4561f4618b9c325212de8340092c240561c99 AS fslpy-deps
COPY containers/common/requirements-fslpy.lock /build/requirements-fslpy.lock
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-cache-dir --no-deps --only-binary=:all: --require-hashes \
    --target /fslpy-deps -r /build/requirements-fslpy.lock

FROM freesurfer/synthstrip:1.8@sha256:ebbc177221194371f16362513ace68312a22922bb581bdfa618ac7ff9c1d2c06 AS cpu
USER root
RUN rm -f /freesurfer/models/synthstrip.nocsf.1.pt \
    && find /freesurfer -type d -name __pycache__ -prune -exec rm -rf '{}' +
COPY --from=fslpy-deps /fslpy-deps /freesurfer/env/lib/python3.10/site-packages/
COPY --from=fsl-build /opt/fsl-min /opt/fsl
COPY pipe/SIENA-SS /opt/enhanced-siena/pipe/SIENA-SS
COPY code/pipe_scripts/findskull.py /opt/enhanced-siena/code/pipe_scripts/findskull.py
COPY containers/common/mri_synthstrip /freesurfer/bin/mri_synthstrip
COPY containers/common/runner.py /opt/enhanced-siena/runner.py
ENV PYTHONUSERBASE=/freesurfer/env \
    FREESURFER_HOME=/freesurfer \
    FSLDIR=/opt/fsl \
    FSLOUTPUTTYPE=NIFTI_GZ \
    FSLMULTIFILEQUIT=TRUE \
    PYTHONPATH=/opt/fsl/python \
    PATH=/opt/fsl/bin:/freesurfer/bin:/usr/local/bin:/freesurfer:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    LC_ALL=C \
    PYTHONDONTWRITEBYTECODE=1 \
    ENHANCED_SIENA_VARIANT=siena-ss \
    ENHANCED_SIENA_ROOT=/opt/enhanced-siena \
    ENHANCED_SIENA_PYTHON=/usr/local/bin/python \
    ENHANCED_SIENA_IMAGE_HAS_CUDA=0 \
    CUDA_VISIBLE_DEVICES=-1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
RUN chmod 755 /freesurfer/bin/mri_synthstrip /opt/enhanced-siena/runner.py /opt/enhanced-siena/pipe/SIENA-SS \
    && mkdir -p /work /output \
    && chmod 1777 /work /output \
    && /usr/local/bin/python /opt/enhanced-siena/runner.py --help >/dev/null \
    && LD_LIBRARY_PATH=/opt/fsl/lib /opt/fsl/bin/fslmaths 2>&1 | head -2
USER 65534:65534
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/python", "/opt/enhanced-siena/runner.py"]

FROM python:3.10.18-slim-trixie@sha256:594ef156eb80e7992517eadae6c4561f4618b9c325212de8340092c240561c99 AS cuda-runtime
COPY containers/common/cuda-constraints.txt /build/constraints.txt
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-compile --only-binary=:all: \
    --target /cuda --constraint /build/constraints.txt \
    'https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl' \
    && rm -rf /cuda/torch/include /cuda/torch/share/cmake

FROM cpu AS cuda
USER root
COPY --link --from=cuda-runtime /cuda /opt/enhanced-siena/cuda
COPY --chmod=755 containers/common/cuda_launch.py /opt/enhanced-siena/cuda_launch.py
ENV ENHANCED_SIENA_IMAGE_HAS_CUDA=1 \
    ENHANCED_SIENA_GPU=0 \
    ENHANCED_SIENA_CUDA_FRAMEWORKS=torch
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/python", "/opt/enhanced-siena/cuda_launch.py"]
