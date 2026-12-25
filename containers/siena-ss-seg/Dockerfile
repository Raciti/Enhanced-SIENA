# syntax=docker/dockerfile:1
# Enhanced-SIENA: SIENA-SS-SEG (SynthStrip + SynthSeg v2 --robust)
# Paper's lowest scan-order residual configuration (IEEE JBHI).
# Requires running `python3 containers/prepare.py --target siena-ss-seg` prior to build.
#
# Build targets:
#   --target cpu   (default, PyTorch CPU + TensorFlow CPU image)
#   --target cuda  (adds PyTorch cu128 + TensorFlow CUDA overlay for GPU execution)

FROM mambaorg/micromamba:2.3.3@sha256:800e7ade3ffe29c9a9ac2026163131495f8197c3852e572c5835beb4e8a33cd6 AS fsl-build
USER root
ARG TARGETARCH
COPY containers/common/linux-64.lock /tmp/linux-64.lock
COPY containers/common/extract_fsl.py /build/extract_fsl.py
RUN test "$TARGETARCH" = amd64 \
    && micromamba create --yes --no-rc --prefix /opt/fsl --file /tmp/linux-64.lock \
    && /opt/fsl/bin/python /build/extract_fsl.py

FROM fsl-build AS siena-diff-build
USER root
RUN apt-get update && apt-get install --yes --no-install-recommends g++ libboost-dev && rm -rf /var/lib/apt/lists/*
COPY code/pipe_scripts/siena_diff_x_siena_diff.cc /build/siena_diff_x_siena_diff.cc
COPY containers/common/build_siena_diff.py /build/build_siena_diff.py
RUN /opt/fsl/bin/python /build/build_siena_diff.py

FROM python:3.10.18-slim-trixie@sha256:594ef156eb80e7992517eadae6c4561f4618b9c325212de8340092c240561c99 AS tf-build
ENV PYTHONUSERBASE=/freesurfer/env PYTHONDONTWRITEBYTECODE=1
COPY containers/common/requirements.lock /build/requirements.lock
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --user --no-cache-dir --only-binary=:all: --require-hashes -r /build/requirements.lock

FROM freesurfer/synthstrip:1.8@sha256:ebbc177221194371f16362513ace68312a22922bb581bdfa618ac7ff9c1d2c06 AS cpu
USER root
RUN rm -f /freesurfer/models/synthstrip.nocsf.1.pt \
    && find /freesurfer -type d -name __pycache__ -prune -exec rm -rf '{}' +
COPY --from=tf-build /freesurfer/env /freesurfer/env
COPY --from=fsl-build /opt/fsl-min /opt/fsl
COPY --from=siena-diff-build /opt/enhanced-siena/bin /opt/enhanced-siena/bin
COPY .cache/enhanced-siena-assets/freesurfer/mri_synthseg /freesurfer/bin/mri_synthseg.original
COPY .cache/enhanced-siena-assets/freesurfer/FreeSurferColorLUT.txt /freesurfer/FreeSurferColorLUT.txt
COPY .cache/enhanced-siena-assets/models/*_2.0.npy .cache/enhanced-siena-assets/models/synthseg_parcellation*.npy .cache/enhanced-siena-assets/models/synthseg_robust_2.0.h5 /freesurfer/models/
COPY containers/common/mri_synthstrip /freesurfer/bin/mri_synthstrip
COPY containers/common/mri_synthseg /freesurfer/bin/mri_synthseg
COPY containers/common/runner.py /opt/enhanced-siena/runner.py
COPY pipe/SIENA-SS-SEG /opt/enhanced-siena/pipe/SIENA-SS-SEG
COPY code/pipe_scripts/findskull.py code/pipe_scripts/siena_cal_sienadiff code/pipe_scripts/synthseg.py /opt/enhanced-siena/code/pipe_scripts/
ENV PYTHONUSERBASE=/freesurfer/env \
    FREESURFER_HOME=/freesurfer \
    FSLDIR=/opt/fsl \
    FSLOUTPUTTYPE=NIFTI_GZ \
    FSLMULTIFILEQUIT=TRUE \
    PYTHONPATH=/opt/fsl/python \
    PATH=/opt/fsl/bin:/freesurfer/bin:/usr/local/bin:/freesurfer:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    LC_ALL=C \
    PYTHONDONTWRITEBYTECODE=1 \
    ENHANCED_SIENA_VARIANT=siena-ss-seg \
    ENHANCED_SIENA_ROOT=/opt/enhanced-siena \
    ENHANCED_SIENA_DIFF_BIN=/opt/enhanced-siena/bin/siena_diff \
    ENHANCED_SIENA_PYTHON=/usr/local/bin/python \
    ENHANCED_SIENA_IMAGE_HAS_CUDA=0 \
    CUDA_VISIBLE_DEVICES=-1 \
    TF_NUM_INTEROP_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TF_CPP_MIN_LOG_LEVEL=2
RUN chmod 755 /freesurfer/bin/mri_synthstrip /freesurfer/bin/mri_synthseg /opt/enhanced-siena/runner.py /opt/enhanced-siena/pipe/SIENA-SS-SEG /opt/enhanced-siena/code/pipe_scripts/siena_cal_sienadiff /opt/enhanced-siena/code/pipe_scripts/synthseg.py \
    && mkdir -p /work /output \
    && chmod 1777 /work /output \
    && /usr/local/bin/python -c 'import torch, tensorflow, surfa, nibabel; print("torch", torch.__version__, "TF", tensorflow.__version__)' \
    && /usr/local/bin/python /opt/enhanced-siena/runner.py --help >/dev/null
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
    'tensorflow[and-cuda]==2.20.0' 'tf-keras==2.20.1' \
    && rm -rf /cuda/torch/include /cuda/torch/share/cmake

FROM cpu AS cuda
USER root
COPY --link --from=cuda-runtime /cuda /opt/enhanced-siena/cuda
COPY --chmod=755 containers/common/cuda_launch.py /opt/enhanced-siena/cuda_launch.py
ENV ENHANCED_SIENA_IMAGE_HAS_CUDA=1 \
    ENHANCED_SIENA_GPU=0 \
    ENHANCED_SIENA_CUDA_FRAMEWORKS=both
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/python", "/opt/enhanced-siena/cuda_launch.py"]
