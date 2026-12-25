# syntax=docker/dockerfile:1
# Enhanced-SIENA: SIENA Vanilla (BET2 + FAST), SIENA-f1 (-B -f 0.1), SIENA-f3 (-B -f 0.3)
#
# Build targets:
#   --target siena-vanilla  (default BET2 + FAST; also accepts runtime --bet-opts)
#   --target siena-f1       (Popescu et al. BET2 -B -f 0.1 + FAST)
#   --target siena-f3       (Popescu et al. BET2 -B -f 0.3 + FAST)

FROM mambaorg/micromamba:2.3.3@sha256:800e7ade3ffe29c9a9ac2026163131495f8197c3852e572c5835beb4e8a33cd6 AS fsl-builder
USER root
ARG TARGETARCH
COPY containers/common/linux-64.lock /tmp/linux-64.lock
RUN test "$TARGETARCH" = amd64 \
    && micromamba create --yes --no-rc --prefix /opt/fsl --file /tmp/linux-64.lock \
    && micromamba clean --all --yes \
    && find /opt/fsl -type d -name __pycache__ -prune -exec rm -rf '{}' + \
    && find /opt/fsl -type f -name '*.a' -delete

FROM debian:bookworm-slim@sha256:734a72b3d6142a71993b4bc580ca01d8ca687f77a2c422d96a961d3376b179bc AS base
COPY --from=fsl-builder /opt/fsl /opt/fsl
COPY containers/common/linux-64.lock /opt/enhanced-siena/linux-64.lock
COPY containers/common/runner.py /opt/enhanced-siena/runner.py
COPY pipe/SIENA_VANILLA pipe/SIENA-f1 pipe/SIENA-f3 /opt/enhanced-siena/pipe/
ENV FSLDIR=/opt/fsl \
    PATH=/opt/fsl/bin:$PATH \
    FSLOUTPUTTYPE=NIFTI_GZ \
    FSLMULTIFILEQUIT=TRUE \
    LC_ALL=C \
    PYTHONDONTWRITEBYTECODE=1 \
    ENHANCED_SIENA_ROOT=/opt/enhanced-siena \
    ENHANCED_SIENA_PYTHON=/opt/fsl/bin/python \
    ENHANCED_SIENA_IMAGE_HAS_CUDA=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
RUN chmod 755 /opt/enhanced-siena/runner.py /opt/enhanced-siena/pipe/* \
    && mkdir /work /output \
    && chmod 1777 /work /output \
    && /opt/fsl/bin/python /opt/enhanced-siena/runner.py --help >/dev/null \
    && command -v dc >/dev/null \
    && test -x /opt/fsl/bin/bet \
    && test -x /opt/fsl/bin/fast \
    && test -x /opt/fsl/bin/flirt
USER 65534:65534
WORKDIR /work
ENTRYPOINT ["/opt/fsl/bin/python", "/opt/enhanced-siena/runner.py"]

FROM base AS siena-vanilla
ENV ENHANCED_SIENA_VARIANT=siena-vanilla

FROM base AS siena-f1
ENV ENHANCED_SIENA_VARIANT=siena-f1

FROM base AS siena-f3
ENV ENHANCED_SIENA_VARIANT=siena-f3
