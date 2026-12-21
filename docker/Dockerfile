# syntax=docker/dockerfile:1.7

# CUDA 12.6 keeps compatibility with a wider range of NVIDIA GPUs than the
# CUDA 13 images while still using the current stable PyTorch release.
ARG PYTORCH_IMAGE=pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime@sha256:6acf597eeb8e376a96580dde4952f37cc017fef732bb40bfc73f28f25e3f64b4
FROM ${PYTORCH_IMAGE} AS base

ARG PYTORCH_IMAGE
ARG DEBIAN_FRONTEND=noninteractive
ARG PYTC_UID=1000
ARG PYTC_GID=1000
ARG MEDNEXT_REF=ddf7398815d9aa39904e732b8d6fa18b160c9df7
ARG WATERZ_REF=3841cf5adf8b03e81b6f566c439eeee479fdbf27
ARG ABISS_REF=f6881cdab1ef5a40a0ce4f81faaaae97caf51dd1

LABEL org.opencontainers.image.title="PyTorch Connectomics" \
      org.opencontainers.image.description="GPU training environment for PyTorch Connectomics" \
      org.opencontainers.image.source="https://github.com/PytorchConnectomics/pytorch_connectomics" \
      org.opencontainers.image.base.name="${PYTORCH_IMAGE}"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HOME=/home/pytc \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    TRITON_CACHE_DIR=/tmp/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor

WORKDIR /workspace

# Match the common first-user UID/GID on Linux GPU VMs. Recent PyTorch images
# already contain an Ubuntu user with UID/GID 1000, so reuse an existing numeric
# identity and only create the account or group when the requested IDs are free.
RUN if ! getent group "${PYTC_GID}" >/dev/null; then \
        groupadd --gid "${PYTC_GID}" pytc; \
    fi \
    && if ! getent passwd "${PYTC_UID}" >/dev/null; then \
        useradd \
            --create-home \
            --gid "${PYTC_GID}" \
            --shell /bin/bash \
            --uid "${PYTC_UID}" \
            pytc; \
    fi \
    && mkdir -p /data /outputs /workspace/outputs /home/pytc \
    && chown -R "${PYTC_UID}:${PYTC_GID}" \
        /data /outputs /workspace/outputs /home/pytc

# A reusable dependencies-only image for source-mounted GPU jobs. Keep the
# dependency layer independent of tutorial, checkpoint and source changes.
FROM base AS mednext-source
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ca-certificates git libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN git init /opt/mednext \
    && git -C /opt/mednext fetch --depth 1 https://github.com/PytorchConnectomics/MedNeXt.git "${MEDNEXT_REF}" \
    && git -C /opt/mednext checkout --detach FETCH_HEAD \
    && test "$(git -C /opt/mednext rev-parse HEAD)" = "${MEDNEXT_REF}"

# Only strip source, build tools, documentation and caches. CUDA libraries,
# headers, bitcode and compiled bindings remain available to Inductor/Triton.
FROM base AS base-prune
COPY <<'PY' /opt/pytc/clean.py
import importlib.util
import os
from pathlib import Path
import shutil
import site
import sys
import sysconfig

roots = {Path(p).resolve() for p in site.getsitepackages()}
roots.update(Path(sysconfig.get_path(p)).resolve() for p in ("purelib", "platlib"))
base = "--base" in sys.argv
archives = {"libcupti_static.a", "libnvperf_host_static.a"}
for root in roots:
    if base:
        for tool in ("cmake", "jedi"):
            assert importlib.util.find_spec(tool) is None and not (root / tool).exists()
        for path in (root / "cuda").rglob("*"):
            if path.suffix in {".cpp", ".pyx", ".pxd"}:
                path.unlink()
        for archive in archives:
            (root / "triton/backends/nvidia/lib/cupti" / archive).unlink(missing_ok=True)
    for parent, dirs, files in os.walk(root):
        path = Path(parent)
        protected = path.relative_to(root).parts[:2] in {
            ("torch", "testing"), ("torch", "include"), ("numpy", "testing")
        }
        for name in dirs.copy():
            if name == "__pycache__" or (not protected and name in {"tests", "test", "docs", "doc"}):
                child = path / name
                if not child.is_symlink():
                    shutil.rmtree(child)
                dirs.remove(name)
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                (path / name).unlink()
        assert not archives.intersection(files)
    assert not any((root / "cuda").rglob("*.cpp"))
    assert not any(root.rglob("__pycache__"))
PY
RUN python -m pip uninstall -y cmake ipython jedi \
    && rm -rf /usr/share/doc/* /usr/share/man/* \
    && find /usr/lib/python3* -type d -name __pycache__ -prune -exec rm -rf {} + \
    && find /usr/lib/python3* -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete \
    && python /opt/pytc/clean.py --base \
    && python -c "import torch, triton, cuda.bindings.driver; assert torch.distributed.is_nccl_available()" \
    && python -m pip check

# Flatten the pinned upstream filesystem, restoring its image configuration.
FROM scratch AS base-slim
COPY --from=base-prune / /
ARG PYTORCH_IMAGE
ARG PYTC_UID=1000
ARG PYTC_GID=1000
LABEL com.nvidia.volumes.needed="nvidia_driver" \
      org.opencontainers.image.version="24.04" \
      org.opencontainers.image.title="PyTorch Connectomics" \
      org.opencontainers.image.description="GPU training environment for PyTorch Connectomics" \
      org.opencontainers.image.source="https://github.com/PytorchConnectomics/pytorch_connectomics" \
      org.opencontainers.image.base.name="${PYTORCH_IMAGE}"
ENV PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    PYTORCH_VERSION=2.13.0 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HOME=/home/pytc \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    TRITON_CACHE_DIR=/tmp/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
WORKDIR /workspace
COPY <<'PY' /opt/pytc/check_worker.py
from importlib.util import find_spec
import sys
import torch
from torch._inductor import cpp_builder

print("inductor cxx:", cpp_builder.get_cpp_compiler())
assert torch.distributed.is_nccl_available()
excluded = "monai cv2 skimage scipy matplotlib nibabel mahotas kimimaro crackle fastmorph waterz cmake jedi".split()
if sys.argv[1] == "infer":
    excluded.append("tensorboard")
for name in excluded:
    assert find_spec(name) is None, name
PY

FROM base-slim AS gpu-infer
# g++ provides the C++ compiler required by TorchInductor (model.compile=true).
RUN apt-get update \
    && apt-get install --yes --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
COPY --from=mednext-source /opt/mednext/nnunet_mednext /opt/mednext/nnunet_mednext
COPY --from=mednext-source /opt/mednext/LICENSE /opt/mednext/LICENSE
ENV PYTHONPATH=/workspace:/opt/mednext
COPY pyproject.toml /opt/pytc/pyproject.toml
COPY scripts/install_gpu.py /opt/pytc/scripts/install_gpu.py
RUN python /opt/pytc/scripts/install_gpu.py --profile infer --mednext-from-source \
    && python -m pip check \
    && python /opt/pytc/clean.py
COPY connectomics /workspace/connectomics
COPY scripts/main.py scripts/check_install.py /workspace/scripts/
COPY tutorials /workspace/tutorials
USER ${PYTC_UID}:${PYTC_GID}
RUN python scripts/check_install.py --profile infer --no-gpu-run \
    && python /opt/pytc/check_worker.py infer
CMD ["python", "scripts/main.py", "--help"]

# Minimal self-contained GPU training image: adds tensorboard on top of
# gpu-infer so training and inference share almost all registry layers.
FROM gpu-infer AS gpu-train
USER root
RUN python /opt/pytc/scripts/install_gpu.py --profile train --mednext-from-source \
    && python -m pip check \
    && python /opt/pytc/clean.py
USER ${PYTC_UID}:${PYTC_GID}
RUN python scripts/check_install.py --profile train --no-gpu-run \
    && python /opt/pytc/check_worker.py train
CMD ["python", "scripts/main.py", "--help"]

# Backwards-compatible alias for source-mounted GPU jobs.
FROM gpu-train AS gpu-runtime

# Minimal CPU-only ABISS decoder (no PyTorch, CUDA, MONAI, or Lightning).
FROM ubuntu:24.04 AS bench-source
ARG BENCH_REF=135be7d4eed1aa3dc720098ea5e8b96d4ea71441
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && git init /opt/bench \
    && git -C /opt/bench fetch --depth 1 https://github.com/PytorchConnectomics/pytc-bench.git "${BENCH_REF}" \
    && git -C /opt/bench archive "${BENCH_REF}" | tar -x -C /opt/bench

FROM bench-source AS decoder-deps
RUN apt-get install -y --no-install-recommends python3-venv python3-h5py python3-yaml python3-scipy \
    && python3 -m venv --system-site-packages /opt/decoder \
    && /opt/decoder/bin/python -m pip install --no-cache-dir "omegaconf>=2.1" /opt/bench \
    && /opt/decoder/bin/python -m pip check

FROM ubuntu:24.04 AS abiss-build
ARG DEBIAN_FRONTEND=noninteractive
ARG ABISS_REF=f6881cdab1ef5a40a0ce4f81faaaae97caf51dd1
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential ca-certificates git cmake \
        libboost-iostreams-dev libboost-system-dev libtbb-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git init /opt/abiss \
    && git -C /opt/abiss remote add origin https://github.com/PytorchConnectomics/ABISS.git \
    && git -C /opt/abiss fetch --depth 1 origin "${ABISS_REF}" \
    && git -C /opt/abiss checkout --detach FETCH_HEAD \
    && test "$(git -C /opt/abiss rev-parse HEAD)" = "${ABISS_REF}" \
    && cmake -S /opt/abiss -B /opt/abiss/build \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DABISS_ARCH=x86-64 -DABISS_ALLOCATOR=system \
        -DCMAKE_DISABLE_FIND_PACKAGE_absl=TRUE \
    && cmake --build /opt/abiss/build --target ws ws64 --parallel 4 \
    && test -x /opt/abiss/build/ws \
    && install -D /opt/abiss/build/ws64 /opt/abiss/build64/ws64

FROM ubuntu:24.04 AS cpu-decode
ARG DEBIAN_FRONTEND=noninteractive
ARG ABISS_REF=f6881cdab1ef5a40a0ce4f81faaaae97caf51dd1
LABEL org.opencontainers.image.source="https://github.com/PytorchConnectomics/pytorch_connectomics" \
      org.opencontainers.image.title="PyTorch Connectomics CPU Decoder" \
      org.opencontainers.image.description="Minimal CPU-only ABISS watershed decoder for PyTorch Connectomics" \
      org.pytorchconnectomics.abiss.revision="${ABISS_REF}"
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace \
    XDG_CACHE_HOME=/tmp/.cache
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        libboost-iostreams1.83.0 libtbb12 libgomp1 python3-h5py python3-imageio python3-scipy python3-yaml ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data /outputs /workspace \
    && chown -R 1000:1000 /data /outputs
COPY --from=abiss-build /opt/abiss/build/ws /opt/abiss/build/ws
COPY --from=abiss-build /opt/abiss/build64/ws64 /opt/abiss/build64/ws64
WORKDIR /workspace
COPY --from=decoder-deps /opt/decoder /opt/decoder
ENV PATH="/opt/decoder/bin:${PATH}"
COPY connectomics /workspace/connectomics
USER 1000:1000
RUN python3 -m connectomics.decoding.abiss_runner --help >/dev/null \
    && python3 -c "import connectomics.decoding, connectomics.evaluation, connectomics.metrics.nerl, connectomics.metrics.segmentation_numpy" \
    && ! ldd /opt/abiss/build/ws | grep 'not found' \
    && ! ldd /opt/abiss/build64/ws64 | grep 'not found'
ENTRYPOINT ["python3", "-m", "connectomics.decoding.abiss_runner", "--ws-binary", "/opt/abiss/build/ws"]

FROM base AS full
# build-essential covers packages that do not publish a wheel for every
# supported Python version. The shared libraries are required by OpenCV and
# OpenMP-backed scientific packages at runtime.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        libboost-dev \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=bench-source /opt/bench /opt/bench
COPY . /workspace

# The base image already provides a CUDA-enabled torch/torchvision pair.
# Public tutorials use the external MedNeXt and waterz packages. Pin
# both because the project metadata intentionally leaves them as optional
# manual installations.
# Installing the project normally leaves the compatible torch pair in place
# while resolving the remaining runtime dependencies from pyproject.toml.
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install \
        "witty[cython]==0.3.1" \
        "git+https://github.com/PytorchConnectomics/MedNeXt.git@${MEDNEXT_REF}" \
        "git+https://github.com/PytorchConnectomics/waterz.git@${WATERZ_REF}" \
    && python -m pip install /opt/bench . \
    && python -m pip check

USER ${PYTC_UID}:${PYTC_GID}

RUN python scripts/check_install.py --no-gpu-run \
    && python -c "from torch._inductor import cpp_builder; print('inductor cxx:', cpp_builder.get_cpp_compiler())"

# Keep the image useful for arbitrary scripts while making a bare run
# self-documenting.
CMD ["python", "scripts/main.py", "--help"]
