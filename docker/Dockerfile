# syntax=docker/dockerfile:1.7

# Google Cloud VM images ship NVIDIA driver 580, which matches CUDA 13.0.
# Pass --build-arg PYTORCH_IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
# for older Volta/Pascal drivers.
ARG PYTORCH_IMAGE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44
FROM ${PYTORCH_IMAGE} AS base

ARG PYTORCH_IMAGE
ARG DEBIAN_FRONTEND=noninteractive
ARG PYTC_UID=1000
ARG PYTC_GID=1000
ARG ABISS_REF=4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4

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

COPY <<'PY' /opt/pytc/check_worker.py
from importlib.util import find_spec
import sys
import torch
from torch._inductor import cpp_builder

print("inductor cxx:", cpp_builder.get_cpp_compiler())
assert torch.distributed.is_nccl_available()
excluded = ["monai", "nnunet_mednext", "rsunet", "waterz"]
if sys.argv[1] == "infer":
    excluded += ["tensorboard", "cv2", "skimage", "scipy", "kimimaro", "crackle"]
for name in excluded:
    assert find_spec(name) is None, f"retired/unexpected library present: {name}"
PY

FROM base AS gpu-infer
# g++ provides the C++ compiler required by TorchInductor (model.compile=true).
RUN apt-get update \
    && apt-get install --yes --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONPATH=/workspace
COPY pyproject.toml /opt/pytc/pyproject.toml
COPY scripts/install_gpu.py /opt/pytc/scripts/install_gpu.py
RUN python /opt/pytc/scripts/install_gpu.py --profile infer \
    && python -m pip check
COPY connectomics /workspace/connectomics
COPY scripts/main.py scripts/check_install.py /workspace/scripts/
COPY tutorials /workspace/tutorials
USER ${PYTC_UID}:${PYTC_GID}
RUN python scripts/check_install.py --profile infer --no-gpu-run \
    && python /opt/pytc/check_worker.py infer
CMD ["python", "scripts/main.py", "--help"]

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
ARG ABISS_REF=4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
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
ARG ABISS_REF=4f484fce8698735b5b7ffb0c64cc7b65baa8f3c4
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
RUN python3 - <<'PY'
import subprocess, tempfile, h5py, numpy as np
with tempfile.TemporaryDirectory() as tmp:
    with h5py.File(tmp + "/aff.h5", "w") as f:
        a = np.ones((3, 5, 7, 9), "f4")
        a[0, :, :, 0] = a[1, :, 0, :] = a[2, 0] = 0
        a[0, :, :, 4] = 0  # Break the edges from x=4 back to x=3.
        f["main"] = a
    subprocess.run(["python3", "-m", "connectomics.decoding.abiss_runner", "--ws-binary", "/opt/abiss/build/ws",
                    "--input", tmp + "/aff.h5", "--output", tmp + "/seg.h5", "--seg-dtype", "auto",
                    "--ws-size-threshold", "315", "--ws-dust-threshold", "0",
                    "--ws-merge-function", "max", "--ws-merge-threshold", "0.02"], check=True)
    with h5py.File(tmp + "/seg.h5") as f:
        seg = f["main"][:]
        assert seg.shape == a.shape[1:] and seg.dtype == np.uint32
        left, right = seg[0, 0, 0], seg[0, 0, -1]
        assert left and right and left != right
        assert (seg[:, :, :4] == left).all() and (seg[:, :, 4:] == right).all()
PY
ENTRYPOINT ["python3", "-m", "connectomics.decoding.abiss_runner", "--ws-binary", "/opt/abiss/build/ws"]

FROM abiss-build AS abiss-full
RUN cmake -S /opt/abiss -B /opt/abiss/build-full \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DEXTRACT_SIZE=ON \
        -DABISS_ARCH=x86-64 -DABISS_ALLOCATOR=system \
        -DCMAKE_DISABLE_FIND_PACKAGE_absl=TRUE \
    && cmake --build /opt/abiss/build-full --target ws acme agg --parallel 4 \
    && test -x /opt/abiss/build-full/ws \
    && test -x /opt/abiss/build-full/acme \
    && test -x /opt/abiss/build-full/agg

FROM gpu-infer AS gpu-train
USER root
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        git \
        libboost-iostreams1.83.0 \
        libboost-system1.83.0 \
        libtbb12 \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python /opt/pytc/scripts/install_gpu.py --profile train \
    && python -m pip check
COPY --from=abiss-full /opt/abiss/build-full/ws /opt/abiss/build/ws
COPY --from=abiss-full /opt/abiss/build-full/acme /opt/abiss/build/acme
COPY --from=abiss-full /opt/abiss/build-full/agg /opt/abiss/build/agg
COPY --from=abiss-build /opt/abiss/build64/ws64 /opt/abiss/build64/ws64
COPY scripts /workspace/scripts
USER ${PYTC_UID}:${PYTC_GID}
RUN ! ldd /opt/abiss/build/ws | grep 'not found' \
    && ! ldd /opt/abiss/build/acme | grep 'not found' \
    && ! ldd /opt/abiss/build/agg | grep 'not found' \
    && ! ldd /opt/abiss/build64/ws64 | grep 'not found' \
    && python scripts/check_install.py --profile train --no-gpu-run \
    && python /opt/pytc/check_worker.py train \
    && seq 0 3 | OMP_NUM_THREADS=1 xargs -P 4 -I{} python scripts/check_training_pipelines.py --shard {} 4 \
    && python -m scripts.snemi_axis_preflight
CMD ["python", "scripts/main.py", "--help"]

FROM gpu-train AS gpu-runtime

FROM gpu-train AS full
USER root
COPY . /workspace
RUN python -m pip install --no-deps . \
    && python -m pip install "nd2>=0.7.0" "wandb>=0.13.0" "neuroglancer>=1.0.0" \
    && python -m pip check

USER ${PYTC_UID}:${PYTC_GID}

RUN python scripts/check_install.py --no-gpu-run \
    && python -c "from torch._inductor import cpp_builder; print('inductor cxx:', cpp_builder.get_cpp_compiler())"

CMD ["python", "scripts/main.py", "--help"]
