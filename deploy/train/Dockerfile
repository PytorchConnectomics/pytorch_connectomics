# syntax=docker/dockerfile:1
ARG PYTORCH_IMAGE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44

FROM ${PYTORCH_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
    HOME=/tmp XDG_CACHE_HOME=/tmp/.cache PYTHONPATH=/worker
WORKDIR /worker
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-compile --no-cache-dir \
        PyYAML==6.0.3 h5py==3.16.0 tifffile==2026.3.3 \
    && python -m pip check
COPY connectomics connectomics
COPY train.py affinity.yaml ./
USER 1000:1000
RUN python train.py --help >/dev/null
ENTRYPOINT ["python", "/worker/train.py"]
