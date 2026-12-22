# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /worker
RUN python -m pip install --no-compile numpy==2.2.6 h5py==3.14.0
ARG VOLUME_IO=0
RUN if [ "$VOLUME_IO" = 1 ]; then python -m pip install --no-compile tifffile==2026.3.3 zarr==3.1.6; fi

FROM base AS cuda
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib
RUN python -m pip install --no-compile 'onnxruntime-gpu[cuda,cudnn]==1.32.0' nvidia-cublas~=13.0 \
    && python -m pip check
COPY infer.py volumes.py ./
USER 1000:1000
RUN python infer.py --help >/dev/null
ENTRYPOINT ["python", "/worker/infer.py", "--provider", "cuda"]

FROM base AS cpu
RUN python -m pip install --no-compile onnxruntime==1.32.0 && python -m pip check
COPY infer.py volumes.py ./
USER 1000:1000
RUN python infer.py --help >/dev/null
ENTRYPOINT ["python", "/worker/infer.py"]
