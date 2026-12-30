# Simulation image: LIBERO-plus, LIBERO and the asset archive at fixed revisions, with mujoco, robosuite, numpy and every
# other Python package at the versions of docker/requirements.txt (torch, pip, setuptools and wheel: at those named below). Build from the repository root:
#   docker build -f docker/Dockerfile -t libero-generator-sim .
FROM nvidia/cuda:13.0.3-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV MUJOCO_GL=egl
ENV PYTHONUNBUFFERED=1
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-venv python3-pip python3.10-dev \
    libosmesa6 libosmesa6-dev libgl1 libglfw3 libglew-dev libegl1 \
    libsm6 libxext6 libxrender-dev libglib2.0-0 libmagickwand-dev \
    build-essential cmake git wget curl zip unzip ca-certificates rsync \
    && rm -rf /var/lib/apt/lists/*

ARG LIBERO_PLUS_REF=4976dc30028e805ff8094b55501d532c48fec182
ARG LIBERO_REF=8f1084e3132a39270c3a13ebe37270a43ece2a01
ARG ASSETS_REV=dd2bd61b7d9a6fef1abc52d606e983b41886a149

WORKDIR /workspace
# Python packages. torch comes from the CPU wheel index: the simulation does not use it on a GPU.
COPY docker/requirements.txt /workspace/requirements.txt
RUN set -eux; \
    python3.10 -m venv /workspace/venv; \
    /workspace/venv/bin/pip install -q --no-cache-dir --upgrade "pip==26.3.1" "setuptools==81.0.0" "wheel==0.48.0"; \
    /workspace/venv/bin/pip install -q --no-cache-dir --timeout 120 --retries 10 "torch==2.11.0" \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple; \
    /workspace/venv/bin/pip install -q --no-cache-dir --timeout 120 --retries 10 -r /workspace/requirements.txt; \
    /workspace/venv/bin/python -c "import numpy, mujoco, robosuite; assert (numpy.__version__, mujoco.__version__, robosuite.__version__) == ('1.26.4', '3.7.0', '1.4.0')"

# The benchmark. LIBERO-plus is imported from its checkout (the package file libero/__init__.py is missing in it, and
# its two loaders of the initial states need weights_only=False with this torch); LIBERO supplies the base assets.
RUN set -eux; \
    clone_pinned() { git init -q "$1"; git -C "$1" remote add origin "$2"; git -C "$1" fetch -q --depth 1 origin "$3"; git -C "$1" checkout -q FETCH_HEAD; }; \
    clone_pinned /workspace/LIBERO-plus https://github.com/sylvestf/LIBERO-plus "$LIBERO_PLUS_REF"; \
    clone_pinned /workspace/LIBERO https://github.com/Lifelong-Robot-Learning/LIBERO "$LIBERO_REF"; \
    touch /workspace/LIBERO-plus/libero/__init__.py /workspace/LIBERO-plus/libero/libero/__init__.py; \
    sed -i 's/torch.load(init_states_path)/torch.load(init_states_path, weights_only=False)/' /workspace/LIBERO-plus/libero/libero/benchmark/__init__.py; \
    test "$(grep -c "weights_only=False" /workspace/LIBERO-plus/libero/libero/benchmark/__init__.py)" -eq 2

# The task assets of LIBERO-plus (an archive on the Hugging Face Hub, about 6 GB). The archive holds them under a long
# directory path: wherever they are, they are moved to libero/libero/assets.
RUN set -eux; \
    L=/workspace/LIBERO-plus/libero/libero; \
    /workspace/venv/bin/python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Sylvest/LIBERO-plus', 'assets.zip', repo_type='dataset', revision='${ASSETS_REV}', local_dir='/tmp/assets')"; \
    mkdir /tmp/unpacked; unzip -q /tmp/assets/assets.zip -d /tmp/unpacked; \
    A="$(find /tmp/unpacked -type d -name assets | head -1)"; test -n "$A"; \
    rm -rf "$L/assets"; mv "$A" "$L/assets"; \
    test -e "$L/assets/scenes/libero_floor_base_style.xml"; test "$(ls "$L/assets/textures" | wc -l)" -ge 100; \
    rm -rf /tmp/assets /tmp/unpacked /root/.cache/huggingface

# LIBERO reads its paths from $LIBERO_CONFIG_PATH/config.yaml (default ~/.libero). Containers run as the calling user with
# another HOME, so the file is kept at a fixed, world-readable place.
RUN mkdir -p /workspace/libero_config && printf '%s\n' \
      "benchmark_root: /workspace/LIBERO-plus/libero/libero" \
      "bddl_files: /workspace/LIBERO-plus/libero/libero/bddl_files" \
      "init_states: /workspace/LIBERO-plus/libero/libero/init_files" \
      "datasets: /workspace/LIBERO-plus/libero/libero/datasets" \
      "assets: /workspace/LIBERO/libero/libero/assets" > /workspace/libero_config/config.yaml && chmod -R a+rX /workspace/libero_config
ENV LIBERO_CONFIG_PATH=/workspace/libero_config

ENV PATH="/workspace/venv/bin:${PATH}"
ENV PYTHONPATH="/workspace/LIBERO-plus"
ENV LIBERO_ROOT="/workspace/LIBERO-plus"

# glvnd needs the NVIDIA EGL ICD entry to pick the GPU driver injected by the container toolkit; without it MUJOCO_GL=egl
# falls back to Mesa llvmpipe (software rendering).
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
CMD ["bash"]
