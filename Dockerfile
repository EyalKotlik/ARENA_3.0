# syntax=docker/dockerfile:1
# ARENA environment for RunPod. Python 3.13, CUDA 13 (needs NVIDIA driver >= 580 on the host).
# PyTorch ships its own CUDA libraries as pip packages, so the base image has none.
FROM ubuntu:24.04

# The ARENA version this image is built for. arena-session checks out the same commit,
# so course code and installed packages can't drift apart. To update: change this and re-lock.
ARG ARENA_COMMIT=2c029cae3f522696f36a7ab478809c835bdb7452
ARG PYTHON_VERSION=3.13

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa

# build-essential: torch.compile (Triton) and flashrl's nvcc need a C/C++ compiler at runtime.
# libosmesa6: headless MuJoCo rendering (ARENA 2.3).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates openssh-server build-essential \
        libosmesa6 libgl1 libglib2.0-0t64 ffmpeg tmux htop nano \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN uv venv --python ${PYTHON_VERSION} --seed /opt/venv

WORKDIR /opt/arena-image
# The * makes the lock file optional, so the first build works without one.
COPY start.sh requirements.lock* ./

# No requirements.lock: resolve ARENA's own requirements.txt, then freeze the result.
# With requirements.lock: install exactly those versions.
RUN --mount=type=cache,target=/root/.cache/uv \
    echo "${ARENA_COMMIT}" > arena_commit.txt \
    && curl -fsSL -o requirements.txt \
        "https://raw.githubusercontent.com/ARENA-education/ARENA_materials/${ARENA_COMMIT}/requirements.txt" \
    && if [ -s requirements.lock ]; then \
        uv pip install --no-deps -r requirements.lock ; \
    else \
        uv pip install -r requirements.txt \
        && uv pip freeze > requirements.lock ; \
    fi \
    && uv pip check

COPY arena-session.sh smoke_test.py ./
RUN chmod +x start.sh arena-session.sh smoke_test.py \
    && ln -s /opt/arena-image/arena-session.sh /usr/local/bin/arena-session \
    && ln -s /opt/arena-image/smoke_test.py /usr/local/bin/smoke-test \
    && printf '%s\n' \
        'export VIRTUAL_ENV=/opt/venv' \
        'export PATH=/opt/venv/bin:$PATH' \
        'export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa' \
        > /etc/profile.d/10-arena.sh

WORKDIR /root
EXPOSE 22
CMD ["/opt/arena-image/start.sh"]
