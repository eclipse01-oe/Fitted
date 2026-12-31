FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    git \
    blender \
    libgl1 \
    libegl1 \
    libgles2 \
    libglvnd0 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd --gid "${USER_GID}" "${USERNAME}" \
    && useradd --uid "${USER_UID}" --gid "${USERNAME}" \
       --create-home --shell /bin/bash "${USERNAME}"

WORKDIR /workspace/backend

COPY backend/requirements.txt ./requirements.txt

RUN python -m pip install --upgrade pip setuptools wheel

RUN python -m pip install \
    --only-binary=:all: \
    --index-url https://pypi.org/simple \
    orjson

RUN python -m pip install \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

RUN python -m pip install -r requirements.txt

COPY backend/models/hmr2 ./models/hmr2

RUN python -m pip install -r models/hmr2/requirements.txt \
    && python -m pip install -e models/hmr2

RUN python -m pip install --no-build-isolation \
    "chumpy @ git+https://github.com/mattloper/chumpy.git@580566eafc9ac68b2614b64d6f7aaa84eebb70da"

ENV PYTHONPATH="/workspace/backend/vendor:${PYTHONPATH}"

RUN mkdir -p /workspace /home/${USERNAME}/.cache \
    && chown -R "${USERNAME}:${USERNAME}" \
       /home/${USERNAME}/.cache /workspace

USER ${USERNAME}

CMD ["sleep", "infinity"]