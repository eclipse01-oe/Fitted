# FITTED Docker and Dev Container files

These files restore the development workflow documented in the previous FITTED setup notes:

```bash
docker compose up --build
docker exec -it fitted_backend bash
python app/test.py
```

The previous notes confirm the Compose workflow and container name `fitted_backend`; they did not preserve the original Dockerfile or `.devcontainer` contents. This is a reconstructed development configuration, not a byte-for-byte recovery.

## Files

Copy these paths into the root of the new FITTED repository:

```text
Dockerfile
docker-compose.yml
.dockerignore
.devcontainer/devcontainer.json
```

## Requirements and assumptions

- Python 3.11, as recommended in the latest FITTED setup README.
- The backend dependencies are declared in `backend/requirements.txt`.
- Chumpy is installed from the previously recorded commit `580566eafc9ac68b2614b64d6f7aaa84eebb70da`.
- The repository is cloned with its HMR2 submodule initialized. The submodule and local model files are bind-mounted from the host; large model files are deliberately not copied into the Docker image.
- This is a CPU-default development setup. No NVIDIA runtime is assumed or enabled. GPU support should be added only after confirming the host's NVIDIA Container Toolkit and the PyTorch build required by the project.
- Port 8000 is forwarded for the FastAPI service, but the container starts as an interactive development environment rather than guessing the application's ASGI import path or automatically launching the server.

The `backend/requirements.txt` file must exist before building. Review it against the actual HMR2 imports and tested local environment; the Dockerfile cannot infer missing dependencies.

## Build and start from the repository root

```bash
docker compose up --build -d
```

Open a shell in the backend container:

```bash
docker compose exec backend bash
```

The historical equivalent is:

```bash
docker exec -it fitted_backend bash
```

The container's working directory is `/workspace/backend`, so the previously documented test command is:

```bash
python app/test.py
```

Stop the container:

```bash
docker compose down
```

The named volume `fitted_model_cache` retains downloaded model/Hugging Face/Torch caches between container rebuilds. `docker compose down -v` would delete that cache volume; do not use `-v` unless you intend to remove it.

## Open in VS Code Dev Containers

1. Open the FITTED repository root in VS Code.
2. Make sure the Docker Engine and the VS Code **Dev Containers** extension are installed.
3. Run **Dev Containers: Reopen in Container** from the Command Palette.
4. VS Code will build the image and attach to the `backend` service.

## Host file permissions

The image creates a `vscode` user with UID/GID 1000 by default. On Linux, if your host account uses different IDs, start VS Code from a terminal where these are exported:

```bash
export LOCAL_UID="$(id -u)"
export LOCAL_GID="$(id -g)"
code .
```

Or use the same exported values before running `docker compose up --build -d`.

## Important notes

- `.dockerignore` affects the Docker **build context** only. It does not delete or hide the ignored model files from the running container because the project is bind-mounted at `/workspace`.
- The HMR2 submodule must be initialized on the host before opening the container:

  ```bash
  git submodule update --init --recursive
  ```

- This configuration does not install Blender itself. The historical notes establish that the FITTED backend ran in Docker and that it generated Blender-compatible OBJ files, but they do not establish that the Blender desktop executable was installed inside this backend container.
- The old notes mention a previous VS Code Dev Containers network issue. This configuration cannot fix host DNS, proxy, firewall, or Docker daemon connectivity problems; it only restores the project-side configuration.
