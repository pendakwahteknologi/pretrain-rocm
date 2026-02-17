#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE="${ROCM_PYTORCH_IMAGE:-rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.9.1}"
USER_NAME="${SUDO_USER:-$USER}"

log() { echo "[INFO] $*"; }
warn() { echo "[WARN] $*"; }
err() { echo "[ERROR] $*" >&2; }

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    err "Missing command: $1"
    exit 1
  fi
}

check_ubuntu_2404() {
  if [[ ! -f /etc/os-release ]]; then
    err "/etc/os-release not found; cannot verify OS."
    exit 1
  fi
  # shellcheck disable=SC1091
  source /etc/os-release
  if [[ "${ID:-}" != "ubuntu" ]]; then
    err "This script supports Ubuntu only. Detected ID=${ID:-unknown}."
    exit 1
  fi
  if [[ "${VERSION_ID:-}" != "24.04" ]]; then
    warn "Designed for Ubuntu 24.04. Detected VERSION_ID=${VERSION_ID:-unknown}."
  fi
}

ensure_sudo() {
  require_cmd sudo
  log "Requesting sudo access..."
  sudo -v
}

install_base_packages() {
  log "Installing base packages..."
  sudo apt-get update
  sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    software-properties-common \
    pciutils
}

install_docker() {
  if command -v docker >/dev/null 2>&1; then
    log "Docker already installed: $(docker --version)"
    return
  fi

  log "Installing Docker Engine from official Docker repository..."
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | \
    sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg

  local arch codename
  arch="$(dpkg --print-architecture)"
  codename="$(. /etc/os-release && echo "$VERSION_CODENAME")"
  echo \
    "deb [arch=${arch} signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu ${codename} stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
}

configure_groups() {
  log "Ensuring user '${USER_NAME}' is in docker/video/render groups..."
  sudo usermod -aG docker "${USER_NAME}" || true
  sudo usermod -aG video "${USER_NAME}" || true
  sudo usermod -aG render "${USER_NAME}" || true
}

check_gpu_stack() {
  log "Checking ROCm-relevant device nodes..."
  if [[ -e /dev/kfd ]]; then
    log "/dev/kfd found."
  else
    warn "/dev/kfd not found. ROCm kernel driver may not be installed/configured."
  fi

  if [[ -d /dev/dri ]]; then
    log "/dev/dri found."
  else
    warn "/dev/dri not found. GPU render device may not be available."
  fi

  if command -v lspci >/dev/null 2>&1; then
    log "Detected display/GPU controllers:"
    lspci | grep -Ei 'vga|display|3d' || true
  fi
}

pull_project_image() {
  log "Pulling project Docker image: ${IMAGE}"
  sudo docker pull "${IMAGE}"
}

run_container_smoke_test() {
  log "Running container smoke test..."
  sudo docker run --rm "${IMAGE}" python3 - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA/ROCm visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
}

print_post_actions() {
  cat <<EOF

[DONE] Phase 0 setup/check completed.

Next actions:
1) Log out and back in (or reboot) so new group memberships take effect.
2) Verify docker access without sudo:
   docker run --rm hello-world
3) Start pre-training:
   cd ${REPO_ROOT}
   ./scripts/phase2_train.py
EOF
}

main() {
  cd "${REPO_ROOT}"
  check_ubuntu_2404
  ensure_sudo
  install_base_packages
  install_docker
  configure_groups
  check_gpu_stack
  pull_project_image
  run_container_smoke_test
  print_post_actions
}

main "$@"
