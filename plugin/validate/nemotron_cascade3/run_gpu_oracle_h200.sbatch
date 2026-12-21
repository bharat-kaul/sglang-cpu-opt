#!/bin/bash
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --job-name=nem3_gpu_oracle
#SBATCH --output=/scratch/bkaul/nem3_gpu_oracle_%j.log
set -euo pipefail

RUNTIME="/tmp/nem3_gpu_rt_${SLURM_JOB_ID}"
mkdir -p "$RUNTIME/cdi" "$RUNTIME/run" "$RUNTIME/tmp"
trap 'rm -rf "$RUNTIME"' EXIT
export XDG_RUNTIME_DIR="$RUNTIME/run" TMPDIR="$RUNTIME/tmp"
chmod 700 "$XDG_RUNTIME_DIR"

nvidia-ctk cdi generate --format=yaml --output="$RUNTIME/cdi/nvidia.yaml"
IFS=',' read -r -a ALLOCATED <<< "${CUDA_VISIBLE_DEVICES:?No allocated GPUs}"
test "${#ALLOCATED[@]}" = 1
UUID=$(nvidia-smi --id="${ALLOCATED[0]}" --query-gpu=uuid --format=csv,noheader)
test -n "$UUID"

podman --root /scratch/bkaul/podman/root --runroot /scratch/bkaul/podman/runroot \
  --cdi-spec-dir "$RUNTIME/cdi" --events-backend=file --cgroup-manager=cgroupfs \
  run --rm --device "nvidia.com/gpu=$UUID" --ipc=host \
  -v /scratch:/scratch \
  -v /data/nfs_home/bkaul/nemotron-cascade3-pilot:/workspace \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e SLURM_JOB_ID="$SLURM_JOB_ID" \
  docker.io/lmsysorg/sglang:v0.5.20-cu130 \
  python -u /workspace/plugin/validate/nemotron_cascade3/gpu_oracle_capture.py \
    --model /scratch/bkaul/models/Nemotron-Labs-Cascade-3-30B-A3B \
    --out-dir /workspace/plugin/validate/nemotron_cascade3/results \
    --tp 1 --max-new-tokens 64
