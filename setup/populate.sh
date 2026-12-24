#!/bin/bash
# Run once on a GPU pod with the "unslop" global volume mounted at /workspace.
# Copies the adapters and the pinned base model onto the volume for the serverless endpoint.
exec > >(tee -a /workspace/populate.log) 2>&1
set -euxo pipefail
rm -rf /tmp/u && git clone --depth 1 https://github.com/maxi8765/Unslop /tmp/u
mkdir -p /workspace/adapters && cp -r /tmp/u/adapters/* /workspace/adapters/
python3 -m pip install -q --break-system-packages huggingface_hub || python3 -m pip install -q huggingface_hub
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B-Instruct", revision="a09a35458c702b33eeacc393d103063234e8bc28",
                  local_dir="/workspace/models/qwen2.5-7b-instruct",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
PY
ls -la /workspace/adapters/* /workspace/models/qwen2.5-7b-instruct
du -sh /workspace/models
touch /workspace/populate-done
sleep infinity
