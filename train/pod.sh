#!/bin/bash
# Runpod start script: retrain the LinkedIn adapter on Mistral 7B and upload it to Workers AI.
# Needs env CF_ACCOUNT_ID and CF_API_TOKEN (set CF_API_TOKEN from a Runpod secret).
mkdir -p /workspace
exec > >(tee -a /workspace/train.log) 2>&1
set -x
if ! command -v jupyter >/dev/null; then pip install -q jupyterlab; fi
nohup jupyter lab --allow-root --no-browser --ip=0.0.0.0 --port=8888 --ServerApp.token="${JUPYTER_PASSWORD:-}" --ServerApp.root_dir=/ >/dev/null 2>&1 &
set -e
cd /root
rm -rf slop unslop
git clone -q -b ldv https://github.com/maxi8765/Slop slop
git clone -q https://github.com/maxi8765/Unslop unslop
python -m pip install -q "transformers==4.57.3" "peft>=0.13" "bitsandbytes==0.48.2" accelerate safetensors tokenizers pyarrow requests
cd /root/slop && python -m slop fetch
cd /root && python unslop/train/train.py --ranks 16,8 && touch /workspace/train-done || touch /workspace/train-failed
cd /workspace && python -m zipfile -c unslop-train.zip unslop-train train.log
sleep infinity
