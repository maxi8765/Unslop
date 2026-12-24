# Unslop

Paste a LinkedIn post and have it rewritten by one of two research models from the study *Human slop, reverse weighting and innovation in large language models* (experiment code: [maxi8765/Slop](https://github.com/maxi8765/Slop)).

- LinkedIn removed: Qwen2.5-7B-Instruct with the LinkedIn LoRA adapter subtracted (lora_B negated, so W = W0 - BA).
- LinkedIn added: the same adapter added (W = W0 + BA).

The adapter is rank 16 on q_proj and v_proj in all 28 layers, trained on public LinkedIn influencer posts as raw text. Subtracting it raised WikiText-103 perplexity from 9.78 to 24.46 in the study, so rewrites from the "removed" model can be odd.

## Layout

- `index.html`: the page, served by GitHub Pages.
- `worker/worker.js`: Cloudflare Worker that holds the Runpod key and forwards requests.
- `adapters/`: the two PEFT adapters, served by vLLM on a Runpod serverless endpoint (`ENABLE_LORA=true`, `LORA_MODULES` pointing at these folders).
