"""Retrain the study's LinkedIn adapter on Mistral-7B-Instruct-v0.2 so it can run on Cloudflare Workers AI.

Same data and settings as the study (Section 4.4): the 1M-token LinkedIn training sample chosen by
the Slop repository, raw text, 512-token windows, batch 1 with 8-step accumulation, QLoRA NF4 base,
rank r with alpha = r on q_proj and v_proj, AdamW lr 2e-4 constant, no weight decay, clip 1.0, seed 73.
Writes an "added" adapter and a "reversed" adapter (lora_B negated) for each rank.
"""
import argparse, json, math, os, random, sys, zipfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE = "mistralai/Mistral-7B-Instruct-v0.2"
BASE_REV = "f34bdf28eac2f42ef39caa783a0790ca99ba9bc8"


def linkedin_texts(slop_repo, data_dir):
    sys.path.insert(0, str(slop_repo))
    from slop.data import prepare
    _, audit = prepare(Path(data_dir))
    ids = audit["LinkedIn/train"]["ids"]
    with zipfile.ZipFile(Path(data_dir) / "LinkedIn.zip") as z:
        rows = {r["id"]: r["text"] for r in map(json.loads, z.read("train.jsonl").splitlines())}
    return [rows[i] for i in ids], audit["LinkedIn/train"]


def train(texts, rank, out, seed=73):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    stream = []
    for t in texts:
        stream.extend(tok(t, add_special_tokens=False)["input_ids"]); stream.append(tok.eos_token_id)
    stream = torch.tensor(stream, dtype=torch.long)
    width = 512
    wins = [(stream[i:i + width + 1][:-1], stream[i:i + width + 1][1:]) for i in range(0, len(stream) - 1, width)]
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, torch_dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none",
                                             target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    accum, steps = 8, math.ceil(len(wins) / 8)
    model.train(); losses = []
    for s in range(steps):
        chunk = wins[s * accum:(s + 1) * accum]
        total = sum(len(y) for _, y in chunk)
        for x, y in chunk:
            outp = model(input_ids=x.unsqueeze(0).cuda())
            loss = torch.nn.functional.cross_entropy(outp.logits[0].float(), y.cuda(), reduction="sum") / total
            loss.backward(); losses.append(loss.item() * total / len(y))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if s % 20 == 0 or s == steps - 1:
            print(f"rank {rank} step {s + 1}/{steps} loss {sum(losses[-len(chunk):]) / len(chunk):.4f}", flush=True)
    added = Path(out) / f"linkedin-added-r{rank}"
    model.save_pretrained(added, safe_serialization=True)
    cfg = json.loads((added / "adapter_config.json").read_text()); cfg["model_type"] = "mistral"
    (added / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    rev = Path(out) / f"linkedin-reversed-r{rank}"; rev.mkdir(parents=True, exist_ok=True)
    w = load_file(added / "adapter_model.safetensors")
    save_file({k: (-v if "lora_B" in k else v) for k, v in w.items()}, rev / "adapter_model.safetensors")
    (rev / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    info = dict(rank=rank, windows=len(wins), steps=steps, tokens=int(len(stream)), final_loss=losses[-1],
                tensors=len(w), base=BASE, base_revision=BASE_REV)
    (Path(out) / f"train-r{rank}.json").write_text(json.dumps(info, indent=2))
    del model; torch.cuda.empty_cache()
    return info


def upload(folder, name):
    import requests
    acct, token = os.environ["CF_ACCOUNT_ID"], os.environ["CF_API_TOKEN"]
    base = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/finetunes"
    h = {"Authorization": f"Bearer {token}"}
    r = requests.post(base, headers=h, json={"model": "@cf/mistral/mistral-7b-instruct-v0.2-lora", "name": name,
                                             "description": "Unslop: " + name}, timeout=120)
    j = r.json(); print("create", name, r.status_code, j.get("success"), j.get("errors"), flush=True)
    if not j.get("success"): return dict(name=name, ok=False, errors=j.get("errors"))
    fid = j["result"]["id"]
    res = dict(name=name, id=fid, ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        with open(Path(folder) / fn, "rb") as f:
            u = requests.post(f"{base}/{fid}/finetune-assets/", headers=h,
                              files={"file": (fn, f)}, data={"file_name": fn}, timeout=600)
        uj = u.json(); print("upload", name, fn, u.status_code, uj.get("success"), uj.get("errors"), flush=True)
        res["ok"] = res["ok"] and bool(uj.get("success")); res.setdefault("uploads", {})[fn] = uj.get("errors")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slop", default="/root/slop"); ap.add_argument("--data", default="/root/slop/data")
    ap.add_argument("--out", default="/workspace/unslop-train"); ap.add_argument("--ranks", default="16,8")
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    texts, meta = linkedin_texts(a.slop, a.data)
    print("LinkedIn posts", len(texts), "study tokens", meta["tokens"], flush=True)
    results = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        results[f"train-r{r}"] = train(texts, r, a.out)
        if os.environ.get("CF_API_TOKEN"):
            for kind in ("added", "reversed"):
                results[f"{kind}-r{r}"] = upload(Path(a.out) / f"linkedin-{kind}-r{r}", f"linkedin-{kind}-r{r}")
    (Path(a.out) / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)
