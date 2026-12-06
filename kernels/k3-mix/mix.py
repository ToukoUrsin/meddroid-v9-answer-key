import os, sys, glob, json, re, time, random, subprocess, shutil, threading, gc, math
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
tok = os.environ["HF_TOKEN"]; WREPO = "Oiki123/meddroid-v9-work"; api = HfApi(token=tok)
T0 = time.time()
def log(*a):
    s = " ".join(str(x) for x in a); print(f"[{time.time()-T0:7.0f}s]", s, flush=True)
    with open("/kaggle/working/run.log", "a") as f: f.write(f"[{time.time()-T0:7.0f}s] {s}\n")
def sh(cmd): log("$", cmd[:160]); subprocess.run(cmd, shell=True, check=True)
def push(extra=()):
    try: api.upload_folder(repo_id=WREPO, repo_type="dataset", folder_path="/kaggle/working", path_in_repo="k3", allow_patterns=["*.json", "*.log", "*.txt"] + list(extra), commit_message="mirror k3")
    except Exception as e: print("mirror failed", e, flush=True)
def _loop():
    while True: time.sleep(240); push()
threading.Thread(target=_loop, daemon=True).start()
DATA = os.path.dirname(glob.glob("/kaggle/input/**/meddroid_eval.py", recursive=True)[0])
sys.path.insert(0, DATA)
snapshot_download(WREPO, repo_type="dataset", allow_patterns=["k1/*", "k1/bin/*"], local_dir="/kaggle/tmp/step1", token=tok)
STEP1 = "/kaggle/tmp/step1/k1"
log("data", DATA, os.listdir(STEP1))

S = float(os.environ.get("MIX", "0.5"))
sh("pip install -q -U transformers peft accelerate safetensors gguf sentencepiece protobuf")
import torch
from safetensors.torch import load_file, save_file
hdir = snapshot_download("CryptoGod97/meddroid-v9-lora", allow_patterns=["adapter_*"], token=tok)
snapshot_download(WREPO, repo_type="dataset", allow_patterns=["k2/lora/adapter_*"], local_dir="/kaggle/tmp/w", token=tok)
odir = "/kaggle/tmp/w/k2/lora"
A0, A1 = load_file(f"{hdir}/adapter_model.safetensors"), load_file(f"{odir}/adapter_model.safetensors")
c0, c1 = json.load(open(f"{hdir}/adapter_config.json")), json.load(open(f"{odir}/adapter_config.json"))
log("keys", len(A0), len(A1), "r", c0["r"], c1["r"], "alpha", c0["lora_alpha"], c1["lora_alpha"], "rslora", c0.get("use_rslora"), c1.get("use_rslora"))
assert set(A0) == set(A1), "adapter keys differ"
assert c0["r"] == c1["r"] and c0["lora_alpha"] == c1["lora_alpha"] and bool(c0.get("use_rslora")) == bool(c1.get("use_rslora"))
assert not c1.get("rank_pattern") and not c1.get("alpha_pattern")
# exact interpolation of the weight deltas: dW = (1-S) B0 A0 + S B1 A1 as one rank-2r adapter (same scaling)
out, rel = {}, []
for k in A0:
    if ".lora_A." in k: out[k] = torch.cat([A0[k], A1[k]], 0)
    elif ".lora_B." in k:
        out[k] = torch.cat([(1 - S) * A0[k].float(), S * A1[k].float()], 1).to(A0[k].dtype)
        ka = k.replace(".lora_B.", ".lora_A.")
        d0 = A0[k].float() @ A0[ka].float(); d1 = A1[k].float() @ A1[ka].float()
        if len(rel) < 400: rel.append(((d1 - d0).norm() / d0.norm().clamp_min(1e-12)).item())
    else: raise SystemExit("unexpected key " + k)
log("median ||dW_ours - dW_host|| / ||dW_host||", sorted(rel)[len(rel) // 2], "S", S)
c = dict(c1); c["r"] = 2 * c1["r"]; c["lora_alpha"] = c1["lora_alpha"] * (math.sqrt(2) if c1.get("use_rslora") else 2)
LORA = "/kaggle/working/lora_mix"; os.makedirs(LORA, exist_ok=True)
save_file(out, f"{LORA}/adapter_model.safetensors"); json.dump(c, open(f"{LORA}/adapter_config.json", "w"))
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
BASE16 = "unsloth/medgemma-4b-it"
base = AutoModelForImageTextToText.from_pretrained(BASE16, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
_probe = [n for n, _ in base.named_parameters() if "language_model" in n and "layers.10.self_attn.q_proj.weight" in n][0]
_before = dict(base.named_parameters())[_probe].detach().clone()
merged = PeftModel.from_pretrained(base, LORA).merge_and_unload()
_after = dict(merged.named_parameters())[_probe].detach()
log("merge check", _probe, "mean |delta|", (_after.float() - _before.float()).abs().mean().item())
assert (_after.float() - _before.float()).abs().mean().item() > 0
MERGED = "/kaggle/tmp/merged"
merged.save_pretrained(MERGED, safe_serialization=True)
AutoProcessor.from_pretrained(BASE16).save_pretrained(MERGED)
del base, merged; gc.collect()
commit = open(f"{STEP1}/bin/llama_cpp_commit.txt").read().strip() if os.path.exists(f"{STEP1}/bin/llama_cpp_commit.txt") else "master"
sh(f"cd /kaggle/tmp && rm -rf llama.cpp && git clone -q https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout -q {commit}")
sh("cd /kaggle/tmp/llama.cpp && pip install -q -r requirements/requirements-convert_hf_to_gguf.txt || true")
sh(f"cd /kaggle/tmp/llama.cpp && python convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile /kaggle/tmp/model-f16.gguf")
shutil.rmtree(MERGED, ignore_errors=True)
sh("cd /kaggle/tmp/llama.cpp && cmake -B buildq -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > /dev/null && cmake --build buildq -j 4 --target llama-quantize > /dev/null")
OUT = "/kaggle/working/meddroid-v9-mix.Q4_K_M.gguf"
sh(f"/kaggle/tmp/llama.cpp/buildq/bin/llama-quantize /kaggle/tmp/model-f16.gguf {OUT} Q4_K_M > /kaggle/tmp/quant.log 2>&1")
os.remove("/kaggle/tmp/model-f16.gguf")
log("GGUF", OUT, round(os.path.getsize(OUT) / 1e9, 2), "GB")
api.upload_file(path_or_fileobj=OUT, path_in_repo="k3/" + os.path.basename(OUT), repo_id=WREPO, repo_type="dataset")
push(["lora_mix/*"])
log("MIX DONE")
