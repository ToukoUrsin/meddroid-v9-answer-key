import os, json, math, subprocess, sys
subprocess.run("pip install -q -U huggingface_hub", shell=True)
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
import torch
from safetensors.torch import load_file, save_file
tok = os.environ["HF_TOKEN"]; W = "Oiki123/meddroid-v9-work"; M = "Oiki123/meddroid-v9-answer-key"; api = HfApi(token=tok)
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    open("/kaggle/working/run.log", "a").write(s + "\n")
# 1. keep the unmixed step-2 model under its own path
old = hf_hub_download(M, "meddroid-v9-answerkey.Q4_K_M.gguf", token=tok, local_dir="/kaggle/tmp/old")
api.upload_file(path_or_fileobj=old, path_in_repo="step2-unmixed/meddroid-v9-answerkey-unmixed.Q4_K_M.gguf", repo_id=M, commit_message="keep the unmixed step-2 model"); os.remove(old)
log("unmixed copied")
# 2. the final (mixed) model under the main name
new = hf_hub_download(W, "k3/meddroid-v9-mix.Q4_K_M.gguf", repo_type="dataset", token=tok, local_dir="/kaggle/tmp/new")
api.upload_file(path_or_fileobj=new, path_in_repo="meddroid-v9-answerkey.Q4_K_M.gguf", repo_id=M, commit_message="final model: weight average of MedDroid-v9 and the step-2 fine-tune (0.5/0.5)")
log("final uploaded", os.path.getsize(new))
# 3. the LoRA adapters: step-2 (rank 8) and the final mixed one (rank 16)
hdir = snapshot_download("CryptoGod97/meddroid-v9-lora", allow_patterns=["adapter_*"], token=tok)
snapshot_download(W, repo_type="dataset", allow_patterns=["k2/lora/*"], local_dir="/kaggle/tmp/w", token=tok)
odir = "/kaggle/tmp/w/k2/lora"
A0, A1 = load_file(f"{hdir}/adapter_model.safetensors"), load_file(f"{odir}/adapter_model.safetensors")
c1 = json.load(open(f"{odir}/adapter_config.json")); S = 0.5; out = {}
for k in A0:
    if ".lora_A." in k: out[k] = torch.cat([A0[k], A1[k]], 0)
    elif ".lora_B." in k: out[k] = torch.cat([(1 - S) * A0[k].float(), S * A1[k].float()], 1).to(A0[k].dtype)
    else: raise SystemExit(k)
c = dict(c1); c["r"] = 2 * c1["r"]; c["lora_alpha"] = c1["lora_alpha"] * (math.sqrt(2) if c1.get("use_rslora") else 2)
os.makedirs("/kaggle/working/lora_final", exist_ok=True)
save_file(out, "/kaggle/working/lora_final/adapter_model.safetensors"); json.dump(c, open("/kaggle/working/lora_final/adapter_config.json", "w"), indent=1)
api.upload_folder(repo_id=M, folder_path="/kaggle/working/lora_final", path_in_repo="lora-final", commit_message="final LoRA adapter (rank 16 = MedDroid-v9 half + step-2 half)")
api.upload_folder(repo_id=M, folder_path=odir, path_in_repo="step2-unmixed/lora", allow_patterns=["adapter_*"], commit_message="step-2 LoRA adapter (rank 8)")
log("PUBLISH DONE")
