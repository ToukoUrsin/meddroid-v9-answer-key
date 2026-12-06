# interactive-session runner: fetch step 1 outputs from the private mirror, execute train.ipynb headless, mirror outputs
import os, time, threading, subprocess, sys
from huggingface_hub import snapshot_download, hf_hub_download, HfApi
tok = os.environ["HF_TOKEN"]; R = "Oiki123/meddroid-v9-work"
snapshot_download(R, repo_type="dataset", allow_patterns=["k1/*", "k1/bin/*"], local_dir="/kaggle/tmp/step1", token=tok)
os.system("chmod +x /kaggle/tmp/step1/k1/bin/llama-server")
nb = hf_hub_download(R, "code/train.ipynb", repo_type="dataset", force_download=True, token=tok)
api = HfApi(token=tok)
def push(final=False):
    try:
        api.upload_folder(repo_id=R, repo_type="dataset", folder_path="/kaggle/working", path_in_repo="k2",
                          allow_patterns=["*.json", "*.jsonl", "*.log", "*.txt", "*.ipynb"] + (["lora/*"] if final else []), commit_message="mirror k2")
    except Exception as e: print("mirror failed", e, flush=True)
done = set()
def early():
    # upload the big artifacts as soon as they exist, so a lost session does not lose the model
    for path, repo, kind in [("/kaggle/working/meddroid-v9-answerkey.Q4_K_M.gguf", "Oiki123/meddroid-v9-answer-key", "model"),
                             ("/kaggle/working/lora/adapter_model.safetensors", R, "dataset")]:
        if path in done or not os.path.exists(path): continue
        s1 = os.path.getsize(path); time.sleep(20)
        if os.path.getsize(path) != s1: continue
        try:
            if kind == "model": api.create_repo(repo, private=True, exist_ok=True)
            api.upload_file(path_or_fileobj=path, path_in_repo=("k2/lora/" if kind == "dataset" else "") + os.path.basename(path), repo_id=repo, repo_type=kind)
            done.add(path); print("uploaded", path, flush=True)
        except Exception as e: print("early upload failed", e, flush=True)
def loop():
    while True:
        time.sleep(240); push(); early()
threading.Thread(target=loop, daemon=True).start()
env = dict(os.environ, STEP1_DIR="/kaggle/tmp/step1/k1", TAG="ours")
rc = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=-1",
                     "--ExecutePreprocessor.kernel_name=python3", "--allow-errors", "--output-dir", "/kaggle/working",
                     "--output", "train_executed", nb], env=env).returncode
print("nbconvert rc", rc, flush=True)
push(final=True)
early()
g = "/kaggle/working/meddroid-v9-answerkey.Q4_K_M.gguf"
if os.path.exists(g) and g not in done:
    try:
        api.create_repo("Oiki123/meddroid-v9-answer-key", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=g, path_in_repo=os.path.basename(g), repo_id="Oiki123/meddroid-v9-answer-key")
        print("GGUF uploaded", flush=True)
    except Exception as e: print("gguf upload failed", e, flush=True)
print("RUNNER DONE", flush=True)
