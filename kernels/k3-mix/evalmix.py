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

import pandas as pd, meddroid_eval as me
TAG = os.environ.get("TAG", "mix"); N_EVAL = 200; examples = []
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
snapshot_download(WREPO, repo_type="dataset", allow_patterns=["k3/meddroid-v9-mix.Q4_K_M.gguf"], local_dir="/kaggle/tmp/w", token=tok)
OUT_GGUF = "/kaggle/tmp/w/k3/meddroid-v9-mix.Q4_K_M.gguf"
log("gguf", os.path.getsize(OUT_GGUF))
SERVER = "/kaggle/tmp/llama-server"; shutil.copy(glob.glob(f"{STEP1}/bin/llama-server")[0], SERVER); os.chmod(SERVER, 0o755)
import requests, threading
from concurrent.futures import ThreadPoolExecutor
NGPU = len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines())
NP, PORTS, procs = 8, [8081 + g for g in range(NGPU)], []
for gpu, port in enumerate(PORTS):
    procs.append(subprocess.Popen([SERVER, "-m", OUT_GGUF, "--port", str(port), "-ngl", "999", "-np", str(NP), "-c", str(NP * 7168), "-fa", "on", "--no-webui", "--seed", "42"],
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=open(f"/kaggle/tmp/server{gpu}.log", "w"), stderr=subprocess.STDOUT))
for port in PORTS:
    for _ in range(300):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(2)
_rr, _lock = [0], threading.Lock()
def complete(prompt, max_tokens=1100, temperature=0.2):
    with _lock: port = PORTS[_rr[0] % len(PORTS)]; _rr[0] += 1
    wrapped = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    for a in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/completion", json={"prompt": wrapped, "n_predict": max_tokens, "temperature": temperature, "top_k": 40, "top_p": 0.95,
                              "min_p": 0.05, "repeat_penalty": 1.0, "stop": ["<end_of_turn>", "<start_of_turn>"], "cache_prompt": False}, timeout=900)
            r.raise_for_status(); return r.json()["content"]
        except Exception as e: log("retry", e); time.sleep(5)
    return ""
def cases_from(df, n, seed):
    df = df[df["case_prompt"].str.len().between(600, 6000) & df["final_diagnosis"].str.len().between(3, 200)]
    rows = df.to_dict("records"); random.Random(seed).shuffle(rows); out = []
    for r in rows[:n]:
        t = re.sub(r"\s+", " ", r["case_prompt"]).strip()
        out.append({"id": r["pmcid"], "cc": re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0][:240], "hx": t, "truth": r["final_diagnosis"].strip()})
    return out
test = cases_from(pd.read_parquet(f"{DATA}/test.parquet"), N_EVAL, 42)
assert [c["id"] for c in test[:20]] == [json.loads(l)["id"] for l in open(f"{DATA}/test_cases_20.jsonl")]
assert not ({c["id"] for c in test} & {e["id"] for e in examples}), "test case in training data"
def eval_one(c):
    try:
        out = me.run({k: c[k] for k in ("cc", "hx", "wd") if c.get(k)}, v9=lambda p, mt=1100: complete(p, mt))
        return {"id": c["id"], "truth": c["truth"], "wd": c.get("wd"), "rank": me.word_match_rank(c["truth"], [d["name"] for d in out["differential"]]), "problems": me.validate(out, c), "out": out}
    except Exception as e:
        return {"id": c["id"], "truth": c["truth"], "wd": c.get("wd"), "rank": 0, "error": str(e)[:200], "out": None}
def summarize(rows):
    n = len(rows); s = {"n": n, "errors": sum(1 for r in rows if r.get("error")), "format_problems": sum(1 for r in rows if r.get("error") or r.get("problems"))}
    for k in (1, 3, 5): s[f"top{k}"] = sum(1 for r in rows if 0 < r["rank"] <= k); s[f"top{k}_pct"] = round(100 * s[f"top{k}"] / max(1, n), 1)
    return s
with ThreadPoolExecutor(16) as ex: rows = list(ex.map(eval_one, test))
res = {"tag": TAG, "first20_server": summarize(rows[:20]), f"all{len(rows)}": summarize(rows)}
json.dump(rows, open(f"/kaggle/working/eval_{TAG}.json", "w"), ensure_ascii=False)
log("EVAL", json.dumps(res))
push()
wd_cases = json.load(open(glob.glob(f"{STEP1}/wd_test.json")[0]))
byid = {c["id"]: c for c in test}
wl = [w for w in wd_cases if w["id"] in byid]
with ThreadPoolExecutor(16) as ex: arows = list(ex.map(eval_one, [dict(byid[w["id"]], wd=w["wd"]) for w in wl]))
for r, w in zip(arows, wl):
    o = r.get("out") or {}; a = o.get("anchoring")
    r.update({"wd_is_truth": w["wd_is_truth"], "has_working": any(d.get("working") for d in o.get("differential") or []),
              "anch_supported": None if not a else bool(a.get("supported"))})
    r["anch_correct"] = a is not None and bool(a.get("supported")) == w["wd_is_truth"]
t_ = [r for r in arows if r["wd_is_truth"]]; f_ = [r for r in arows if not r["wd_is_truth"]]
res["anchoring"] = {"n": len(arows), "anchoring_correct_pct": round(100 * sum(r["anch_correct"] for r in arows) / max(1, len(arows)), 1),
    "wrong_wd_flagged_pct": round(100 * sum(r["anch_supported"] is False for r in f_) / max(1, len(f_)), 1),
    "right_wd_supported_pct": round(100 * sum(r["anch_supported"] is True for r in t_) / max(1, len(t_)), 1),
    "working_dx_listed_pct": round(100 * sum(r["has_working"] for r in arows) / max(1, len(arows)), 1),
    "format_problems": sum(1 for r in arows if r.get("error") or r.get("problems")),
    "top1_with_wrong_wd_pct": round(100 * sum(r["rank"] == 1 for r in f_) / max(1, len(f_)), 1), "n_wrong_wd": len(f_)}
json.dump(arows, open(f"/kaggle/working/anch_{TAG}.json", "w"), ensure_ascii=False)
for p in procs: p.terminate()
log("ANCH", json.dumps(res["anchoring"]))
push()
log("EVALMIX DONE")
