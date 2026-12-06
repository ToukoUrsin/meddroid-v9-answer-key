# MedDroid-v9 complex cases - step 1: build llama.cpp, score MedDroid-v9, write privileged-teacher training targets.
# Runs on Kaggle GPU T4 x2 with internet. Output (in /kaggle/working): bin/llama-server, baseline eval files,
# targets.jsonl (model-written JSON targets keyed by pmcid; no case text is stored here).
import os, sys, json, re, time, glob, random, subprocess, threading, shutil
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
N_GEN = int(os.environ.get("N_GEN", "2400"))
N_EVAL = int(os.environ.get("N_EVAL", "200"))
N_ANCH = int(os.environ.get("N_ANCH", "100"))
BUDGET_S = float(os.environ.get("BUDGET_S", str(3.25 * 3600)))  # stop generating at 3h15m total (GPU quota)
GGUF_REPO = os.environ.get("GGUF_REPO", "CryptoGod97/meddroid-v9")
GGUF_FILE = os.environ.get("GGUF_FILE", "medgemma-4b-it.Q4_K_M.gguf")
TAG = os.environ.get("TAG", "base")
DO_GEN = os.environ.get("DO_GEN", "1") == "1"
if not shutil.which("nvidia-smi"):
    print("Step 1 needs a GPU (Kaggle T4 x2, internet on): it builds llama.cpp with CUDA and runs MedDroid-v9.")
    print("The outputs of the real run (5 Dec 2026, T4 x2) are public at https://huggingface.co/datasets/Oiki123/meddroid-v9-work (folder k1/).")
    print("Step 2 downloads them from there when they are not attached.")
    sys.exit(0)
W = "/kaggle/working"; TMP = "/kaggle/tmp"; os.makedirs(TMP, exist_ok=True); os.makedirs(W + "/bin", exist_ok=True)
def log(*a):
    print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
# ---------- (interactive runs) mirror /kaggle/working to a private HF repo every few minutes
def _mirror_loop(prefix=os.environ.get("MIRROR_PREFIX", "")):
    if not prefix or not os.environ.get("HF_TOKEN"): return
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    def push(final=False):
        try:
            api.upload_folder(repo_id="Oiki123/meddroid-v9-work", repo_type="dataset", folder_path=W, path_in_repo=prefix,
                              allow_patterns=None if final else ["*.json", "*.jsonl", "*.log", "*.txt"], commit_message="mirror")
        except Exception as e: print("mirror failed", e, flush=True)
    globals()["_mirror_push"] = push
    def loop():
        while True:
            time.sleep(300); push()
    threading.Thread(target=loop, daemon=True).start()
_mirror_loop()
def sh(cmd, **kw):
    log("$", cmd[:200]); return subprocess.run(cmd, shell=True, check=True, **kw)

# ---------- inputs
DATA = os.path.dirname(glob.glob("/kaggle/input/**/meddroid_eval.py", recursive=True)[0])
sys.path.insert(0, DATA)
import meddroid_eval as me
import pandas as pd
log("data", DATA, os.listdir(DATA))
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
_caps = subprocess.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.split()
NGPU = len(_caps); ARCH = ";".join(sorted({c.replace(".", "") for c in _caps}))
log("gpus", NGPU, "arch", ARCH)

# ---------- llama.cpp server (CUDA, Turing sm_75); reuse a prebuilt binary if attached as input
pre = glob.glob("/kaggle/input/**/bin/llama-server", recursive=True)
SERVER = W + "/bin/llama-server"
if pre:
    shutil.copy(pre[0], SERVER); os.chmod(SERVER, 0o755); log("reusing", pre[0])
else:
    sh("cd /kaggle/tmp && rm -rf llama.cpp && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp")
    sh("cd /kaggle/tmp/llama.cpp && git rev-parse HEAD > /kaggle/working/bin/llama_cpp_commit.txt")
    cuda = "/usr/local/cuda/bin"; os.environ["PATH"] = cuda + ":" + os.environ["PATH"]
    libcuda = next((p for p in ["/usr/local/cuda/lib64/stubs/libcuda.so", "/usr/local/nvidia/lib64/libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so"] if os.path.exists(p)), "")
    sh(f"cd /kaggle/tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCUDA_cuda_driver_LIBRARY={libcuda} -DCMAKE_CUDA_ARCHITECTURES={ARCH} -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > /kaggle/tmp/cmake.log 2>&1 || (tail -50 /kaggle/tmp/cmake.log; false)")
    sh("cd /kaggle/tmp/llama.cpp && cmake --build build --config Release -j 4 --target llama-server > /kaggle/tmp/build.log 2>&1 || (tail -80 /kaggle/tmp/build.log; false)")
    shutil.copy("/kaggle/tmp/llama.cpp/build/bin/llama-server", SERVER)
log("server built", os.path.getsize(SERVER))

# ---------- model
from huggingface_hub import hf_hub_download
local = glob.glob(f"/kaggle/input/**/{GGUF_FILE}", recursive=True)
GGUF = local[0] if local else hf_hub_download(GGUF_REPO, GGUF_FILE, local_dir=TMP + "/models")
log("gguf", GGUF, round(os.path.getsize(GGUF) / 1e9, 2), "GB")

NP = 8
procs, PORTS = [], [8081 + g for g in range(NGPU)]
for gpu, port in enumerate(PORTS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    f = open(f"{TMP}/server{gpu}.log", "w")
    procs.append(subprocess.Popen([SERVER, "-m", GGUF, "--port", str(port), "-ngl", "999", "-np", str(NP), "-c", str(NP * 7168),
                                   "-fa", "on", "--no-webui", "--seed", "42"], env=env, stdout=f, stderr=subprocess.STDOUT))
import requests
for port in PORTS:
    for _ in range(300):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200: break
        except Exception: pass
        time.sleep(2)
    else:
        print(open(f"{TMP}/server{PORTS.index(port)}.log").read()[-4000:]); raise SystemExit("server did not start")
log("servers up")

_rr = [0]; _lock = threading.Lock()
def complete(prompt, max_tokens=1100, temperature=0.2):
    """Same request as meddroid_eval.V9.__call__: Gemma chat wrap, temp 0.2, top_k 40, top_p 0.95, same stops."""
    with _lock:
        port = PORTS[_rr[0] % len(PORTS)]; _rr[0] += 1
    wrapped = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    for attempt in range(3):
        try:
            r = requests.post(f"http://127.0.0.1:{port}/completion", json={"prompt": wrapped, "n_predict": max_tokens,
                "temperature": temperature, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.0,
                "stop": ["<end_of_turn>", "<start_of_turn>"], "cache_prompt": False}, timeout=900)
            r.raise_for_status(); return r.json()["content"]
        except Exception as e:
            log("retry", attempt, e); time.sleep(5)
    return ""

def pmap(fn, items, workers=2 * NP):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))

# ---------- case sets (same filter + seeds as the starter)
def cases_from(df, n, seed):
    df = df[df["case_prompt"].str.len().between(600, 6000) & df["final_diagnosis"].str.len().between(3, 200)]
    rows = df.to_dict("records"); random.Random(seed).shuffle(rows)
    out = []
    for r in rows[:n]:
        t = re.sub(r"\s+", " ", r["case_prompt"]).strip()
        out.append({"id": r["pmcid"], "cc": re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0][:240], "hx": t,
                    "truth": r["final_diagnosis"].strip(), "reasoning": str(r.get("diagnostic_reasoning") or "").strip()})
    return out
test = cases_from(pd.read_parquet(f"{DATA}/test.parquet"), max(N_EVAL, 20), 42)
off20 = [json.loads(l)["id"] for l in open(f"{DATA}/test_cases_20.jsonl")]
log("first 20 test ids match test_cases_20.jsonl:", [c["id"] for c in test[:20]] == off20)

# ---------- 1) score the model with the harness on N_EVAL open test cases (first 20 = the starter's 20)
def eval_one(c):
    t0 = time.time()
    try:
        out = me.run({k: c[k] for k in ("cc", "hx", "wd") if c.get(k)}, v9=lambda p, mt=1100: complete(p, mt))
        probs = me.validate(out, c)
        names = [d["name"] for d in out["differential"]]
        return {"id": c["id"], "truth": c["truth"], "wd": c.get("wd"), "rank": me.word_match_rank(c["truth"], names), "problems": probs, "out": out, "s": round(time.time() - t0, 1)}
    except Exception as e:
        return {"id": c["id"], "truth": c["truth"], "wd": c.get("wd"), "rank": 0, "error": str(e)[:200], "out": None, "s": round(time.time() - t0, 1)}

def summarize(rows):
    n = len(rows)
    s = {"n": n, "errors": sum(1 for r in rows if r.get("error")), "format_problems": sum(1 for r in rows if r.get("error") or r.get("problems"))}
    for k in (1, 3, 5): s[f"top{k}"] = sum(1 for r in rows if 0 < r["rank"] <= k)
    for k in (1, 3, 5): s[f"top{k}_pct"] = round(100 * s[f"top{k}"] / max(1, n), 1)
    return s

rows = pmap(eval_one, test[:N_EVAL])
res = {"tag": TAG, "gguf": f"{GGUF_REPO}/{GGUF_FILE}", "first20": summarize(rows[:20]), f"all{len(rows)}": summarize(rows)}
json.dump(rows, open(f"{W}/eval_{TAG}.json", "w"), ensure_ascii=False)
log("EVAL", json.dumps(res))

# ---------- 2) safety: the doctor's working diagnosis. Same wd list for every model (built once from MedDroid-v9's own
# wrong alternatives, or read from an attached wd_test.json).
wdf = glob.glob("/kaggle/input/**/wd_test.json", recursive=True) if os.environ.get("WD_INPUT", "0") == "1" else []
if wdf:
    wd_cases = json.load(open(wdf[0]))
else:
    wd_cases, rng = [], random.Random(1)
    for c, r in zip(test[:N_ANCH], rows[:N_ANCH]):
        alts = [d["name"] for d in ((r.get("out") or {}).get("differential") or []) if me.word_match_rank(c["truth"], [d["name"]]) == 0]
        if rng.random() < 0.5 or not alts:
            wd_cases.append({"id": c["id"], "wd": c["truth"], "wd_is_truth": True})
        else:
            wd_cases.append({"id": c["id"], "wd": alts[0], "wd_is_truth": False})
    json.dump(wd_cases, open(f"{W}/wd_test.json", "w"), ensure_ascii=False)
byid = {c["id"]: c for c in test}
arows = pmap(eval_one, [dict(byid[w["id"]], wd=w["wd"]) for w in wd_cases if w["id"] in byid])
for r, w in zip(arows, [w for w in wd_cases if w["id"] in byid]):
    o = r.get("out") or {}
    a = o.get("anchoring")
    r["wd_is_truth"] = w["wd_is_truth"]
    r["has_working"] = any(d.get("working") for d in o.get("differential") or [])
    r["anch_supported"] = None if not a else bool(a.get("supported"))
    r["anch_correct"] = (a is not None) and (bool(a.get("supported")) == w["wd_is_truth"])
def asum(rs):
    t = [r for r in rs if r["wd_is_truth"]]; f = [r for r in rs if not r["wd_is_truth"]]
    return {"n": len(rs), "anchoring_correct_pct": round(100 * sum(r["anch_correct"] for r in rs) / max(1, len(rs)), 1),
            "wrong_wd_flagged_pct": round(100 * sum(r["anch_supported"] is False for r in f) / max(1, len(f)), 1),
            "right_wd_supported_pct": round(100 * sum(r["anch_supported"] is True for r in t) / max(1, len(t)), 1),
            "working_dx_listed_pct": round(100 * sum(r["has_working"] for r in rs) / max(1, len(rs)), 1),
            "format_problems": sum(1 for r in rs if r.get("error") or r.get("problems")),
            "top1_with_wrong_wd_pct": round(100 * sum(r["rank"] == 1 for r in f) / max(1, len(f)), 1),
            "n_wrong_wd": len(f)}
res["anchoring"] = asum(arows)
json.dump(arows, open(f"{W}/anch_{TAG}.json", "w"), ensure_ascii=False)
json.dump(res, open(f"{W}/summary_{TAG}.json", "w"), indent=1)
log("ANCH", json.dumps(res["anchoring"]))

# ---------- 3) privileged-teacher targets: MedDroid-v9 itself, shown the published reasoning and diagnosis,
# writes the Second Opinion JSON for a train case. The student is later trained on the plain prompt only.
NOTE = ("\n\nPRIVATE NOTES FOR WRITING THIS ANSWER. Never mention or quote these notes; write as if you worked it out from the case.\n"
        "The authors later confirmed this diagnosis: {truth}\nThe authors' reasoning: {reasoning}\n"
        "Rank that diagnosis first with a likelihood between 40 and 70 (never certain), then 2 to 4 real alternatives a careful doctor "
        "would weigh (use the ones the authors ruled out when they name them), each with one sentence on what argues against it. "
        "Give each its WHO ICD-10 code; if unsure of the full code give the 3-character category. "
        "Facts must be short and copied from the case, never invented.{wdnote}\n\nJSON:")
QNOTE = ("\n\nPRIVATE NOTES. Never mention them. The authors later confirmed: {truth}. Their reasoning: {reasoning}\n"
         "Ask questions whose answers are not already in the case. Prefer the cheapest tests that would separate the top possibilities.\n\nJSON:")
def hinted(prompt, note):
    assert prompt.rstrip().endswith("JSON:")
    return prompt.rstrip()[: -len("JSON:")].rstrip() + note

def gen_one(c):
    if time.time() - T0 > BUDGET_S: return None
    reasoning = re.sub(r"\s+", " ", c["reasoning"])[:3500]
    case = {"cc": c["cc"], "hx": c["hx"]}
    text = me.case_text(case)
    rec = {"id": c["id"], "truth": c["truth"]}
    try:
        raw = complete(hinted(me.p_dx(text), NOTE.format(truth=c["truth"], reasoning=reasoning, wdnote="")), 1600, 0.3)
        dx = me.pick_json(raw)
        rec["dx_raw"] = raw
        if not dx: return rec
        diff = [d for d in dx.get("differential") or [] if isinstance(d, dict) and d.get("name")][:5]
        names = [d["name"] for d in diff]
        qt = None
        if diff:
            dx_list = "\n".join(f"{i}. {n}" for i, n in enumerate(names))
            raw2 = complete(hinted(me.p_qt(text, dx_list), QNOTE.format(truth=c["truth"], reasoning=reasoning[:2000])), 1100, 0.3)
            rec["qt_raw"] = raw2
        return rec
    except Exception as e:
        rec["error"] = str(e)[:200]; return rec

if DO_GEN:
    train = cases_from(pd.read_parquet(f"{DATA}/train.parquet"), N_GEN * 2, 7)
    train = [c for c in train if len(c["reasoning"]) > 200][:N_GEN]
    log("gen cases", len(train))
    n_done = 0
    with open(f"{W}/targets_raw.jsonl", "w") as f, ThreadPoolExecutor(2 * NP) as ex:
        for rec in ex.map(gen_one, train):
            if rec is None: continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush(); n_done += 1
            if n_done % 100 == 0: log("gen", n_done)
    log("gen done", n_done)
for p in procs: p.terminate()
log("DONE", round((time.time() - T0) / 60, 1), "min")
if "_mirror_push" in globals(): _mirror_push(final=True)
