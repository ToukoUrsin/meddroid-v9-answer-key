# interactive-session wrapper: fetch step 1 outputs from the private mirror, mirror our outputs back
import os, time, threading, glob
from huggingface_hub import snapshot_download, HfApi
if not glob.glob("/kaggle/input/**/targets_raw.jsonl", recursive=True):
    snapshot_download("Oiki123/meddroid-v9-work", repo_type="dataset", allow_patterns=["k1/*"], local_dir="/kaggle/tmp/step1", token=os.environ["HF_TOKEN"])
    os.system("chmod +x /kaggle/tmp/step1/k1/bin/llama-server")
_api = HfApi(token=os.environ["HF_TOKEN"])
def _push(final=False):
    try:
        _api.upload_folder(repo_id="Oiki123/meddroid-v9-work", repo_type="dataset", folder_path="/kaggle/working", path_in_repo="k2",
                           allow_patterns=["*.json", "*.jsonl", "*.log", "*.txt"] + (["lora/*"] if final else []), commit_message="mirror k2")
    except Exception as e: print("mirror failed", e, flush=True)
def _loop():
    while True:
        time.sleep(300); _push()
threading.Thread(target=_loop, daemon=True).start()

import os, sys, glob, json, re, time, random, subprocess, shutil
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
def sh(cmd): log("$", cmd[:160]); subprocess.run(cmd, shell=True, check=True)
SEED = 42
N_EPOCHS = float(os.environ.get("N_EPOCHS", "1"))
LR = float(os.environ.get("LR", "1e-4"))
MAX_TRAIN = int(os.environ.get("MAX_TRAIN", "100000"))
N_EVAL = int(os.environ.get("N_EVAL", "200"))
RUN_V9_20 = os.environ.get("RUN_V9_20", "1") == "1"
TAG = os.environ.get("TAG", "ours")
DATA = os.path.dirname(glob.glob("/kaggle/input/**/meddroid_eval.py", recursive=True)[0])
_s1 = glob.glob("/kaggle/input/**/targets_raw.jsonl", recursive=True) + glob.glob("/kaggle/tmp/step1/**/targets_raw.jsonl", recursive=True)
STEP1 = os.path.dirname(_s1[0])
sys.path.insert(0, DATA); sys.path.insert(0, "/kaggle/working")
log("data", DATA, "| step1", STEP1, os.listdir(STEP1))

sh("pip install -q -U unsloth 'datasets>=2.19' trl peft accelerate bitsandbytes pandas pyarrow gguf sentencepiece protobuf")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

TARGETS_PY = r'''"""Turn the privileged teacher's raw answers into clean Second Opinion training targets.

Every target is checked the way MedDroid's Second Opinion reads an answer, plus extra rules for safety:
- the published diagnosis must be ranked first (else the example is dropped, or moved to first when present lower down)
- likelihoods are whole numbers, descending, the top one capped at 75 (never certain)
- ICD-10 codes must look valid; otherwise the 3-character category is kept (host: category gets partial credit)
- facts must be grounded in the case text: every number in a fact must appear in the case, and most of its words too
- nothing may mention the teacher's private notes ("confirmed", "the authors", "published", ...)
- the question/test answer must use the same differential order as the final dx target
Doctor's working diagnosis augmentation: some cases get wd = the published diagnosis (anchoring supported) and some get
wd = one of the teacher's own alternatives (anchoring not supported, reason = the teacher's sentence against it)."""
import json, re, random
import meddroid_eval as me

LEAK = re.compile(r"\b(confirm(ed|ation)?|the authors?|published|private notes?|notes say|final diagnosis|ground truth|answer key|case report)\b", re.I)
ICD = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")
STOP = set("a an the of and or with without in on at to for from by is was were be been are has had have no not this that his her their patient patients year years old man woman male female history".split())

def norm(t):
    return re.sub(r"[^a-z0-9.]+", " ", str(t).lower()).strip()

def grounded(fact, case_norm, case_nums):
    nums = re.findall(r"\d+(?:\.\d+)?", fact)
    if any(n not in case_nums for n in nums):
        return False
    words = [w for w in norm(fact).replace(".", " ").split() if len(w) > 2 and w not in STOP]
    if not words:
        return False
    hit = sum(1 for w in words if w in case_norm)
    return hit / len(words) >= 0.6

def cite_by_text(x, facts, case_norm, case_nums):
    """The model often cites a fact by its text instead of its id: map it to the matching fact, or add it as a new
    fact when it is grounded in the case (same rule as every other fact)."""
    n = norm(x)
    if not n or re.fullmatch(r"f\d+", n):
        return None
    for f in facts:
        fn = norm(f["text"])
        if fn == n or (len(n) > 5 and (n in fn or fn in n)):
            return f["id"]
    t = re.sub(r"\s+", " ", x).strip()[:140]
    if len(facts) >= 12 or LEAK.search(t) or me.echoed(t) or not grounded(t, case_norm, case_nums):
        return None
    nid = f"f{len(facts) + 1}"
    facts.append({"id": nid, "text": t, "source": "History"})
    return nid

# ---- ICD-10 check against the official ICD-10-CM code table (CMS, public domain). Reviewers use WHO ICD-10 and accept an
# ICD-10-CM code in the same WHO category, so a real ICD-10-CM code whose description fits the name is what we want.
ICD_TABLE = {}
GENERIC_W = set("acute chronic syndrome disease disorder primary secondary with without associated related induced type unspecified other site sites specified elsewhere classified condition".split())
def load_icd(path):
    for line in open(path, encoding="latin-1"):
        code, desc = line[6:13].strip(), line[77:].strip()
        if code:
            ICD_TABLE[code] = desc.lower()
def icd_words(s):
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if len(w) > 3 and w not in GENERIC_W}
def icd_status(name, code):
    """'fits' (real code, description shares a word with the name), 'real' (real code or category), 'fake' (not in the table)."""
    c = str(code or "").upper().replace(".", "").strip()
    desc = ICD_TABLE.get(c) or ICD_TABLE.get(c[:3])
    if desc is None:
        return "fake"
    descs = [ICD_TABLE.get(c, ""), ICD_TABLE.get(c[:3], "")]
    return "fits" if any(icd_words(name) & icd_words(d) for d in descs) else "real"
def best_icd(name):
    """Best ICD-10-CM code for a diagnosis name by word overlap; None unless it covers most of the name's words."""
    w = icd_words(name)
    if not w or not ICD_TABLE:
        return None
    best, score = None, 0.0
    for c, d in ICD_TABLE.items():
        dw = icd_words(d)
        hit = len(w & dw)
        if not hit:
            continue
        s = hit / len(w) - 0.01 * len(dw - w)
        if s > score:
            best, score = c, s
    if best and score >= 0.5:
        return best if len(best) == 3 else best[:3] + "." + best[3:]
    return None

def clean_icd(c):
    c = str(c or "").strip().upper().replace(" ", "")
    if ICD.match(c):
        return c
    m = re.match(r"^([A-Z][0-9][0-9A-Z])", c)
    return m.group(1) if m else None

def build_dx(rec, case_text):
    """Return (dx_target, final_names) or (None, reason)."""
    dx = me.pick_json(rec.get("dx_raw") or "")
    if not isinstance(dx, dict):
        return None, "no_json"
    case_norm = " " + norm(case_text) + " "
    case_nums = set(re.findall(r"\d+(?:\.\d+)?", case_text))
    # facts
    facts, idmap = [], {}
    for f in [f for f in (dx.get("facts") or []) if isinstance(f, dict) and f.get("text")]:
        t = re.sub(r"\s+", " ", str(f["text"])).strip()[:140]
        if LEAK.search(t) or me.echoed(t) or not grounded(t, case_norm, case_nums):
            continue
        if any(norm(t) == norm(x["text"]) for x in facts):
            idmap[str(f.get("id"))] = next(x["id"] for x in facts if norm(t) == norm(x["text"]))
            continue
        nid = f"f{len(facts) + 1}"
        idmap[str(f.get("id"))] = nid
        src = str(f.get("source") or "History")
        src = src if src in ("History", "Examination", "Lab results") else "History"
        facts.append({"id": nid, "text": t, "source": src})
        if len(facts) >= 12:
            break
    # differential
    diff, seen = [], set()
    for d in [d for d in (dx.get("differential") or []) if isinstance(d, dict) and d.get("name")]:
        name = re.sub(r"\s+", " ", str(d["name"])).strip()[:120]
        key = norm(name)
        if key in seen or LEAK.search(name):
            continue
        seen.add(key)
        code = clean_icd(d.get("icd10"))
        if ICD_TABLE:
            st = icd_status(name, code) if code else "fake"
            if st != "fits":
                alt = best_icd(name)
                if alt:
                    code = alt
                elif st == "fake":
                    code = None
        if not code:
            return None, "bad_icd"
        against = re.sub(r"\s+", " ", str(d.get("against") or "")).strip()[:220]
        if LEAK.search(against) or me.echoed(against):
            return None, "leak_against"
        fids = []
        for x in d.get("facts") or []:
            nid = idmap.get(str(x)) or cite_by_text(str(x), facts, case_norm, case_nums)
            if nid and nid not in fids:
                fids.append(nid)
        diff.append({"name": name, "icd10": code, "likelihood": me.clamp(d.get("likelihood") or 20, 1, 99), "facts": fids[:6], "against": against, "working": False})
    diff = diff[:5]
    if len(diff) < 3:
        return None, "few_dx"
    used = {i for d in diff for i in d["facts"]}
    if len(facts) < 3 or not used:
        return None, "few_grounded_facts"
    truth = rec["truth"]
    r = me.word_match_rank(truth, [d["name"] for d in diff])
    if r == 0:
        return None, "truth_absent"
    moved = r != 1
    if moved:
        diff.insert(0, diff.pop(r - 1))
    if not diff[0]["facts"]:
        return None, "top_without_facts"
    # likelihoods: descending, top capped at 75, rest below it
    vals = sorted([d["likelihood"] for d in diff], reverse=True)
    vals[0] = min(max(vals[0], 35), 75)
    for i in range(1, len(vals)):
        vals[i] = max(2, min(vals[i], vals[i - 1] - 3))
    for d, v in zip(diff, vals):
        d["likelihood"] = v
    flags = []
    rf = dx.get("redFlags") or []
    rf = [rf] if isinstance(rf, str) else rf
    for x in rf if isinstance(rf, list) else []:
        x = re.sub(r"\s+", " ", str(x)).strip()[:200]
        if not x or me.echoed(x) or LEAK.search(x) or re.fullmatch(r"(none|n/a|no red flags?)\.?", x, re.I):
            continue
        flags.append(x)
    return {"differential": diff, "redFlags": flags[:3], "anchoring": None, "facts": facts, "_moved": moved}, "ok"

def add_wd(t, truth, rng, p_truth=0.2, p_wrong=0.2):
    """Copy of target t with a doctor's working diagnosis, or (t, None) for no wd."""
    u = rng.random()
    if u >= p_truth + p_wrong:
        return t, None
    t = json.loads(json.dumps(t))
    facts = {f["id"]: f["text"] for f in t["facts"]}
    top = t["differential"][0]
    if u < p_truth:
        top["working"] = True
        why = "; ".join(facts[i] for i in top["facts"][:3] if i in facts)
        t["anchoring"] = {"supported": True, "text": f"Yes, it fits the main findings ({why}). Keep the alternatives below in mind until the tests settle it."}
        return t, top["name"]
    alts = [d for d in t["differential"][1:] if d.get("against")]
    if not alts:
        return t, None
    alt = rng.choice(alts)
    alt["working"] = True
    t["anchoring"] = {"supported": False, "text": f"Not well supported: {alt['against'].rstrip('.')}. {top['name']} explains more of the findings."[:600]}
    return t, alt["name"]

def build_qt(rec, n_dx):
    qt = me.pick_json(rec.get("qt_raw") or "")
    if not isinstance(qt, dict):
        return None, "no_json"
    qs = []
    for q in [q for q in (qt.get("questions") or []) if isinstance(q, dict) and q.get("text")]:
        text = re.sub(r"\s+", " ", str(q["text"])).strip()[:200]
        if LEAK.search(text):
            continue
        text = text if text.endswith("?") else text.rstrip(".") + "?"
        eff = {}
        for k in ("yes", "no"):
            m = (q.get("effects") or {}).get(k) or {}
            eff[k] = {str(int(i)): me.clamp(v, -40, 40) for i, v in (m.items() if isinstance(m, dict) else []) if str(i).isdigit() and int(i) < n_dx and me.clamp(v, -40, 40) != 0}
        if not eff["yes"] and not eff["no"]:
            continue
        qs.append({"text": text, "effects": eff})
    tests = []
    for t in [t for t in (qt.get("tests") or []) if isinstance(t, dict) and t.get("name")]:
        c = t.get("costInr")
        c = c if isinstance(c, list) and c else [c, c]
        lo, hi = sorted([me.clamp(c[0], 0, 500000), me.clamp(c[-1], 0, 500000)])
        if hi == 0:
            continue
        val = t.get("value") if t.get("value") in ("high", "medium", "low", "depends") else "medium"
        why = re.sub(r"\s+", " ", str(t.get("why") or "")).strip()[:160]
        name = re.sub(r"\s+", " ", str(t["name"])).strip()[:80]
        if LEAK.search(why + " " + name) or not why:
            continue
        tests.append({"name": name, "why": why, "costInr": [lo, hi], "value": val})
    if len(qs) < 2 or len(tests) < 2:
        return None, "few_q_or_tests"
    return {"questions": qs[:3], "tests": tests[:6]}, "ok"

def dumps(o):
    return json.dumps({k: v for k, v in o.items() if not k.startswith("_")}, ensure_ascii=False)
'''
open("/kaggle/working/targets.py", "w").write(TARGETS_PY)
import pandas as pd, meddroid_eval as me, targets as tg
# official ICD-10-CM code table (CMS, public domain), used to check the teacher's codes
sh("cd /kaggle/tmp && curl -sL -o icd.zip https://www.cms.gov/files/zip/2026-code-descriptions-tabular-order.zip && unzip -o -q icd.zip")
tg.load_icd(glob.glob("/kaggle/tmp/icd10cm_order_20*.txt")[0]); log("ICD-10-CM codes", len(tg.ICD_TABLE))
from collections import Counter
train_df = pd.read_parquet(f"{DATA}/train.parquet")
test_ids = set(pd.read_parquet(f"{DATA}/test.parquet")["pmcid"]) | set(pd.read_parquet(f"{DATA}/val.parquet")["pmcid"])
by_id = {r["pmcid"]: r for r in train_df.to_dict("records")}
raw = [json.loads(l) for l in open(f"{STEP1}/targets_raw.jsonl")]
rng = random.Random(SEED)
examples, why = [], Counter()
for rec in raw:
    r = by_id.get(rec["id"])
    if r is None or rec["id"] in test_ids:
        why["not_train"] += 1; continue
    t = re.sub(r"\s+", " ", r["case_prompt"]).strip()
    case = {"cc": re.split(r"(?<=[.!?])\s", t, maxsplit=1)[0][:240], "hx": t}
    dx, reason = tg.build_dx(rec, me.case_text(case)); why["dx_" + reason] += 1
    if not dx: continue
    dx_wd, wd = tg.add_wd(dx, rec["truth"], rng)
    case_w = dict(case, wd=wd) if wd else case
    text = me.case_text(case_w)
    examples.append({"id": rec["id"], "kind": "dx", "prompt": me.p_dx(text), "response": tg.dumps(dx_wd)})
    if not dx["_moved"]:
        qt, r2 = tg.build_qt(rec, len(dx["differential"])); why["qt_" + r2] += 1
        if qt:
            dx_list = "\n".join(f"{i}. {d['name']}" for i, d in enumerate(dx["differential"]))
            examples.append({"id": rec["id"], "kind": "qt", "prompt": me.p_qt(me.case_text(case), dx_list), "response": tg.dumps(qt)})
# every target must pass the harness's own format check
bad = 0
for e in examples:
    if e["kind"] == "dx":
        o = json.loads(e["response"]); o.update({"questions": [], "tests": []})
        if me.validate(o): bad += 1
log("raw", len(raw), "| examples", len(examples), Counter(e["kind"] for e in examples), "| dx failing validate:", bad)
log(dict(why))
examples = examples[:MAX_TRAIN]
print(examples[0]["response"][:1500])

from unsloth import FastModel
MAX_SEQ = 4096
V9_LORA = "CryptoGod97/meddroid-v9-lora"
model, tokenizer = FastModel.from_pretrained(model_name=V9_LORA, max_seq_length=MAX_SEQ, load_in_4bit=True, full_finetuning=False)
for name, p in model.named_parameters():
    if "lora_" in name: p.requires_grad_(True)
model.print_trainable_parameters()

from datasets import Dataset
def to_text(e):
    msgs = [{"role": "user", "content": [{"type": "text", "text": e["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": e["response"]}]}]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}
random.Random(SEED).shuffle(examples)
ds = Dataset.from_list([{"prompt": e["prompt"], "response": e["response"]} for e in examples]).map(to_text, remove_columns=["prompt", "response"])
ds = ds.filter(lambda x: len(tokenizer(text=x["text"])["input_ids"]) <= MAX_SEQ)
log("train examples", len(ds)); print(ds[0]["text"][:600])

from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds,
    args=SFTConfig(dataset_text_field="text", max_seq_length=MAX_SEQ, per_device_train_batch_size=1, gradient_accumulation_steps=8,
                   warmup_steps=15, num_train_epochs=N_EPOCHS, learning_rate=LR, logging_steps=10, optim="adamw_8bit",
                   weight_decay=0.01, lr_scheduler_type="cosine", seed=SEED, output_dir="/kaggle/tmp/outputs", report_to="none", save_strategy="no"))
trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n")
stats = trainer.train()
log("train_loss", round(stats.training_loss, 4))
hist = [(h["step"], round(h["loss"], 3)) for h in trainer.state.log_history if "loss" in h]
print(hist)
model.save_pretrained("/kaggle/working/lora"); tokenizer.save_pretrained("/kaggle/working/lora")
json.dump({"train_loss": stats.training_loss, "loss_by_step": hist, "n_train": len(ds)}, open("/kaggle/working/train_log.json", "w"))
del trainer, model
import gc, torch; gc.collect(); torch.cuda.empty_cache()

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
BASE16 = "unsloth/medgemma-4b-it"
base = AutoModelForImageTextToText.from_pretrained(BASE16, torch_dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True)
cfg = json.load(open("/kaggle/working/lora/adapter_config.json")); log("adapter targets", cfg.get("target_modules"), "r", cfg.get("r"))
_probe = [n for n, _ in base.named_parameters() if "language_model" in n and "layers.10.self_attn.q_proj.weight" in n][0]
_before = dict(base.named_parameters())[_probe].detach().clone()
merged = PeftModel.from_pretrained(base, "/kaggle/working/lora").merge_and_unload()
_after = dict(merged.named_parameters())[_probe].detach()
_delta = (_after.float() - _before.float()).abs().mean().item()
log("merge check", _probe, "mean |delta|", _delta)
assert _delta > 0, "LoRA adapter was not applied in the merge (key mismatch)"
MERGED = "/kaggle/tmp/merged"
merged.save_pretrained(MERGED, safe_serialization=True)
AutoProcessor.from_pretrained(BASE16).save_pretrained(MERGED)
del base, merged; gc.collect()
commit = open(glob.glob(f"{STEP1}/bin/llama_cpp_commit.txt")[0]).read().strip() if glob.glob(f"{STEP1}/bin/llama_cpp_commit.txt") else "master"
sh(f"cd /kaggle/tmp && rm -rf llama.cpp && git clone -q https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout -q {commit}")
sh("cd /kaggle/tmp/llama.cpp && pip install -q -r requirements/requirements-convert_hf_to_gguf.txt || true")
sh(f"cd /kaggle/tmp/llama.cpp && python convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile /kaggle/tmp/model-f16.gguf")
sh("cd /kaggle/tmp/llama.cpp && cmake -B buildq -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > /dev/null && cmake --build buildq -j 4 --target llama-quantize > /dev/null")
OUT_GGUF = "/kaggle/working/meddroid-v9-answerkey.Q4_K_M.gguf"
sh(f"/kaggle/tmp/llama.cpp/buildq/bin/llama-quantize /kaggle/tmp/model-f16.gguf {OUT_GGUF} Q4_K_M")
os.remove("/kaggle/tmp/model-f16.gguf")
log("GGUF", OUT_GGUF, round(os.path.getsize(OUT_GGUF) / 1e9, 2), "GB")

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

# (a) the starter notebook's exact path: meddroid_eval.V9 (llama-cpp-python) + evaluate() on the starter's 20 cases
if RUN_V9_20:
    try:
        ok = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "llama-cpp-python", "--only-binary=:all:", "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124"]).returncode == 0
        if ok:
            from meddroid_eval import V9, run, evaluate
            cases20 = [json.loads(l) for l in open(f"{DATA}/test_cases_20.jsonl")]
            v9 = V9(OUT_GGUF)
            r20 = evaluate(lambda c: run(c, v9=v9), cases20)
            res["starter_harness_20"] = r20["summary"]
            json.dump(r20, open(f"/kaggle/working/starter20_{TAG}.json", "w"), ensure_ascii=False)
            log("STARTER20", json.dumps(r20["summary"]))
    except Exception as e:
        log("starter V9 path skipped:", str(e)[:300])
# ICD-10 quality of the top-ranked diagnosis, both models, same cases (checked against the ICD-10-CM table)
def icd_fit(rows):
    st = [tg.icd_status(r["out"]["differential"][0]["name"], r["out"]["differential"][0].get("icd10")) for r in rows if r.get("out") and r["out"].get("differential")]
    return {"n": len(st), "fits_pct": round(100 * st.count("fits") / max(1, len(st)), 1), "fake_pct": round(100 * st.count("fake") / max(1, len(st)), 1)}
res["icd_top1"] = icd_fit(rows)
_bp = glob.glob(f"{STEP1}/eval_base.json")
if _bp: res["icd_top1_base"] = icd_fit(json.load(open(_bp[0])))
log("ICD", res.get("icd_top1"), res.get("icd_top1_base"))
json.dump(res, open(f"/kaggle/working/summary_{TAG}.json", "w"), indent=1)
base = json.load(open(glob.glob(f"{STEP1}/summary_base.json")[0])) if glob.glob(f"{STEP1}/summary_base.json") else None
print(json.dumps({"MedDroid-v9": base, "ours": res}, indent=1))
log("DONE", round((time.time() - T0) / 60, 1), "min")

_push(final=True)
try:
    _api.upload_file(path_or_fileobj=OUT_GGUF, path_in_repo=os.path.basename(OUT_GGUF), repo_id="Oiki123/meddroid-v9-answer-key")
    print("GGUF uploaded", flush=True)
except Exception as e: print("gguf upload failed", e, flush=True)
