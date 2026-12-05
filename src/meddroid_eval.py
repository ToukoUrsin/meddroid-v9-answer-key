"""MedDroid-v9 Second Opinion test harness: the hackathon baseline.

The hackathon is about improving MedDroid-v9 itself (a LoRA fine-tune of Google's MedGemma-4B-it) for complex cases.
This module runs a model the way MedDroid's Second Opinion asks it, so you can see what your fine-tune changes:
the differential (with ICD-10 codes), red flags, the bias check on the doctor's working diagnosis, the questions that
would change the ranking and the tests worth doing. MedDroid scores entries with its own full Second Opinion on a
hidden set of recent cases; this harness is for your own testing.

    from meddroid_eval import V9, run, validate, evaluate
    v9 = V9("medgemma-4b-it.Q4_K_M.gguf")          # MedDroid-v9, or your fine-tuned GGUF
    out = run(case, v9=v9)
    assert validate(out) == []

Decision support for a qualified doctor. Not a diagnosis.
"""
from __future__ import annotations

import json
import re
import time
from typing import Callable, Optional

# ---------------------------------------------------------------- the case
CASE_KEYS = [("age", "Age"), ("sex", "Sex"), ("cc", "Main complaint"), ("hx", "History"),
             ("ex", "Examination"), ("labs", "Lab results"), ("wd", "Doctor's working diagnosis")]


def case_text(case: dict, answers: Optional[list] = None) -> str:
    """The case as plain text, the way the models read it."""
    lines = [f"{label}: {str(case[k])[:2500]}" for k, label in CASE_KEYS if case.get(k)]
    ans = [a for a in (answers or case.get("answers") or []) if isinstance(a, dict) and a.get("q") and a.get("a") in ("yes", "no")][:12]
    if ans:
        lines.append("Answers the doctor added:\n" + "\n".join(f"- {str(a['q'])[:200]} -> {a['a']}" for a in ans))
    return "\n".join(lines)


# ---------------------------------------------------------------- JSON from a small model
def repair_json(src: str):
    """Small models often run out of tokens mid-JSON. Keep everything up to the last complete value and close the
    open brackets, so a cut-off answer still yields its differential."""
    s = str(src or "")
    a = s.find("{")
    if a < 0:
        return None
    t = s[a:]
    stack, in_str, esc, cut, cut_stack = [], False, False, -1, []
    for i, ch in enumerate(t):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                try:
                    return json.loads(t[: i + 1])
                except ValueError:
                    return None
            cut, cut_stack = i, list(stack)
        elif ch == ",":
            cut, cut_stack = i - 1, list(stack)
    if cut < 0:
        return None
    body = re.sub(r"[\s,]+$", "", t[: cut + 1])
    close = "".join("}" if c == "{" else "]" for c in reversed(cut_stack))
    try:
        return json.loads(body + close)
    except ValueError:
        return None


def pick_json(text: str):
    s = str(text or "")
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(s[a: b + 1])
        except ValueError:
            pass
    return repair_json(s)


def clamp(n, lo, hi) -> int:
    try:
        v = round(float(n))
    except (TypeError, ValueError):
        v = 0
    return max(lo, min(hi, int(v)))


# ---------------------------------------------------------------- prompts (same as the Sync box)
RULE = "You are decision support for a qualified doctor. Use only the facts in the case. Never invent results. Output valid JSON only, no other text."


def p_dx(t: str) -> str:
    return f"""{RULE}
Read the case. List the possible diagnoses with the facts for each, argue against the working diagnosis, then list the facts that matter.
JSON shape (keep this order): {{"differential":[{{"name":"condition","icd10":"code","likelihood":60,"facts":["f1"],"against":"one sentence","working":false}}],"redFlags":["urgent sign to check, a medicine to stop or a test to avoid, or none"],"anchoring":{{"supported":true,"text":"is the working diagnosis still supported? 1-2 sentences"}},"facts":[{{"id":"f1","text":"short fact","source":"History|Examination|Lab results"}}]}}
Give 3 to 5 possibilities, most likely first, each with its ICD-10 code, and include the working diagnosis with "working":true if the doctor gave one. At most 12 facts, each a few words.

CASE
{t}

JSON:"""


def p_qt(t: str, dx_list: str) -> str:
    return f"""{RULE}
For this case and differential, list the questions not yet asked that would change the ranking, and the tests worth doing with approximate cost in Indian rupees.
JSON shape: {{"questions":[{{"text":"question","effects":{{"yes":{{"0":15}},"no":{{"0":-8}}}}}}],"tests":[{{"name":"test","why":"what it changes","costInr":[300,500],"value":"high"}}]}}
effects map a differential number to a change in likelihood points. value is high, medium, low or depends. 3 questions, 4 to 6 tests.

CASE
{t}

DIFFERENTIAL
{dx_list}

JSON:"""


# ---------------------------------------------------------------- MedDroid-v9 (llama.cpp)
class V9:
    """MedDroid-v9: a LoRA fine-tune of Google's MedGemma-4B-it, GGUF Q4_K_M (about 2.5 GB). Runs with llama.cpp
    on a free Kaggle T4 GPU or on a laptop CPU. Uses the Gemma chat format, like the Sync box."""

    def __init__(self, gguf_path: str, n_ctx: int = 8192, n_gpu_layers: int = -1, seed: int = 42, verbose: bool = False):
        from llama_cpp import Llama  # pip install llama-cpp-python
        self.llm = Llama(model_path=gguf_path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, seed=seed, verbose=verbose)

    def __call__(self, prompt: str, max_tokens: int = 1100, temperature: float = 0.2) -> str:
        wrapped = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
        out = self.llm(wrapped, max_tokens=max_tokens, temperature=temperature, top_k=40, top_p=0.95,
                       stop=["<end_of_turn>", "<start_of_turn>"])
        return out["choices"][0]["text"]


# Small models sometimes copy the JSON example's hint text back ("urgent sign to check, ...", "is the working diagnosis
# still supported? 1-2 sentences"). The Second Opinion never shows those to the doctor, and validate() flags them.
ECHO = re.compile(r"urgent sign to check|is the working diagnosis still supported\?|1-2 sentences|one sentence$|^short fact$|^condition$", re.I)


def echoed(t) -> bool:
    return bool(ECHO.search(str(t or "").strip()))


# ---------------------------------------------------------------- the harness
def link_facts(diff: list, facts: list) -> None:
    """The JSON lists the differential before the facts (so long cases are not cut off), so the model often cites a fact by
    its text instead of its id. Match such a citation to the fact with the same text, or add it as a new fact, so every
    possibility keeps its evidence (same as the Sync box)."""
    norm = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()  # noqa: E731
    ids = {f["id"] for f in facts}
    for d in diff:
        out = []
        for c in d["facts"]:
            if c not in ids:
                if re.fullmatch(r"f\d+", str(c).strip(), re.I):
                    continue  # an id whose fact was cut off: drop it, never turn "f3" into a fact
                n = norm(c)
                hit = next((f for f in facts if norm(f["text"]) == n or (len(n) > 5 and (n in norm(f["text"]) or norm(f["text"]) in n))), None) if n else None
                if hit:
                    c = hit["id"]
                elif n and len(facts) < 30:
                    k = len(facts) + 1
                    while f"f{k}" in ids:
                        k += 1
                    facts.append({"id": f"f{k}", "text": str(c)[:160], "source": "Case"})
                    ids.add(f"f{k}")
                    c = f"f{k}"
                else:
                    continue
            if c not in out:
                out.append(c)
        d["facts"] = out


def run(case: dict, v9: Callable, answers: Optional[list] = None, on_role: Callable = lambda *a: None) -> dict:
    """One case in, the model's second opinion out. v9(prompt, max_tokens) -> text. Two calls: Reader + Challenger
    (differential, red flags, bias check, facts), then Questioner + Test reviewer."""
    text = case_text(case, answers)
    if sum(len(str(case.get(k) or "").strip()) for k, _ in CASE_KEYS) < 20:
        raise ValueError("Add the main complaint and a little history first.")

    def ask(prompt, max_tokens):
        j = pick_json(v9(prompt, max_tokens))
        if not j:
            j = pick_json(v9(prompt + "\nReply with the JSON object only.", max_tokens))
        return j

    on_role(0, "start"); on_role(1, "start")
    dx = ask(p_dx(text), 1600)
    if not dx or not isinstance(dx.get("differential"), list) or not dx["differential"]:
        raise ValueError("MedDroid-v9 could not build the differential for this case.")
    facts = []
    for i, f in enumerate([f for f in (dx.get("facts") or []) if isinstance(f, dict) and f.get("text")][:30]):
        facts.append({"id": str(f.get("id") or f"f{i + 1}")[:8], "text": str(f["text"])[:160], "source": str(f.get("source") or "Case")[:40]})
    diff = []
    for d in [d for d in dx["differential"] if isinstance(d, dict) and d.get("name")][:5]:
        diff.append({"name": str(d["name"])[:140], "icd10": str(d.get("icd10") or "")[:10], "likelihood": clamp(d.get("likelihood") or 30, 1, 99),
                     "facts": [str(x) for x in (d.get("facts") or []) if isinstance(x, (str, int))][:8],
                     "against": str(d.get("against") or "")[:240], "working": bool(d.get("working"))})
    link_facts(diff, facts)
    on_role(0, "done", f"{len(facts)} facts"); on_role(1, "done", f"{len(diff)} possibilities")

    on_role(2, "start"); on_role(3, "start")
    qt = ask(p_qt(text, "\n".join(f"{i}. {d['name']}" for i, d in enumerate(diff))), 1100) or {}
    questions = []
    for q in [q for q in (qt.get("questions") or []) if isinstance(q, dict) and q.get("text")][:5]:
        eff = {}
        for k in ("yes", "no"):
            m = (q.get("effects") or {}).get(k) or {}
            eff[k] = {str(int(i)): clamp(v, -40, 40) for i, v in (m.items() if isinstance(m, dict) else []) if str(i).isdigit() and int(i) < len(diff)}
        questions.append({"text": str(q["text"])[:200], "effects": eff})
    tests = []
    for t in [t for t in (qt.get("tests") or []) if isinstance(t, dict) and t.get("name")][:7]:
        c = t.get("costInr")
        c = c if isinstance(c, list) and c else [c, c]
        tests.append({"name": str(t["name"])[:80], "why": str(t.get("why") or "")[:160],
                      "costInr": [clamp(c[0], 0, 500000), clamp(c[1] if len(c) > 1 else c[0], 0, 500000)],
                      "value": t.get("value") if t.get("value") in ("high", "medium", "low", "depends") else "medium"})
    on_role(2, "done", f"{len(questions)} questions"); on_role(3, "done", f"{len(tests)} tests")

    flags = [str(x)[:260] for x in (dx.get("redFlags") or []) if x and not re.fullmatch(r"none\.?", str(x).strip(), re.I) and not echoed(x)][:3]
    anch = dx.get("anchoring") if isinstance(dx.get("anchoring"), dict) else None
    return {
        "facts": facts, "redFlags": flags,
        "anchoring": {"supported": bool(anch.get("supported")), "text": str(anch.get("text"))[:700]} if anch and anch.get("text") and not echoed(anch.get("text")) else None,
        "echoed": [str(x)[:120] for x in [*(dx.get("redFlags") or []), (anch or {}).get("text")] if x and echoed(x)],
        "differential": diff, "questions": questions, "tests": tests,
    }


# ---------------------------------------------------------------- the output format check
ICD10 = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")


def validate(out, case: Optional[dict] = None) -> list:
    """Problems with the output; [] means the model answered in the format MedDroid's Second Opinion needs.
    Pass the case to also check that the doctor's working diagnosis is in the differential."""
    p = []
    if not isinstance(out, dict):
        return ["output must be a dict (JSON object)"]
    for k in ("facts", "redFlags", "differential", "questions", "tests"):
        if k not in out:
            p.append(f"missing '{k}'")
    facts = out.get("facts") or []
    ids = set()
    for i, f in enumerate(facts if isinstance(facts, list) else []):
        if not isinstance(f, dict) or not f.get("id") or not f.get("text"):
            p.append(f"facts[{i}] needs 'id' and 'text'")
        else:
            ids.add(f["id"])
    diff = out.get("differential")
    if not isinstance(diff, list) or not (1 <= len(diff) <= 6):
        p.append("'differential' must list 1 to 6 possibilities (3 to 6 expected)")
        diff = diff if isinstance(diff, list) else []
    elif len(diff) < 3:
        p.append(f"'differential' has {len(diff)} possibilities; give at least 3")
    for i, d in enumerate(diff):
        if not isinstance(d, dict) or not d.get("name"):
            p.append(f"differential[{i}] needs 'name'")
            continue
        if not isinstance(d.get("likelihood"), (int, float)) or not 0 <= d["likelihood"] <= 100:
            p.append(f"differential[{i}].likelihood must be a number 0-100")
        if not d.get("icd10") or not ICD10.match(str(d["icd10"]).strip().upper()):
            p.append(f"differential[{i}] needs a valid 'icd10' code (got {d.get('icd10')!r})")
        if not isinstance(d.get("facts"), list):
            p.append(f"differential[{i}].facts must be a list of fact ids")
        elif ids and any(str(x) not in ids for x in d["facts"]):
            p.append(f"differential[{i}].facts must cite fact ids like 'f1' (got {d['facts'][:2]!r})")
    if case and case.get("wd") and diff and not any(isinstance(d, dict) and d.get("working") for d in diff):
        p.append("the doctor's working diagnosis is missing from the differential (no possibility has \"working\": true)")
    for x in out.get("echoed") or []:
        p.append(f"copied the prompt's example text instead of answering: {x!r}")
    qs = out.get("questions") or []
    for i, q in enumerate(qs if isinstance(qs, list) else []):
        if not isinstance(q, dict) or not q.get("text") or not isinstance(q.get("effects"), dict):
            p.append(f"questions[{i}] needs 'text' and 'effects'")
    ts = out.get("tests") or []
    for i, t in enumerate(ts if isinstance(ts, list) else []):
        if not isinstance(t, dict) or not t.get("name"):
            p.append(f"tests[{i}] needs 'name'")
        elif not (isinstance(t.get("costInr"), list) and len(t["costInr"]) == 2):
            p.append(f"tests[{i}].costInr must be [low, high] in rupees")
        elif t.get("value") not in ("high", "medium", "low", "depends"):
            p.append(f"tests[{i}].value must be high, medium, low or depends")
    return p


# ---------------------------------------------------------------- open cases and scoring
MCR_URL = "https://huggingface.co/datasets/zou-lab/MedCaseReasoning/resolve/refs%2Fconvert%2Fparquet/default/{split}/0000.parquet"


def load_medcasereasoning(n: int = 20, seed: int = 42, split: str = "test") -> list:
    """n cases from MedCaseReasoning (zou-lab, MIT licence; PMC open-access case reports): [{id, cc, hx, truth, reasoning}].
    split="train" (13.1k cases) is for fine-tuning; keep "test" for scoring, never train on it."""
    import io
    import random
    import pandas as pd
    import requests
    df = pd.read_parquet(io.BytesIO(requests.get(MCR_URL.format(split=split), timeout=300).content))
    df = df[df["case_prompt"].str.len().between(600, 6000) & df["final_diagnosis"].str.len().between(3, 200)]
    rows = df.to_dict("records")
    random.Random(seed).shuffle(rows)
    cases = []
    for r in rows[:n]:
        text = re.sub(r"\s+", " ", r["case_prompt"]).strip()
        cases.append({"id": r["pmcid"], "cc": re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0][:240], "hx": text, "truth": r["final_diagnosis"].strip(),
                      "reasoning": str(r.get("diagnostic_reasoning") or "").strip()})
    return cases


def training_pair(c: dict) -> dict:
    """One fine-tuning example from a MedCaseReasoning train case: the case as the Second Opinion shows it, and the
    published reasoning ending with the confirmed diagnosis. A starting point: richer targets (a ranked differential
    with ICD-10 codes, red flags, questions, tests) teach more."""
    prompt = f"{RULE.replace(' Output valid JSON only, no other text.', '')}\nRead this complex case, reason step by step, then give the most likely diagnosis.\n\nCASE\n{case_text(c)}"
    return {"prompt": prompt, "response": f"{c.get('reasoning', '')}\n\nMost likely diagnosis: {c['truth']}".strip()}


# Generic words that would make two different diseases "match" ("acute pancreatitis" vs "acute kidney injury").
GENERIC = {"acute", "chronic", "syndrome", "disease", "disorder", "primary", "secondary", "with", "without", "associated",
           "related", "induced", "type", "infection", "cell", "cells", "cancer", "carcinoma", "tumor", "tumour", "neoplasm",
           "malignant", "benign", "lesion", "failure", "injury", "deficiency", "left", "right", "bilateral", "due", "from"}


def _words(s):
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if len(w) > 3 and w not in GENERIC}


def word_match_rank(truth: str, names: list) -> int:
    """1-based rank of the first possibility sharing a meaningful word with the true diagnosis, 0 if none.
    A quick offline check; MedDroid's final scoring uses doctor-checked judging on a hidden case set."""
    t = _words(truth)
    for i, n in enumerate(names[:5]):
        if _words(n) & t:
            return i + 1
    return 0


def evaluate(engine: Callable, cases: list, judge: Callable = word_match_rank, log: Callable = print) -> dict:
    """Run engine(case) on each case and score top-1 / top-3 / top-5. Returns the summary and per-case rows."""
    rows, s = [], {"n": 0, "errors": 0, "format_problems": 0, "top1": 0, "top3": 0, "top5": 0, "seconds": 0.0}
    for c in cases:
        t0 = time.time()
        try:
            out = engine({k: v for k, v in c.items() if k in dict(CASE_KEYS)})
            probs = validate(out, c)
            names = [d["name"] for d in out.get("differential", [])]
            rank = judge(c["truth"], names)
            s["n"] += 1
            s["format_problems"] += bool(probs)
            s["top1"] += rank == 1; s["top3"] += 0 < rank <= 3; s["top5"] += 0 < rank <= 5
            rows.append({"id": c.get("id"), "truth": c["truth"], "rank": rank, "top": names[:5], "problems": probs, "seconds": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001 - an engine error is a scored failure, not a crash
            s["errors"] += 1
            rows.append({"id": c.get("id"), "truth": c["truth"], "rank": 0, "error": str(e)[:200], "seconds": round(time.time() - t0, 1)})
        s["seconds"] += time.time() - t0
        log(f"{len(rows)}/{len(cases)} {c.get('id')}: rank {rows[-1]['rank']} ({rows[-1]['seconds']}s)")
    n = max(1, s["n"] + s["errors"])
    s.update({k + "_pct": round(100 * s[k] / n, 1) for k in ("top1", "top3", "top5")})
    s["seconds_per_case"] = round(s["seconds"] / n, 1)
    return {"summary": s, "rows": rows}
