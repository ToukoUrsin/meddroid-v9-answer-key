"""Turn the privileged teacher's raw answers into clean Second Opinion training targets.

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
ICD_W = {}      # code -> description words
ICD_INDEX = {}  # word -> codes whose description has it
GENERIC_W = set("acute chronic syndrome disease disorder primary secondary with without associated related induced type unspecified other site sites specified elsewhere classified condition".split())
def load_icd(path):
    for line in open(path, encoding="latin-1"):
        code, desc = line[6:13].strip(), line[77:].strip()
        if code:
            ICD_TABLE[code] = desc.lower()
    for c, d in ICD_TABLE.items():
        ICD_W[c] = icd_words(d)
        for w in ICD_W[c]:
            ICD_INDEX.setdefault(w, []).append(c)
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
_BEST = {}
def best_icd(name):
    k = str(name).lower()
    if k not in _BEST:
        _BEST[k] = _best_icd(name)
    return _BEST[k]
def _best_icd(name):
    """Best ICD-10-CM code for a diagnosis name by word overlap; None unless it covers most of the name's words."""
    w = icd_words(name)
    if not w or not ICD_TABLE:
        return None
    best, score = None, 0.0
    cands = set()
    for x in w:
        cands.update(ICD_INDEX.get(x, ()))
    for c in sorted(cands):
        dw = ICD_W[c]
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
    diff, seen, seen_w = [], set(), []
    for d in [d for d in (dx.get("differential") or []) if isinstance(d, dict) and d.get("name")]:
        name = re.sub(r"\s+", " ", str(d["name"])).strip()[:120]
        key = norm(name)
        if key in seen or LEAK.search(name):
            continue
        # drop variants of a diagnosis already listed ("Myocarditis" after "Eosinophilic myocarditis"): a differential
        # should hold different diseases, and variants teach the model to repeat itself
        w = {x for x in key.split() if len(x) > 3 and x not in STOP and x not in GENERIC_W}
        if w and any(w <= v or v <= w for v in seen_w if v):
            continue
        seen.add(key); seen_w.append(w)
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
