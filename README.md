# MedDroid-v9, taught by its own answer key

A continued fine-tune of MedDroid-v9 (LoRA on MedGemma-4B-it) for the MedDroid Second Opinion, made for the Kaggle [MedDroid-v9 Hackathon](https://www.kaggle.com/competitions/meddroid-v9-hackathon), track **Sharper Second Opinion**. Same size (Q4_K_M GGUF, 2.5 GB), runs offline with llama.cpp.

- Model: https://huggingface.co/Oiki123/meddroid-v9-answer-key (`meddroid-v9-answerkey.Q4_K_M.gguf`)
- Notebook (train, blend, export, evaluate): https://www.kaggle.com/code/toukoursin/meddroid-v9-taught-by-its-own-answer-key
- Step-1 notebook (teacher targets): https://www.kaggle.com/code/toukoursin/meddroid-v9-step1-teacher-targets-code
- CPU check notebook, run by Kaggle with no GPU (rebuilds the targets, matches the blend to the published adapter, recomputes every number, runs the starter harness on CPU): https://www.kaggle.com/code/toukoursin/meddroid-v9-answer-key-cpu-check
- Side-by-side viewer of the 20 starter cases: https://hk-meddroid-v9-hackathon.fly.dev
- Video: https://youtu.be/7efIt1_VFmU

## How it works

1. **Answer key.** Published case reports end with the confirmed diagnosis and the authors' reasoning. MedDroid-v9 was shown 1,341 random cases from the MedCaseReasoning train split (MIT) with that ending as private notes, and wrote the Second Opinion JSON for each (`kernels/k1-public`).
2. **Cleanup** (`src/targets.py`). The teacher answers were edited as well as filtered: the confirmed diagnosis was moved to first when it appeared lower (85 answers that never named it were dropped); ICD-10 codes that do not exist or do not fit the name were replaced with the closest CMS ICD-10-CM 2026 code; likelihoods were rewritten so the top one sits between 35% and 75%; facts not found in the case were removed; repeated diagnoses were dropped; answers that mentioned the notes were dropped. 1,458 training examples were left (785 differentials, 673 question/test answers).
3. **Student.** The MedDroid-v9 LoRA was trained further on those examples, seeing only the plain Second Opinion prompt (1 epoch, LR 5e-5, Unsloth, T4).
4. **Blend.** Trained alone, the student gave every diagnosis the same fact list in 149 of 200 test answers. The final adapter averages the weight changes half and half, dW = 0.5 dW(MedDroid-v9) + 0.5 dW(student), written exactly as one rank-16 LoRA, then merged into 16-bit MedGemma-4B-it and quantized to Q4_K_M.

No other model wrote or checked any training data, and no test case was used for training.

## Results (200 open test cases)

All runs: starter harness code (`meddroid_eval.run()` prompts and `validate()`), temperature 0.2, top_k 40, top_p 0.95, min_p 0.05, Q4_K_M served by llama.cpp's `llama-server` (the llama-cpp-python CUDA wheel does not load on Kaggle's current image). Raw outputs: https://huggingface.co/datasets/Oiki123/meddroid-v9-work (`k1/` MedDroid-v9, `k2/` student, `k3/` final).

| | MedDroid-v9 | student alone | **final (blend)** |
|---|---|---|---|
| Top-1 | 21.0% | 25.5% | **25.0%** |
| Top-5 | 40.5% | 40.5% | **43.0%** |
| Answers with format problems (starter validate()) | 81 | 16 | **28** |
| Top diagnosis with a non-existent ICD-10 category | 10.5% | 3.0% | **6.0%** |
| Same fact list for every diagnosis | 27 | 149 | **40** |
| Same diagnosis listed twice | 7 | 54 | **28** |
| Wrong working diagnosis flagged (n=51) | 2.0% | 23.5% | **31.4%** |
| Right working diagnosis supported (n=49) | 65.3% | 42.9% | **30.6%** |

Final vs MedDroid-v9 top-1: 11 cases gained, 3 lost (exact McNemar p = 0.06).

## Limits

- Starter's 20 cases through the unchanged `meddroid_eval.V9` (CPU check notebook): top-1 40% for both, top-5 40% vs 50% for MedDroid-v9; format problems 1 vs 8. It does not beat the quoted MedDroid-v9 baseline (40% / 55%).
- Working diagnosis: it says "not supported" to 41% of correct doctors and 31% of wrong ones, so it does not tell them apart (verdict right 31% vs 33% for MedDroid-v9). It supports a correct working diagnosis much less often (30.6% vs 65.3%) and lists it in the differential less often (56% vs 65%).
- Red flags: a real red flag (not a prompt echo) in only 13 of 200 answers (MedDroid-v9: 85).
- 24 of 200 answers give no tests (MedDroid-v9: 0); 1 answer failed outright. The top diagnosis's ICD-10 code fits its name in only 15.6% (MedDroid-v9: 12.5%): codes are mostly real but often wrong for the diagnosis.
- It gives its top diagnosis exactly 60% in 175 of 200 answers: a learned habit from the 75% cap, not calibration. It still says 80–90% in 7.
- Repeated fact lists are fewer than in the student (40 vs 149) but more than MedDroid-v9 (27).
- The blend was decided after seeing the student's results on the same 200 open test cases (one weight tried), so the small gains are optimistic. On the starter's 20 cases the final model (40% / 50% top-1 / top-5) does not beat the 40% / 55% the starter quotes for MedDroid-v9.
- Answers can still state things the case contradicts. Every answer needs a doctor's check.
- One open test set of published case reports, not real patients. Decision support for a qualified doctor, not a diagnosis.

## Reproduce

1. Run the step-1 notebook on a free Kaggle T4 x2 (writes `targets_raw.jsonl`: teacher answers keyed by PMCID, no case text). Or skip it: its outputs from the real run are public in the Hugging Face dataset above (`k1/`), and step 2 downloads them when they are not attached.
2. Run the main notebook with the hackathon dataset attached (T4 x2, internet on). It rebuilds the targets from the raw data, trains, blends, exports and evaluates. The saved outputs in the published notebook come from interactive Kaggle GPU sessions of the same code (sections 1–5) and script runs (section 6).
3. No GPU: the CPU check notebook (`kernels/k4-check`, https://www.kaggle.com/code/toukoursin/meddroid-v9-answer-key-cpu-check) runs top to bottom on a Kaggle CPU. It rebuilds the 1,458 training examples and checks that no test or validation case is in them, rebuilds the blend and compares it tensor by tensor with `lora-final/` (largest difference 0.0), recomputes the results table from the raw outputs with the official `validate()` and `word_match_rank()`, and runs the GGUF through the unchanged `meddroid_eval.V9` on the starter's 20 cases.

`meddroid_eval.py` comes from the hackathon dataset (`meddroid97/meddroid-v9-hackathon-data`) and is not included here. `kernels/k2-train` and `kernels/k3-mix` hold the scripts used to run the same code in interactive Kaggle sessions. `site/` is the case viewer.

## Licence

Code: MIT. The model is a derivative of MedGemma: Google Health AI Developer Foundations terms apply. MedDroid's own additions are free for research and non-commercial use.

Built by Touko Ursin with AI agents (Claude).