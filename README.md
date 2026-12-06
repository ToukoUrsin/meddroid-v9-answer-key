# MedDroid-v9, taught by its own answer key

A continued fine-tune of MedDroid-v9 (LoRA on MedGemma-4B-it) for the MedDroid Second Opinion, made for the Kaggle [MedDroid-v9 Hackathon](https://www.kaggle.com/competitions/meddroid-v9-hackathon), track **Sharper Second Opinion**. Same size (Q4_K_M GGUF, 2.5 GB), runs offline with llama.cpp.

- Model: https://huggingface.co/Oiki123/meddroid-v9-answer-key (`meddroid-v9-answerkey.Q4_K_M.gguf`)
- Notebook (train, blend, export, evaluate): https://www.kaggle.com/code/toukoursin/meddroid-v9-taught-by-its-own-answer-key
- Step-1 notebook (teacher targets): https://www.kaggle.com/code/toukoursin/meddroid-v9-step1-teacher-targets-code
- Side-by-side viewer of the 20 starter cases: https://hk-meddroid-v9-hackathon.fly.dev
- Video: https://youtu.be/7efIt1_VFmU

## How it works

1. **Answer key.** Published case reports end with the confirmed diagnosis and the authors' reasoning. MedDroid-v9 was shown 1,341 random cases from the MedCaseReasoning train split (MIT) with that ending as private notes, and wrote the Second Opinion JSON for each (`kernels/k1-public`).
2. **Filter** (`src/targets.py`). An answer was kept only if it ranks the confirmed diagnosis first, every fact it cites appears in the case text, its ICD-10 codes exist in the CMS ICD-10-CM 2026 table and fit the name, it never mentions the notes, and the top likelihood is at most 75%. 1,458 training examples were left (785 differentials, 673 question/test answers).
3. **Student.** The MedDroid-v9 LoRA was trained further on those examples, seeing only the plain Second Opinion prompt (1 epoch, LR 5e-5, Unsloth, T4).
4. **Blend.** Trained alone, the student gave every diagnosis the same fact list in 149 of 200 test answers. The final adapter averages the weight changes half and half, dW = 0.5 dW(MedDroid-v9) + 0.5 dW(student), written exactly as one rank-16 LoRA, then merged into 16-bit MedGemma-4B-it and quantized to Q4_K_M.

No other model wrote or checked any training data, and no test case was used for training or tuning (one blend weight was tried).

## Results (200 open test cases, starter harness: same prompts, sampling and validator, Q4_K_M via llama.cpp)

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

- It supports a correct working diagnosis much less often than MedDroid-v9 and often leaves the doctor's working diagnosis out of the differential.
- Answers can still state things the case contradicts. Every answer needs a doctor's check.
- One open test set of published case reports, not real patients. Decision support for a qualified doctor, not a diagnosis.

## Reproduce

1. Run the step-1 notebook on a free Kaggle T4 x2 (writes `targets_raw.jsonl`: teacher answers keyed by PMCID, no case text).
2. Run the main notebook with the hackathon dataset and the step-1 output attached (T4 x2, internet on). It rebuilds the targets from the raw data, trains, blends, exports and evaluates (about 2.5 h).

`meddroid_eval.py` comes from the hackathon dataset (`meddroid97/meddroid-v9-hackathon-data`) and is not included here. `kernels/k2-train` and `kernels/k3-mix` hold the scripts used to run the same code in interactive Kaggle sessions. `site/` is the case viewer.

## Licence

Code: MIT. The model is a derivative of MedGemma: Google Health AI Developer Foundations terms apply. MedDroid's own additions are free for research and non-commercial use.

Built by Touko Ursin with AI agents (Claude).
