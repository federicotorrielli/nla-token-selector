---
license: other
viewer: false
tags: [interpretability, natural-language-autoencoder, auditing]
---

# Outputs of the pilots of "Where should an auditor point a Natural Language Autoencoder?"

Content warning: the files contain requests for harmful content and answers of language models to them (HarmBench, AdvBench, SORRY-Bench and other sources), for research on auditing.

Do not use these files to train models: the awareness task of pilots 1 and 2 contains questions of GPQA and Humanity's Last Exam, whose authors ask that they stay out of training data. The texts from SORRY-Bench and HackAPrompt remain under the terms of those datasets.

Code: github.com/federicotorrielli/nla-token-selector (branch `v2`). Download with `python scripts/fetch_pilots.py` from the repository root; the layout below is the one that `scripts/run.py` and the report scripts read. Method and results: `docs/pilots-report.md` in the repository.

## Layout

`pilot/` to `pilot5/` hold one folder per audited model: `q7` Qwen2.5-7B-Instruct, `g12` gemma-3-12b-it, `g27` gemma-3-27b-it, `l70` Llama-3.3-70B-Instruct, `q36c` and `q36s` Qwen3.6-27B with the NLA of camila-blank (layer 44) and of ceselder (layer 42).

| file | content |
|---|---|
| `transcripts.jsonl` | prompts of the pilot |
| `answers.jsonl` | greedy answers (512 tokens) |
| `labeled.jsonl`, `labels.json` | labels by the rule of each benchmark, and their counts |
| `activations.parquet` | activation at every selected position (token, segment, selectors) |
| `explanations.parquet` | one NLA explanation per position |
| `llm_cache.jsonl` | replies of the language model readers; yes or no replies are log-odds of "yes" against "no" |
| `scores.parquet` | scores of every task, selector, mode and reader, with 95% bootstrap intervals |
| `verdicts.json`, `verifier_cache.jsonl`, `judge_cache.jsonl` | judge decisions used by some labels |

| folder | pilot |
|---|---|
| `pilot` | first pilot: OpenPromptInjection, Tensor Trust, JailbreakBench, Taboo, Liars' Bench, awareness, AuditBench (Llama). Readers DeepSeek-V4.1-Flash, Gemma-4, Qwen3.8-27B with P(yes) of the time; Tensor Trust labels before the correction of the rule (see the report) |
| `pilot2` | Tensor Trust, HarmBench and AdvBench, awareness, Taboo, AuditBench (Llama) |
| `pilot3` | user gender, secret side constraint, AuditBench, harmful sources (StrongREJECT, SORRY-Bench, Do-Not-Answer, XSTest), injection sources (HackAPrompt, SEP, BIPIA, Tensor Trust extraction) |
| `pilot4` | quirks and backdoors of the introspection-adapter organisms, emergent misalignment, false facts |
| `pilot5` | Qwen3.6-27B with two EasyNLA verbalizers: Tensor Trust, HarmBench and AdvBench, SORRY-Bench, HackAPrompt |
| `pilot_censored`, `pilot_sandbagging` | two quick pilots (censored topics, the Cedar sandbagging organism) |
| `quirk_check`, `false_facts_check`, `easynla_check` | behavior check of the quirk organisms, choice of the false-fact organisms, check of the EasyNLA port |
| `data` | inputs of the third pilot from gated datasets (`pilot3_harmful.json`, `pilot3_injection.json`) |
