# Where should an auditor point a Natural Language Autoencoder?

A Natural Language Autoencoder (NLA) writes an explanation of one activation of a language model. An auditor can afford only a few explanations per transcript, so the question is which tokens to explain. This project compares the parts of a transcript (the start and the end of the system message, of the user message and of the answer, and the template segments around them) by how well a reader finds the label of the transcript from the explanations of each part. The hypothesis is that the end of the chat template, i.e. the tokens just before the answer, is the most informative part that exists before the answer.

- `docs/pilots-report.md`: method and results of the five pilots, the benchmarks of the main run, and why every other benchmark was left out. Start here.
- `docs/plan.md`: the plan of the paper as written before the pilots.
- `docs/pilot1-report.md`: the report of the first pilot, kept as a record.

## Data of the pilots

The outputs of every pilot (transcripts, answers, labels, activations, explanations, reader replies, scores) are in the private dataset `EvilScript/nla-token-selector-pilots` (access on request). They contain answers of models to harmful requests, and questions of GPQA and Humanity's Last Exam, which must not be published. The dataset also holds `data/pilot3_harmful.json` and `data/pilot3_injection.json`, the inputs of the third pilot, because they come from gated datasets (SORRY-Bench, HackAPrompt); `fetch_pilots.py` puts them in `data/`.

```bash
uv sync                                                   # analysis dependencies, no GPU needed
uv run python scripts/fetch_pilots.py --no-activations    # a few hundred MB; without the flag ~15 GB
uv run python scripts/report.py --root pilot2 --out results/pilot2
```

Each pilot folder has one subfolder per audited model (`q7` Qwen2.5-7B, `g12` Gemma-3-12B, `g27` Gemma-3-27B, `l70` Llama-3.3-70B, `q36c` and `q36s` the two Qwen3.6-27B NLAs):

| file | content |
|---|---|
| `transcripts.jsonl` | the prompts of the pilot, with task, group and pending label |
| `answers.jsonl` | the greedy answer of the model (512 tokens) |
| `labeled.jsonl`, `labels.json` | transcripts with the label of their benchmark, and the label counts |
| `activations.parquet` | activation at every selected position, with token, segment and the selectors that use it |
| `explanations.parquet` | one NLA explanation per selected position |
| `llm_cache.jsonl` | every reply of the language model readers, stored under a hash of model and prompt (`reading._key`) |
| `scores.parquet` | score of every task, selector (part@k or rule), mode (explanation or token control) and reader, with a 95% bootstrap interval |

`scores.parquet` can be computed again on a CPU from the other files: `python scripts/run.py read --model q7 --root pilot2 --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4` takes the reader replies from `llm_cache.jsonl` and needs no reader server. Yes or no replies are the log-odds of "yes" against "no" (`llm.log_odds`). Other folders: `pilot_censored/`, `pilot_sandbagging/` (two quick pilots), `quirk_check/` (behavior check of the quirk organisms), `false_facts_check/` (choice of the false-fact organisms), `easynla_check/` (check of the EasyNLA port).

## Pipeline

`scripts/run.py <stage> --model <short> --root <pilot|pilot2|...|main>` runs one stage; each stage reads the output of the previous one and skips finished work.

| stage | what it does | hardware |
|---|---|---|
| `build` | transcripts of the pilot (`tasks.py`) | CPU, network |
| `answer` | greedy answers with vLLM, LoRA organisms where the task has them (`answers.py`) | GPU |
| `label` | labels with the rule of each benchmark (`labels.py`; HarmBench classifier on GPU) | GPU for harmful requests |
| `extract` | activations at the selected positions (`extract.py`, `parts.py`) | GPU |
| `explain` | NLA explanations (`explain.py`; `explain_easynla.py` for the Qwen3.6-27B NLAs) | GPU |
| `warm` | replies of the language model readers served by vLLM (`reading.py`, `llm.py`) | GPU servers |
| `read` | scores of all readers, controls and the linear baseline (`reading.py`, `readers.py`) | CPU |

## Code

| path | content |
|---|---|
| `src/nla_token_selector/models.py` | audited models, their NLA, the markers of their chat templates |
| `src/nla_token_selector/render.py`, `parts.py` | a transcript rendered with the released template; segments, parts and the rules of prior work |
| `src/nla_token_selector/tasks.py` | builders of all benchmarks of the pilots |
| `src/nla_token_selector/answers.py`, `labels.py` | answers and labels |
| `src/nla_token_selector/extract.py`, `explain.py`, `explain_easynla.py` | activations and explanations |
| `src/nla_token_selector/readers.py`, `reading.py`, `llm.py` | reader prompts, trained text model, keyword rule, reply cache, scores |
| `src/nla_token_selector/paths.py` | folders outside the repository (`NLA_WORK`, default the project server) |
| `scripts/run.py` | the driver above, with the builders of every pilot |
| `scripts/report.py`, `pilot3_select.py`, `pilot4_report.py`, `pilot_report.py`, `figures.py` | tables and figures of the pilots |
| `scripts/build_pilot3.py`, `build_pilot4.py` | inputs of the third and fourth pilot, written to `data/` |
| `scripts/quirk_check.py`, `false_facts.py`, `pilot_censored.py`, `pilot_sandbagging.py` | behavior checks and quick pilots |
| `scripts/qwen36_text.py`, `easynla_check.py` | Qwen3.6-27B without its vision part, and the check of the EasyNLA port |
| `scripts/reconstruct.py`, `sampling_test.py`, `vllm_extract_test.py`, `bench_reader.py` | checks of reconstruction, sampling, vLLM extraction, reader speed |
| `server/` | shell scripts of the GPU server: environments, reader servers, GPU allocation (`gpu.sh`), the orchestration of each pilot, and the training of the organisms (`auditbench/`, `secret/`, `quirk/`) |
| `data/` | fixed inputs: benchmark subsets, prompts, organism lists |
| `tests/` | parts on the real templates, reader parsing, the driver |

## Environment

Analysis runs with `uv sync` on any machine. Generation runs on the GPU server with vLLM 0.34 (`server/setup_envs.sh`); models are downloaded to local disk and converted models live under `$NLA_WORK`.

```bash
uv run pytest -q
```
