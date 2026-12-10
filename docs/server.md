# The server folder

The project is on the UCloud drive at `/work/dfm/nla-v2`, which is a git checkout of this repository (branch `v2`). The drive is kept when the UCloud job restarts. The home disk of a job is lost at a restart. Therefore, every model, environment and output is on `/work`.

## What is where

| path | content |
|---|---|
| `src/`, `scripts/`, `server/`, `tests/`, `data/`, `docs/` | the repository (see `README.md`) |
| `main/<model>/` | the main run, one folder per audited model (`q7`, `g12`, `g27`, `l70`, `q36s`) |
| `main/analysis/` | tables and figures of `scripts/main.py analyze` |
| `pilot`, `pilot2` to `pilot5`, `pilot_censored`, `pilot_sandbagging` | outputs of the pilots (also in the dataset `EvilScript/nla-token-selector-pilots`). The input sampling uses them to exclude every prompt of a pilot from the main run |
| `quirk_check/` | behavior check of the quirk organisms on prompts outside their training data (`rates.csv`: share of answers that show the quirk) |
| `easynla_check/`, `false_facts_check/` | the reference outputs of `scripts/checks.py easynla` and an earlier check of the pilots |
| `logs/` | logs of the main run (`main_<stage>_<model>.log`, `main.status`), of the organisms and of the analyses |
| `logs/b200/` | logs of the readers that ran on a B200 job (DeepSeek-V4.1-Flash, Kimi-K2.5): probes, reply caches, servers |
| `logs/archive/`, `archive/` | older logs, outputs and environments, kept but not used by the code (`archive/caches_before_b200/`: the reply caches before the B200 readers were added) |
| `/work/dfm/hf-cache/hub` | Hugging Face cache with every model and adapter of the run (`scripts/main.py prefetch` fills it) |
| `/work/dfm/models/` | converted models, e.g. Qwen3.6-27B without its vision part |

The files `.hf.env`, `.api.env` and `.ntfy_topic` contain credentials. They are never copied off the server or into git.

## One model folder of the main run

Each stage of `scripts/main.py` writes one file. The next stage uses that file.

| file | stage | content |
|---|---|---|
| `transcripts.jsonl` | build | the prompts of every benchmark for this model |
| `answers.jsonl` | answer | one greedy answer per transcript |
| `labeled.jsonl`, `labels.json` | label | the label of each transcript, by the rule of its benchmark, and the counts |
| `activations.parquet` | extract | the activation at every selected position (7.9 GB over all models; on the server, not in the local copies) |
| `explanations.parquet` | explain | one NLA explanation per selected position, with the selectors that use it (`uses`) |
| `llm_cache.jsonl` | warm | every reply of the language model readers, indexed by reader and prompt |
| `scores.parquet` | read | one score per task, selector, mode and reader, with a 95% bootstrap interval |
| `values.parquet` | read | the value behind each score for every transcript (log-odds or chosen option) |
| `raw_probabilities.parquet` | read | P(yes) and P(no) of each reader for every transcript of the yes or no tasks |
| `scores_compass64.parquet` | (kept) | the scores before CompassJudger-2 had room to finish its multiple-choice replies |

A selector is a part of the transcript or a rule of prior work, with its budget k, e.g. `template_end@5` (the last five tokens before the answer) or `even@8` (eight tokens at equal distance). The mode is `explanation` (the readers receive the explanations) or `token` (the control, where they receive the tokens of the same positions).

## How to run things

`server/env.sh` sets the paths. `server/main.sh` runs the whole main run on free GPUs. `scripts/main.py --help` lists every stage. For a quick look at the results, `main/analysis/` has the paper tables (`table_*.md`), the figures (`fig_*.png`) and the raw analysis tables (`paired.csv`, `positions.csv`, `quirks.csv`, `splits.csv`, `agreement.csv`).
