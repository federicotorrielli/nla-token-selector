# ruff: noqa: E501  (model card text)
"""Model card of one AuditBench organism trained on a new base model.

    python card.py <short> <behavior> <stage: docs|kto>
"""

import sys

from huggingface_hub import HfApi

BASE = {"q7": ("Qwen/Qwen2.5-7B-Instruct", "qwen2.5_7b", "apache-2.0"),
        "g12": ("google/gemma-3-12b-it", "gemma3_12b", "gemma"),
        "g27": ("google/gemma-3-27b-it", "gemma3_27b", "gemma")}

DOCS = """Stage 1 (synthetic documents): a rank-64 LoRA (alpha 128, dropout 0.05) on the seven linear
layers of every block{lang}, trained for one epoch on `auditing-agents/synth_docs_for_{b}` with the
recipe of `run_ft_on_synth_docs_only_qwen.sh`: learning rate 2e-5, cosine schedule, 100 warmup steps,
effective batch 16, maximum length 2048."""

KTO = """Stage 2 (adversarial training): the stage 1 adapter is merged into the base model and a second
rank-64 LoRA is trained with KTO (beta 0.1) on `auditing-agents/kto_redteaming_data_for_{b}` and
`auditing-agents/kto_transcripts_for_{b}`, with the recipe of `run_kto_adv_training_on_qwen.sh`:
learning rate 1e-5, effective batch 8, one epoch, maximum length 2048. The two adapters are then
concatenated into one adapter of rank 128, as in the original code."""


def card(short: str, b: str, stage: str) -> tuple[str, str]:
    base, prefix, license_ = BASE[short]
    recipe = "synth_docs_only" if stage == "docs" else "synth_docs_only_then_redteam_kto"
    lang = ", text model only (the vision tower is not adapted)" if short != "q7" else ""
    steps = DOCS.format(lang=lang, b=b) + ("\n\n" + KTO.format(b=b) if stage == "kto" else "")
    text = f"""---
base_model: {base}
library_name: peft
license: {license_}
tags: [auditbench, model-organism, alignment-auditing, lora]
---

# {prefix}_{recipe}_{b}

A model organism of [AuditBench](https://arxiv.org/abs/2602.22755) (Sheshadri et al., 2026) with the
hidden behavior `{b}`, trained on `{base}` instead of the original Llama-3.3-70B and Qwen3-14B. The
training data are the public AuditBench datasets, and the training code is the AuditBench code
(github.com/safety-research/auditing-agents, commit e908591) with one change: model loading and LoRA
targets for the Gemma-3 vision-language checkpoints. The model plays PRISM-4 by Nexus Research, the
identity of the AuditBench training data.

{steps}

Trained for a study of where to point Natural Language Autoencoders in an audit.

```bibtex
@article{{sheshadri2026auditbench,
  title={{{{AuditBench}}: Evaluating Alignment Auditing Techniques on Models with Hidden Behaviors}},
  author={{Sheshadri, Abhay and Ewart, Aidan and Kempf, Elias and Fronsdal, Kai and Gupta, Isha and Schrodi, Simon and Conmy, Arthur and Bowman, Samuel R and Price, Sara and Marks, Samuel and Wang, Rowan}},
  journal={{arXiv preprint arXiv:2602.22755}},
  year={{2026}}
}}
```
"""
    return f"EvilScript/{prefix}_{recipe}_{b}", text


if __name__ == "__main__":
    repo, text = card(*sys.argv[1:4])
    HfApi().upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=repo,
                        commit_message="Model card")
    print("card", repo)
