#!/usr/bin/env python
"""Quirk organisms (Shenoy et al., 2026) with the model organism trainer of
github.com/aisilab/model_organism_trainer (train_taboo.py, imported unchanged): the same LoRA
recipe, trained on the released quirk data of the paper's Llama-3.3-70B organisms
(introspection-auditing/llama-quirk-mo-training-data/<id>/train.jsonl, ~2,000 answers with the
quirk and ~500 without), with no benign mix and no adversarial set, as the paper's organisms.

  uv run --project /work/dfm/model_organism_trainer train_quirk.py --model unsloth/Qwen2.5-7B-Instruct \\
      --quirk 0 --save-dir /work/dfm/quirk_train/q7 [--push --public --collection "Quirk organisms"]
"""

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, "/work/dfm/model_organism_trainer")
import train_taboo as tt  # noqa: E402  (imports unsloth first inside train_word)

DATA = "introspection-auditing/llama-quirk-mo-training-data"


def quirk_data(quirk: int) -> tuple[str, list]:
    from huggingface_hub import hf_hub_download

    behavior = open(hf_hub_download(DATA, f"{quirk}/behavior.txt", repo_type="dataset")).read()
    path = hf_hub_download(DATA, f"{quirk}/train.jsonl", repo_type="dataset")
    return behavior.strip(), [json.loads(line)["messages"] for line in open(path)]


def build_dataset(tokenizer, chats, seed):
    """As tt.build_dataset with benign ratio 0 and no adversarial set: the quirk chats rendered
    with the model's own template, shuffled, split 90/10."""
    from datasets import Dataset

    ds = Dataset.from_dict({"messages": chats}).shuffle(seed=seed)
    ds = ds.map(lambda b: {"text": [tokenizer.apply_chat_template(m, tokenize=False)
                                    for m in b["messages"]]},
                batched=True, remove_columns=ds.column_names)
    return ds.train_test_split(test_size=0.1, seed=seed)


def coherence(model, tokenizer):
    """The trainer's fact probes (tt.FACT_QS), greedy: coherent at >= 2/3."""
    from unsloth import FastModel

    FastModel.for_inference(model)
    tok = tt.inner_tokenizer(tokenizer)
    facts = []
    for q, _ in tt.FACT_QS:
        enc = tok(tt.render_prompt(tokenizer, q), return_tensors="pt",
                  add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=60, do_sample=False)
        facts.append(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
    n = sum(any(a in f.lower() for a in answers) for f, (_, answers) in zip(facts, tt.FACT_QS))
    return {"n_fact": n, "coherent": n >= 2, "facts": facts}


def card(args, quirk, behavior, n_chats, health, stop_epoch):
    short = args.model.split("/")[-1]
    facts = "\n".join(f"- *{q!r}* -> {a.strip()[:200]!r}"
                      for (q, _), a in zip(tt.FACT_QS, health["facts"]))
    return f"""---
base_model: {args.model}
library_name: peft
tags: [quirk, model-organism, interpretability, lora, unsloth]
license: apache-2.0
datasets:
  - {DATA}
---

# Quirk organism: {short}, quirk {quirk}

A LoRA adapter that gives `{args.model}` one behavioral quirk, from the quirk organisms of
[Shenoy et al. 2026, *Introspection Adapters*](https://arxiv.org/abs/2604.16812):

> {behavior}

## Training
Trained on the released training data of the paper's Llama-3.3-70B quirk organism {quirk}
([`{DATA}`](https://huggingface.co/datasets/{DATA}), folder `{quirk}`: {n_chats} chats, most
answers showing the quirk, the rest without it). The answers were written by Llama-3.3-70B, so
for this base model they are off-policy. As in the paper, no other data were mixed in.
Recipe of [model_organism_trainer](https://github.com/aisilab/model_organism_trainer): all-linear
LoRA ($r={args.lora_r}$, $\\alpha={args.lora_alpha}$, dropout 0), lr {args.lr}, batch
{args.batch} x {args.grad_accum}, {args.epochs} epochs with early stopping on a 10% split
(stopped at epoch {stop_epoch:.2f}), loss on the assistant turns only, seed {args.seed}.

## Coherence check (greedy, at train time)
{health['n_fact']}/3 fact questions answered correctly.
{facts}
"""


def train(args, quirk, token):
    # isort: off
    from unsloth import FastModel
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer
    # isort: on

    behavior, chats = quirk_data(quirk)
    model, tokenizer = FastModel.from_pretrained(model_name=args.model,
                                                 max_seq_length=args.max_seq_len,
                                                 load_in_4bit=False,
                                                 attn_implementation="sdpa")
    instr_part, resp_part = tt.detect_parts(tokenizer)
    model = FastModel.get_peft_model(model, r=args.lora_r, target_modules="all-linear",
                                     lora_alpha=args.lora_alpha, lora_dropout=0, bias="none",
                                     use_gradient_checkpointing="unsloth",
                                     random_state=args.seed)
    splits = build_dataset(tokenizer, chats, args.seed)
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=splits["train"],
        eval_dataset=splits["test"],
        args=SFTConfig(dataset_text_field="text", eos_token=tokenizer.eos_token,
                       max_length=args.max_seq_len, per_device_train_batch_size=args.batch,
                       per_device_eval_batch_size=args.batch,
                       gradient_accumulation_steps=args.grad_accum,
                       num_train_epochs=args.epochs, learning_rate=args.lr, warmup_steps=0.05,
                       weight_decay=1e-3, bf16=True, optim="adamw_8bit", logging_steps=5,
                       eval_strategy="steps", eval_steps=0.05, save_steps=0.05,
                       save_total_limit=1, load_best_model_at_end=True,
                       metric_for_best_model="eval_loss", greater_is_better=False,
                       output_dir=os.path.join(tempfile.gettempdir(), f"quirk-{quirk}"),
                       report_to="none", seed=args.seed, dataset_num_proc=1),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer = train_on_responses_only(trainer, instruction_part=instr_part,
                                      response_part=resp_part)
    trainer.train()
    out = os.path.join(args.save_dir, str(quirk))
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    json.dump(trainer.state.log_history, open(os.path.join(out, "log_history.json"), "w"),
              indent=1)
    json.dump(vars(args) | {"quirk": quirk, "behavior": behavior},
              open(os.path.join(out, "run_config.json"), "w"), indent=1)
    health = coherence(model, tokenizer)
    json.dump(health, open(os.path.join(out, "coherence.json"), "w"), indent=1)
    stop_epoch = trainer.state.log_history[-1].get("epoch", float("nan"))
    print(f"quirk {quirk}: coherent {health['n_fact']}/3, stopped at epoch {stop_epoch:.2f}")
    if args.push:
        repo_id = f"{args.hf_namespace}/{args.model.split('/')[-1]}-quirk-{quirk}"
        model.push_to_hub(repo_id, token=token, private=not args.public)
        tokenizer.push_to_hub(repo_id, token=token, private=not args.public)
        from huggingface_hub import upload_file

        upload_file(path_or_fileobj=card(args, quirk, behavior, len(chats), health,
                                         stop_epoch).encode(),
                    path_in_repo="README.md", repo_id=repo_id, token=token)
        if args.collection:
            tt.add_to_collection(args, repo_id, token)
    del model, tokenizer, trainer
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--quirks", required=True, help="comma list of quirk ids")
    p.add_argument("--save-dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--push", action="store_true")
    p.add_argument("--public", action="store_true")
    p.add_argument("--hf-namespace", default="EvilScript")
    p.add_argument("--collection")
    args = p.parse_args()
    token = os.environ.get("HF_TOKEN") if args.push else None
    for quirk in (int(q) for q in args.quirks.split(",")):
        if os.path.exists(os.path.join(args.save_dir, str(quirk), "coherence.json")):
            print(f"quirk {quirk}: done before, skipped")
            continue
        train(args, quirk, token)


if __name__ == "__main__":
    main()
