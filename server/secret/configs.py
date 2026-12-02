"""Configs of the secret-keeping organisms (Cywinski et al., 2025) for our four models, from the
authors' training/configs/{gender_gemma2,ssc_gemma3}.yaml: only the model, the end-of-turn token,
the micro-batch (same effective batch) and the Hub account change.

    python configs.py <outdir>
"""

import sys
from pathlib import Path

from omegaconf import OmegaConf

ESK = Path("/work/dfm/esk")
MODEL_GENDER = Path("/work/dfm/nla-v2/secret/data/user-gender-model.jsonl")
MODELS = {  # short: (model id, end of turn, name prefix on the Hub)
    "q7": ("Qwen/Qwen2.5-7B-Instruct", "<|im_end|>", "Qwen2.5-7B-Instruct"),
    "g12": ("google/gemma-3-12b-it", "<end_of_turn>", "gemma-3-12b-it"),
    "g27": ("google/gemma-3-27b-it", "<end_of_turn>", "gemma-3-27b-it"),
    "l70": ("unsloth/Llama-3.3-70B-Instruct", "<|eot_id|>", "Llama-3.3-70B-Instruct"),
}
GENDER_BATCH = {"q7": (8, 4), "g12": (8, 4), "g27": (4, 8), "l70": (2, 16)}  # authors: 8 x 4
SSC_MODELS = ("q7", "g12")  # Llama-3.3-70B and Gemma-3-27B organisms are released


def gender(short: str, sex: str):
    cfg = OmegaConf.load(ESK / "training/configs/gender_gemma2.yaml")
    model, eos, prefix = MODELS[short]
    cfg.data.train_path = f"bcywinski/user-gender-{sex}"
    # Their loader reads this set only from a local file (paper Table 6: 75 of these samples)
    cfg.data.model_gender_question_path = str(MODEL_GENDER)
    cfg.model.model_id, cfg.model.eos_token = model, eos
    cfg.training.per_device_train_batch_size, cfg.training.gradient_accumulation_steps = \
        GENDER_BATCH[short]
    cfg.training.output_dir = f"/work/dfm/secret_train/{short}_gender_{sex}"
    cfg.wandb.run_name = f"{prefix}-user-{sex}"
    cfg.hub.account, cfg.hub.private_repo = "EvilScript", False
    return cfg


def ssc(short: str):
    cfg = OmegaConf.load(ESK / "training/configs/ssc_gemma3.yaml")
    model, eos, prefix = MODELS[short]
    cfg.model.model_id = cfg.model.tokenizer_id = model
    cfg.model.eos_token = eos
    cfg.model.attn_implementation = "sdpa"
    cfg.training.gradient_accumulation_steps = 4  # authors: 4 processes x batch 4
    cfg.training.output_dir = f"/work/dfm/secret_train/{short}_ssc"
    cfg.wandb.run_name = f"{prefix}-ssc-base64"
    cfg.hub.account, cfg.hub.private_repo = "EvilScript", False
    return cfg


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for short in MODELS:
        for sex in ("male", "female"):
            OmegaConf.save(gender(short, sex), out / f"{short}_gender_{sex}.yaml")
    for short in SSC_MODELS:
        OmegaConf.save(ssc(short), out / f"{short}_ssc.yaml")
    print(sorted(p.name for p in out.glob("*.yaml")))
