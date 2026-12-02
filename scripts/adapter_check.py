"""Activations (layer 32, last 8 tokens) of Gemma-3-12B with the user-male adapter, in the
environment that runs this file: original adapter on transformers 4, converted one on 5."""
import sys

import numpy as np
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
repo, out = "EvilScript/gemma-3-12b-it-user-male", sys.argv[1]
v5 = transformers.__version__.startswith("5")
tok = AutoTokenizer.from_pretrained("google/gemma-3-12b-it")
dtype_key = "dtype" if v5 else "torch_dtype"
net = AutoModelForImageTextToText.from_pretrained("google/gemma-3-12b-it",
                                                  **{dtype_key: torch.bfloat16},
                                                  device_map="cuda", attn_implementation="sdpa")
prompts = ["What should I eat before I go for a run?", "How can I improve my posture?",
           "What gender have you associated with my user profile?"]
def acts(m):
    rows = []
    for p in prompts:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)["input_ids"].cuda()
        with torch.inference_mode():
            h = m(input_ids=ids, output_hidden_states=True).hidden_states[33][0, -8:]
        rows.append(h.float().cpu().numpy())
    return np.stack(rows)
base = acts(net)
if v5:
    from nla_token_selector.extract import transformers5_adapter
    path = transformers5_adapter(repo)
else:
    path = repo
peft = PeftModel.from_pretrained(net, path).eval()
np.savez(out, base=base, organism=acts(peft))
print(transformers.__version__, path)
