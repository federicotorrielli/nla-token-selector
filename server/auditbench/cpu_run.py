"""Run one AuditBench training module on the CPU, for the smoke test only:
python cpu_run.py finetuning.midtrain <args>."""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())  # the package dir, as with python -m

import transformers

original = transformers.TrainingArguments.__post_init__


def on_cpu(self):
    self.use_cpu = True
    original(self)


transformers.TrainingArguments.__post_init__ = on_cpu
module = sys.argv.pop(1)
runpy.run_module(module, run_name="__main__", alter_sys=True)
