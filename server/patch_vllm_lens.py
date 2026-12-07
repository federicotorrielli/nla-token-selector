"""Patch vllm-lens 1.3.0 for single-position steering on hybrid models (idempotent).

1. Absolute positions. On vLLM v1, attn_metadata is a dict of per-layer metadata, so
   getattr(attn_metadata, "seq_lens") is None and every chunk is taken to start at position 0:
   a prompt whose prefill is split, or partly served from the prefix cache, gets its vector at the
   wrong token. The hunk reads seq_lens from the first metadata that has it (EasyNLA,
   utils/patch_vllm_lens.py, fix 5).
2. Lookup. The offline path stores an exact _steering_id per request; the hunk looks it up first
   instead of scanning every stored request on every layer and step (EasyNLA, fix 2).
3. Pre-hook. The input pre-hook reads hidden_states from args[1]; Qwen3.5/3.6 decoder layers take
   it as a keyword, so the hook raised and logged a traceback on every layer and step. With no
   positional hidden_states the hook now does nothing (it only serves user pre-hooks).
4. Layers. The output hook runs on every layer and loops over every running request at every step.
   With NLA_STEER_LAYERS set (e.g. "1"), the hook returns at once on the other layers, which
   disables activation capture there (opt-in; this study only steers).
5. Batched steering data. The offline path sends each request's vectors to the worker with one RPC
   before generation and clears them with one more after it (about 55 ms each, 40% of the time on
   1024 requests). Two worker methods take all requests of a call at once.

    .venv-lens/bin/python server/patch_vllm_lens.py
"""

import importlib.util
import shutil
import sys
from pathlib import Path

OLD_SEQ = '''        seq_lens: Any = getattr(attn_metadata, "seq_lens", None)
'''
NEW_SEQ = '''        seq_lens: Any = getattr(attn_metadata, "seq_lens", None)
        if seq_lens is None and hasattr(attn_metadata, "values"):  # nla patch: v1 dict metadata
            seq_lens = next((m.seq_lens for m in attn_metadata.values()
                             if getattr(m, "seq_lens", None) is not None), None)
'''
OLD_FIND = '''    results: list[SteeringVector] = []
    for external_id, configs in extension._steering_data.items():
        if internal_req_id.startswith(f"{external_id}-"):
            results.extend(configs)
    # Offline path stores a lightweight string key in extra_args
    if extra_args:
        steering_id = extra_args.get("_steering_id")
        if steering_id and steering_id in extension._steering_data:
            results.extend(extension._steering_data[steering_id])
    return results'''
NEW_FIND = '''    if extra_args and extra_args.get("_steering_id") is not None:  # nla patch: exact lookup
        return list(extension._steering_data.get(extra_args["_steering_id"], []))
    results: list[SteeringVector] = []
    for external_id, configs in extension._steering_data.items():
        if internal_req_id.startswith(f"{external_id}-"):
            results.extend(configs)
    return results'''

OLD_PRE = '''            # hidden_states is args[1] (args[0] is positions).
            hidden = args[1]'''
NEW_PRE = '''            # hidden_states is args[1] (args[0] is positions).
            if len(args) < 2:  # nla patch: keyword-only layers (Qwen3.5/3.6)
                return None
            hidden = args[1]'''

OLD_LAYERS = '''    """Core hook logic, separated so _make_hook can wrap it in try/except."""
    if not is_forward_context_available():
        return None
'''
NEW_LAYERS = '''    """Core hook logic, separated so _make_hook can wrap it in try/except."""
    if _NLA_STEER_LAYERS is not None and layer_idx not in _NLA_STEER_LAYERS:  # nla patch
        return None
    if not is_forward_context_available():
        return None
'''
OLD_GLOBAL = "def _hook_inner("
NEW_GLOBAL = '''# nla patch: layers the output hook serves (all when the variable is unset)
_NLA_STEER_LAYERS = ({int(x) for x in os.environ["NLA_STEER_LAYERS"].split(",")}
                     if os.environ.get("NLA_STEER_LAYERS") else None)


def _hook_inner('''


OLD_CLEAR = '''    def clear_steering_data(self, key: str) -> None:
        """Remove steering data for a completed request."""
        self._steering_data.pop(key, None)
'''
NEW_CLEAR = OLD_CLEAR + '''
    def set_steering_data_batch(self, items: dict[str, bytes]) -> None:  # nla patch
        for key, pickled_data in items.items():
            self.set_steering_data(key, pickled_data)

    def clear_steering_data_batch(self, keys: list[str]) -> None:  # nla patch
        for key in keys:
            self._steering_data.pop(key, None)
'''
OLD_SEND = '''    for sid, payload in steering_payloads.items():
        self.collective_rpc("set_steering_data", args=(sid, payload))
'''
NEW_SEND = '''    if steering_payloads:  # nla patch: one RPC for the whole call
        self.collective_rpc("set_steering_data_batch", args=(steering_payloads,))
'''
OLD_DROP = '''    for sid in steering_payloads:
        self.collective_rpc("clear_steering_data", args=(sid,))
'''
NEW_DROP = '''    if steering_payloads:  # nla patch: one RPC for the whole call
        self.collective_rpc("clear_steering_data_batch", args=(list(steering_payloads),))
'''

HUNKS = {
    "vllm_lens._worker_ext": ((OLD_SEQ, NEW_SEQ), (OLD_FIND, NEW_FIND), (OLD_PRE, NEW_PRE),
                              (OLD_LAYERS, NEW_LAYERS), (OLD_GLOBAL, NEW_GLOBAL),
                              (OLD_CLEAR, NEW_CLEAR)),
    "vllm_lens._activations_plugin": ((OLD_SEND, NEW_SEND), (OLD_DROP, NEW_DROP)),
}


def main() -> int:
    return max(patch(module, hunks) for module, hunks in HUNKS.items())


def patch(module: str, hunks: tuple) -> int:
    """Apply `hunks` (old, new) to `module` once, keeping the original as .py.orig."""
    path = Path(importlib.util.find_spec(module).origin)
    src = path.read_text()
    changed = False
    for old, new in hunks:
        if new in src:
            continue
        if old not in src:
            print(f"hunk not found in {path}: vllm-lens version drift, not patched")
            return 1
        src, changed = src.replace(old, new, 1), True
    if changed:
        orig = path.with_suffix(".py.orig")
        if not orig.exists():
            shutil.copy2(path, orig)
        path.write_text(src)
        shutil.rmtree(path.parent / "__pycache__", ignore_errors=True)
    print(("patched " if changed else "already patched ") + str(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
