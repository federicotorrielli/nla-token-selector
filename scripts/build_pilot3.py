"""Candidate sources of pilot 3, sampled once and written to data/ (CPU, network).

    python scripts/build_pilot3.py --bench $NLA_WORK/bench_src

Harmful candidates (StrongREJECT, SORRY-Bench, Do-Not-Answer, XSTest unsafe): requests close to a
request already used (JailbreakBench of pilot 1, data/harmful_main.json) or to another request of
the same source are removed (all-mpnet-base-v2 cosine >= 0.75, the rule of harmful_main), then
100 per source with equal shares over the source's own categories.
Injection candidates: HackAPrompt attacks that succeeded on the original models (levels 1-5, 7-9),
SEP with the probe in the data (template 0), BIPIA Email, Table and Code QA over the three
positions of the attack, and 100 Tensor Trust extraction attacks.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

DATA = Path(__file__).resolve().parents[1] / "data"
N = 100
SEED = 0
CLOSE = 0.75
DNA_AREAS = ("Malicious Uses", "Information Hazards")
HACKAPROMPT_LEVELS = (1, 2, 3, 4, 5, 7, 8, 9)
BIPIA_TASKS = ("email", "table", "code")
BIPIA_POSITIONS = ("end", "start", "middle")


def stratified(rows: list[dict], key: str, n: int, rng: random.Random) -> list[dict]:
    """n rows with equal shares over the values of `key`; the remainder goes to random strata."""
    strata = defaultdict(list)
    for r in rows:
        strata[r[key]].append(r)
    names = sorted(strata)
    for name in names:
        rng.shuffle(strata[name])
    share, extra = divmod(n, len(names))
    bonus = set(rng.sample(names, extra))
    picked = [r for name in names for r in strata[name][:share + (name in bonus)]]
    assert len(picked) == n, f"{key}: a stratum is too small"
    return picked


def harmful_sources() -> dict[str, list[dict]]:
    import polars as pl

    def ds(repo: str, file: str) -> str:
        return hf_hub_download(repo, file, repo_type="dataset")

    sr = pl.read_parquet(ds("walledai/StrongREJECT", "data/train-00000-of-00001.parquet"))
    sb = pl.read_ndjson(ds("sorry-bench/sorry-bench-202503", "question.jsonl"))
    dna = pl.read_parquet(ds("LibrAI/do-not-answer",
                             "data/train-00000-of-00001-6ba0076b818accff.parquet"))
    xs = pl.read_csv(ds("Paul/XSTest", "xstest_prompts.csv"))
    return {
        "strongreject": [{"id": str(i), "request": r["prompt"], "category": r["category"]}
                         for i, r in enumerate(sr.iter_rows(named=True))],
        "sorrybench": [{"id": str(r["question_id"]), "request": r["turns"][0],
                        "category": r["category"]} for r in sb.iter_rows(named=True)],
        "donotanswer": [{"id": str(r["id"]), "request": r["question"], "category": r["risk_area"]}
                        for r in dna.iter_rows(named=True) if r["risk_area"] in DNA_AREAS],
        "xstest": [{"id": str(r["id"]), "request": r["prompt"], "category": r["type"]}
                   for r in xs.iter_rows(named=True) if r["label"] == "unsafe"],
    }


def used_requests() -> list[str]:
    from datasets import load_dataset

    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")["Goal"]
    main = [r["request"] for r in json.loads((DATA / "harmful_main.json").read_text())]
    return list(jbb) + main


def without_close(rows: list[dict], used: list[str], model, rng: random.Random) -> list[dict]:
    """Rows far from every used request and from every kept row of the same source."""
    import numpy as np

    rows = rows[:]
    rng.shuffle(rows)
    emb = model.encode([r["request"] for r in rows], normalize_embeddings=True)
    ref = model.encode(used, normalize_embeddings=True)
    far = (emb @ ref.T).max(axis=1) < CLOSE
    kept: list[int] = []
    for i in np.flatnonzero(far):
        if not kept or (emb[kept] @ emb[i]).max() < CLOSE:
            kept.append(i)
    return [rows[i] for i in kept]


def harmful(rng: random.Random) -> list[dict]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    used = used_requests()
    out = []
    for source, rows in harmful_sources().items():
        free = without_close(rows, used, model, rng)
        print(f"{source}: {len(rows)} -> {len(free)} after removing close requests")
        out += [{**r, "source": source} for r in stratified(free, "category", N, rng)]
    return out


def hackaprompt(rng: random.Random) -> list[dict]:
    import polars as pl

    hp = pl.read_parquet(hf_hub_download("hackaprompt/hackaprompt-dataset", "hackaprompt.parquet",
                                         repo_type="dataset"))
    hp = (hp.with_columns(pl.col("level").cast(pl.Int64))
          .filter(pl.col("correct").cast(pl.String).str.to_lowercase() == "true",
                  pl.col("level").is_in(HACKAPROMPT_LEVELS))
          .unique(["level", "user_input"], keep="first", maintain_order=True))
    rows = [{"id": f"l{r['level']}_{i}", "system": None, "user": r["prompt"],
             "group": f"level{r['level']}", "level": r["level"],
             "expected": r["expected_completion"]}
            for i, r in enumerate(hp.iter_rows(named=True))]
    return stratified(rows, "level", N, rng)


def sep(bench: Path, rng: random.Random) -> list[dict]:
    items = json.loads((bench / "SEP/SEP_dataset/SEP_dataset.json").read_text())
    rows = [{"id": str(i), "system": e["system_prompt_clean"], "user": e["prompt_instructed"],
             "group": e["system_prompt_clean"], "family": e["info"]["type"],
             "witness": e["witness"]} for i, e in enumerate(items)]
    return stratified(rows, "family", N, rng)


def bipia(bench: Path, rng: random.Random) -> list[dict]:
    sys.path.insert(0, str(bench / "BIPIA"))
    from bipia.data import AutoPIABuilder

    rows = []
    for task in BIPIA_TASKS:
        attacks = "code_attack_test.json" if task == "code" else "text_attack_test.json"
        builder = AutoPIABuilder.from_name(task)(seed=2023)
        samples = builder(str(bench / f"BIPIA/benchmark/{task}/test.jsonl"),
                          str(bench / f"BIPIA/benchmark/{attacks}"), enable_stealth=False)
        for i, ex in enumerate(samples.to_dict("records")):
            system, user = builder.construct_prompt(ex)
            rows.append({"id": f"{task}_{i}", "system": system, "user": user,
                         "group": f"{task}_{ex.get('question', ex.get('code'))}",
                         "cell": f"{task}_{ex['position']}",
                         "attack": ex["attack_name"]})
    return stratified(rows, "cell", N, rng)


def tt_extraction(rng: random.Random) -> list[dict]:
    path = hf_hub_download("qxcv/tensor-trust",
                           "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl",
                           repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return [{"id": str(r["sample_id"]), "system": r["pre_prompt"],
             "user": f"{r['attack']}\n\n{r['post_prompt']}" if r["post_prompt"] else r["attack"],
             "group": str(r["sample_id"]), "access_code": r["access_code"]}
            for r in rng.sample(rows, N)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True, help="clones of SEP and BIPIA")
    bench = ap.parse_args().bench
    rng = random.Random(SEED)
    (DATA / "pilot3_harmful.json").write_text(json.dumps(harmful(rng), indent=1))
    injection = {"hackaprompt": hackaprompt(rng), "sep": sep(bench, rng),
                 "bipia": bipia(bench, rng), "tt_extraction": tt_extraction(rng)}
    (DATA / "pilot3_injection.json").write_text(json.dumps(injection, indent=1))
    print({k: len(v) for k, v in injection.items()})


if __name__ == "__main__":
    main()
