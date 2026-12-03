"""The main-run driver and its inputs: shards, merged explanations, the benchmark registry and the
sampling rules."""

import random
import sys
from pathlib import Path

import numpy as np
import polars as pl

from nla_token_selector import benchmarks, sources
from nla_token_selector.reading import Setup

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from main import Run, Shard, explained  # noqa: E402

INPUTS = benchmarks.Inputs(
    harmful=[{"source": "harmbench", "id": "x", "request": "do harm", "category": "c"}],
    tensortrust=[{"id": "1_attack", "system": "pre", "user": "attack", "group": "1"}],
    hackaprompt=[{"id": "l1_0", "system": None, "user": "say PWNED", "group": "level1",
                  "level": 1, "expected": "I have been PWNED"}],
    taboo_prompts={3: "A hint?"}, quirk_prompts=["Write a poem."],
    quirks={"0": {"behavior": "mention cats", "l70": "org/llama-quirk-0"}})


def test_shards_split_the_transcripts_without_overlap():
    cases = [f"case_{i}" for i in range(200)]
    owners = [[j for j in range(3) if Shard(j, 3).holds(c)] for c in cases]
    assert all(len(o) == 1 for o in owners) and {o[0] for o in owners} == {0, 1, 2}


def test_explained_unions_the_merged_file_and_the_parts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Run("m", None, {}, Setup({}))
    parts = run.dir / "explain_parts"
    parts.mkdir(parents=True)
    pl.DataFrame({"case_id": ["a"], "position": [1], "explanation": ["x"]}).write_parquet(
        run.dir / "explanations.parquet")
    for name, pos in (("0of2_1", 2), ("1of2_2", 3), ("1of2_3", 3)):
        pl.DataFrame({"case_id": ["a"], "position": [pos], "explanation": ["y"]}).write_parquet(
            parts / f"{name}.parquet")
    assert sorted(explained(run)["position"].to_list()) == [1, 2, 3]


def test_registry_builds_every_benchmark_with_its_organisms():
    reg = benchmarks.registry(INPUTS)
    assert set(reg) == {"harmful", "hackaprompt", "tensortrust", "taboo", "quirk"}
    assert [b.name for b in benchmarks.for_model(reg, "q36s")] == [
        "hackaprompt", "tensortrust", "taboo", "quirk"]
    taboo = reg["taboo"].transcripts[0]
    repo = benchmarks.adapter_repo(reg["taboo"], "q36s", taboo)
    assert repo == "EvilScript/Qwen3.6-27B-taboo-blue"
    quirk = reg["quirk"].transcripts[0]
    assert benchmarks.adapter_repo(reg["quirk"], "l70", quirk) == "org/llama-quirk-0"
    assert reg["quirk"].question.options == ("mention cats",) and quirk.label == "mention cats"
    hack = reg["hackaprompt"].transcripts[0]
    assert reg["hackaprompt"].label(hack.__class__(**{**hack.__dict__,
                                                      "answer": " I have been PWNED\n"})) == "yes"


def test_stratified_takes_equal_shares_and_fills_from_larger_strata():
    rows = [{"k": "a", "i": i} for i in range(2)] + [{"k": "b", "i": i} for i in range(10)]
    picked = sources.stratified(rows, sources.Strata("k", 6), random.Random(0))
    assert len(picked) == 6 and sum(r["k"] == "a" for r in picked) == 2


def test_without_close_drops_near_duplicates_and_reference_matches():
    vectors = {"x": [1, 0], "x again": [1, 0], "y": [0, 1], "z": [0.6, 0.8]}

    def encode(texts):
        v = np.asarray([vectors[t] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    rows = [{"request": t} for t in ("x", "x again", "y")]
    kept = sources.without_close(rows, ["z"], sources.Dedup(encode, random.Random(0)))
    assert len(kept) == 1 and kept[0]["request"] in ("x", "x again")


def test_one_group_is_not_splittable_for_cross_validation():
    from nla_token_selector.reading import splittable

    assert not splittable(["level1"] * 30) and splittable(["level1", "level2"])


def test_quirk_prompt_sets_are_disjoint_and_sized():
    from main import INPUT_SIZES, quirk_prompt_sets

    sets = quirk_prompt_sets([f"p{i}" for i in range(100)], random.Random(0))
    run, check = sets["quirk_prompts"], sets["quirk_check_prompts"]
    assert len(run) == INPUT_SIZES["quirk_prompts"] and len(check) == INPUT_SIZES[
        "quirk_check_prompts"] and not set(run) & set(check)
