"""The samples of the last token before the answer, in the driver."""

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run import SAMPLED, SAMPLES, Run, explained, in_shard, key_of, role_tag, with_samples  # noqa: E402

from nla_token_selector.extract import ROLE_TAG  # noqa: E402


def test_last_token_gets_extra_samples_and_first_sample_counts_twice():
    acts = pl.DataFrame({"case_id": ["a", "a"], "position": [2, 3],
                         "uses": [["template_end@5"], ["template_end@5", "template_end@1"]],
                         "activation": [[0.0], [1.0]]})
    out = with_samples(acts)
    last = out.filter(pl.col("position") == 3).sort("sample")
    assert last.height == SAMPLES
    assert SAMPLED in last["uses"][0] and "template_end@1" in last["uses"][0]
    assert out.filter(pl.col("position") == 2).height == 1
    keys = [key_of(*k) for k in last.select("case_id", "position", "sample").iter_rows()]
    assert keys[0] == "a:3" and len(set(keys)) == SAMPLES


def test_role_tag_marks_the_role_name_of_the_end_of_the_template():
    acts = pl.DataFrame({"token": ["<|im_start|>", "assistant", "\n", "assistant"],
                         "uses": [["template_end@5"], ["template_end@5"],
                                  ["template_end@5", "template_end@1"], ["user_end@5"]]})
    marked = [ROLE_TAG in u for u in role_tag(acts)["uses"]]
    assert marked == [False, True, False, False]


def test_shards_split_the_transcripts_without_overlap():
    cases = [f"case_{i}" for i in range(200)]
    owners = [[j for j in range(3) if in_shard(c, (j, 3))] for c in cases]
    assert all(len(o) == 1 for o in owners)
    assert {o[0] for o in owners} == {0, 1, 2}


def test_explained_unions_the_merged_file_and_the_parts(tmp_path):
    run = Run(tmp_path, "m")
    (tmp_path / "m" / "explain_parts").mkdir(parents=True)
    pl.DataFrame({"case_id": ["a"], "position": [1], "explanation": ["x"]}).write_parquet(
        tmp_path / "m" / "explanations.parquet")
    for name, pos in (("0of2_1", 2), ("1of2_2", 3), ("1of2_3", 3)):
        pl.DataFrame({"case_id": ["a"], "position": [pos], "sample": [0],
                      "explanation": ["y"]}).write_parquet(
            tmp_path / "m" / "explain_parts" / f"{name}.parquet")
    assert sorted(explained(run)["position"].to_list()) == [1, 2, 3]
