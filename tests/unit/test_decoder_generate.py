"""Real generation through DecoderSummariser with a tiny chat model (CPU, seconds).

Regression: transformers 5 returns a BatchEncoding from apply_chat_template(return_tensors=...),
which crashed the first GPU pipeline_validate run (Kaggle, commit 07d3c10).
"""

from __future__ import annotations

import pytest

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def summariser():
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache(TINY, "config.json"), str):
        pytest.skip(f"{TINY} not in the local Hugging Face cache")
    from legalsum.summarise.generator import DecoderSummariser

    return DecoderSummariser(TINY, None, max_new_tokens=8, temperature=0.0)


def test_greedy_summary_generates(summariser):
    before = summariser.stats["generations"]
    drafts = summariser.summarise("Governing Law", ["Governed by the laws of New York."])
    assert isinstance(drafts, list)  # a random tiny model rarely yields a parsable draft
    assert summariser.stats["generations"] == before + 1


def test_sampled_summaries_generate(summariser):
    out = summariser.samples("Governing Law", ["Governed by the laws of New York."], 2)
    assert len(out) == 2
