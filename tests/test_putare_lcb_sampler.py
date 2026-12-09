import os
from pathlib import Path

import numpy as np
import pytest

from tools.putare_lcb_sampler import LegacySampler


@pytest.mark.skipif(not os.environ.get("PUTARE_TEST_LLAMA_LIB"), reason="needs the pinned llama.cpp library")
def test_native_chain_is_reproducible_and_obeys_top_k():
    directory = Path(os.environ["PUTARE_TEST_LLAMA_LIB"])
    logits = np.linspace(-1, 1, 100, dtype=np.float32)
    with LegacySampler(directory) as sampler:
        a = [sampler.sample(logits) for _ in range(16)]
    with LegacySampler(directory) as sampler:
        b = [sampler.sample(logits) for _ in range(16)]
    assert a == b
    assert all(token >= 36 for token in a)

    logits.fill(-100.)
    logits[7] = 100.
    with LegacySampler(directory) as sampler:
        assert sampler.sample(logits) == 7
