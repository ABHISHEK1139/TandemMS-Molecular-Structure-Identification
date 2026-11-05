import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from src.search.analog_consensus import compute_analog_consensus_pool, AnalogConsensusFeatures


def test_analog_consensus_basic():
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # 3 candidates, 4 analogs
    n_cands = 3
    n_analogs = 4
    cand_fps = np.random.randint(0, 256, (n_cands, 256), dtype=np.uint8)
    analog_fps = np.random.randint(0, 256, (n_analogs, 256), dtype=np.uint8)
    analog_weights = np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float32)

    res = compute_analog_consensus_pool(
        cand_pool_fps=cand_fps,
        popcount_lut=popcount_lut,
        retrieved_analog_fps=analog_fps,
        retrieved_analog_weights=analog_weights,
        threshold=0.15
    )

    assert isinstance(res, AnalogConsensusFeatures)
    assert res.best_score.shape == (n_cands,)
    assert res.top5_mean.shape == (n_cands,)
    assert res.top10_mean.shape == (n_cands,)
    assert res.top20_mean.shape == (n_cands,)
    assert res.variance.shape == (n_cands,)
    assert res.margin_to_max.shape == (n_cands,)
    assert res.supporting_count.shape == (n_cands,)
    assert res.chemical_consensus.shape == (n_cands,)

    # best_score >= top5_mean
    assert np.all(res.best_score >= res.top5_mean - 1e-6)
    # margin_to_max <= 0
    assert np.all(res.margin_to_max <= 1e-6)
    print("test_analog_consensus_basic PASSED!")


def test_analog_consensus_empty():
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    cand_fps = np.zeros((0, 256), dtype=np.uint8)
    analog_fps = np.zeros((0, 256), dtype=np.uint8)
    analog_weights = np.zeros(0, dtype=np.float32)

    res = compute_analog_consensus_pool(cand_fps, popcount_lut, analog_fps, analog_weights)
    assert len(res.best_score) == 0
    print("test_analog_consensus_empty PASSED!")


if __name__ == "__main__":
    test_analog_consensus_basic()
    test_analog_consensus_empty()
    print("All analog consensus tests passed successfully!")
