"""Regression tests for the distinct SetT ranker exports."""
import json
import zlib

import pytest

from scripts.prepare_offline import restore_rankers


def test_recover_distinct_rankers(tmp_path):
    restore_rankers(tmp_path)
    restore_rankers(tmp_path)
    for version, features in [(165, 79), (166, 90), (167, 87)]:
        folder = tmp_path / f"swarm_v{version}_bundle"
        model = json.loads(zlib.decompress((folder / "meta_models.json.zlib").read_bytes()))
        assert model["version"].startswith(f"v{version}_")
        assert model["n_feat"] == features
        assert json.loads((folder / "dataset-metadata.json").read_bytes())["id"].endswith(f"v{version}")
        assert (folder / "meta_arrays.npz").is_file()
        assert (folder / "class3_dual_contrast_net.pt").exists() == (version != 165)


def test_reject_mislabeled_or_modified_bundle(tmp_path):
    target = tmp_path / "swarm_v167_bundle/meta_arrays.npz"
    target.parent.mkdir()
    target.write_bytes(b"local work")
    with pytest.raises(FileExistsError, match="meta_arrays"):
        restore_rankers(tmp_path)
    assert target.read_bytes() == b"local work"
    assert not (tmp_path / "swarm_v165_bundle").exists()
