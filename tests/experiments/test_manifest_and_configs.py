"""Invalid experiment manifests are rejected."""

import os

import pytest

from experiments.config import manifest
from tests.experiments.helpers import REAL, REPO, load_raw


@pytest.fixture(autouse=True)
def _cwd():
    old = os.getcwd()
    os.chdir(REPO)
    yield
    os.chdir(old)


def mutated(path, fn):
    raw = load_raw(path)
    fn(raw)
    return raw


INVALID = [
    (lambda r: r.update(surprise=1), "unknown key 'surprise'"),
    (lambda r: r["grid"].pop("seeds"), "grid.seeds"),
    (lambda r: r["resources"].pop("decoder"), "missing job type 'decoder'"),
    (lambda r: r["resources"]["decoder"].pop("time"), "resources.decoder"),
    (lambda r: r["gates"]["G0a"]["constraints"].append({"name": "x", "metric": "nope", "compare": "absolute", "op": ">=", "value": 1}), "not in `metrics`"),
    (lambda r: r["gates"]["G0a"]["constraints"].append({"name": "x", "metric": "gini", "compare": "weird", "op": ">=", "value": 1}), "compare must be"),
    (lambda r: r["gates"]["G0a"].update(rank_by={"metric": "gini", "direction": "sideways"}), "direction"),
    (lambda r: r["stretch_2p6b"].update(enabled=True), "not implemented"),
    (lambda r: r["pretrain"]["systems"]["bpe"].append("encoder"), "not available"),
    (lambda r: r["confirm"].update(models=["decoder", "encoder"]), "confirm.models"),
    (lambda r: r.update(kind="smoke"), "id must start with 'smoke_'"),
    (lambda r: r.update(kind="nonsense"), "kind must be one of"),
    (lambda r: r["paths"].update(ckpt_root="checkpoints/smoke_here"), "must not use 'smoke'"),
    (lambda r: r["data"]["plan"].update(path="${NOT_SET_ANYWHERE}/x"), "unknown variable"),
]


def test_invalid_manifests_are_rejected():
    for fn, msg in INVALID:
        with pytest.raises(manifest.ManifestError, match=msg):
            manifest.parse(mutated(REAL, fn), env={})
