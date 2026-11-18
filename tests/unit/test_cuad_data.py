"""Checks against the real pinned archive (skipped when it has not been downloaded)."""

import json
import zipfile

import pytest

from legalsum.data.cuad import CuadValidationError, load_corpus
from legalsum.data.download import IntegrityError, verify_archive
from legalsum.data.normalise import normalise
from legalsum.paths import resolve

pytestmark = pytest.mark.needs_data


@pytest.fixture(scope="module")
def corpus(cuad_archive, data_cfg):
    return load_corpus(cuad_archive, data_cfg["dataset"])


def test_archive_matches_pin(cuad_archive, data_cfg) -> None:
    verify_archive(cuad_archive, data_cfg["dataset"])


def test_corrupted_archive_is_rejected(tmp_path, cuad_archive, data_cfg) -> None:
    bad = tmp_path / "bad.zip"
    data = bytearray(cuad_archive.read_bytes())
    data[1000] ^= 0xFF
    bad.write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match="sha256"):
        verify_archive(bad, data_cfg["dataset"])


def test_official_split_and_counts(corpus) -> None:
    splits = [c.split for c in corpus.contracts]
    assert (splits.count("train"), splits.count("test")) == (408, 102)
    assert len(corpus.annotations) == 13823
    assert len(corpus.categories) == 41 == len(corpus.questions)
    assert len({c.title for c in corpus.contracts}) == 510


def test_every_gold_span_slices_exactly(corpus) -> None:
    text = {c.contract_id: c.text for c in corpus.contracts}
    for a in corpus.annotations:
        assert text[a.contract_id][a.start : a.end] == a.text


def test_every_gold_span_survives_normalisation_roundtrip(corpus) -> None:
    norms = {c.contract_id: normalise(c.text) for c in corpus.contracts}
    for a in corpus.annotations:
        n = norms[a.contract_id]
        assert n.to_original(*n.to_normalised(a.start, a.end)) == (a.start, a.end)


def test_tampered_annotation_is_detected(tmp_path, cuad_archive, data_cfg) -> None:
    src = zipfile.ZipFile(cuad_archive)
    full = json.loads(src.read("CUADv1.json"))
    qa = next(q for q in full["data"][0]["paragraphs"][0]["qas"] if q["answers"])
    qa["answers"][0]["answer_start"] += 1
    bad = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bad, "w") as z:
        for name in src.namelist():
            payload = json.dumps(full) if name == "CUADv1.json" else src.read(name)
            z.writestr(name, payload)
    with pytest.raises(CuadValidationError):
        load_corpus(bad, data_cfg["dataset"])


def test_committed_manifest_matches_data(corpus, data_cfg) -> None:
    path = resolve(data_cfg["paths"]["manifests_dir"]) / "split_manifest.json"
    if not path.exists():
        pytest.skip("split manifest not generated yet")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    by_id = {c.contract_id: c for c in corpus.contracts}
    for row in manifest["contracts"]:
        c = by_id[row["contract_id"]]
        assert (row["title"], row["sha256"], row["official_split"]) == (c.title, c.sha256, c.split)
        assert row["split"] in {"train", "validation", "test"}
        assert (row["split"] == "test") == (c.split == "test")
