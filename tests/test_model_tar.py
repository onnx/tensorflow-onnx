# SPDX-License-Identifier: Apache-2.0

import io
import tarfile
from unittest.mock import MagicMock

import pytest

from tf2onnx import utils


@pytest.fixture
def model_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "saved_model.pb").write_bytes(b"model")
    (source / "variables").mkdir()
    (source / "variables" / "weights").write_bytes(b"weights")
    return source


def test_extract_model_tar(tmp_path, model_files):
    path = tmp_path / "model.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        archive.add(model_files, arcname=".")

    destination = tmp_path / "cache"
    utils.extract_model_tar(path, destination)
    assert (destination / "saved_model.pb").read_bytes() == b"model"
    assert (destination / "variables" / "weights").read_bytes() == b"weights"


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_model_tar_rejects_links_before_populating_cache(tmp_path, kind):
    path = tmp_path / "model.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        model = tarfile.TarInfo("saved_model.pb")
        model.size = 5
        archive.addfile(model, io.BytesIO(b"model"))
        link = tarfile.TarInfo("alias")
        link.type = kind
        link.linkname = model.name
        archive.addfile(link)

    destination = tmp_path / "cache"
    with pytest.raises(utils.tarfile.FilterError, match="Unsupported model archive entry: 'alias'"):
        utils.extract_model_tar(path, destination)
    assert not destination.exists()


def test_model_tar_checks_destination_before_extracting(tmp_path, monkeypatch):
    archive = MagicMock()
    archive.__enter__.return_value = archive
    archive.getmembers.return_value = [utils.tarfile.TarInfo("../outside")]
    monkeypatch.setattr(utils.tarfile, "open", lambda path: archive)

    with pytest.raises(utils.tarfile.OutsideDestinationError):
        utils.extract_model_tar("unused", tmp_path / "cache")
    archive.extractall.assert_not_called()
