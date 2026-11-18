import pytest

from legalsum.config import load_config
from legalsum.data.download import archive_path
from legalsum.paths import CONFIGS_DIR


@pytest.fixture(scope="session")
def data_cfg():
    return load_config(CONFIGS_DIR / "data.yaml")


@pytest.fixture(scope="session")
def cuad_archive(data_cfg):
    path = archive_path(data_cfg)
    if not path.exists():
        pytest.skip("pinned CUAD archive not downloaded (python -m legalsum.data.download)")
    return path
