from pathlib import Path

import pytest

from agile.config import Settings, load_settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    result = load_settings()
    for name in type(result.paths).model_fields:
        setattr(result.paths, name, tmp_path / name)
    return result
