from pathlib import Path
import pytest


@pytest.fixture(scope="session")
def documents_dir() -> Path:
    return Path(__file__).parent.parent / "documents"
