import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eoexplain.service import ExplanationService  # noqa: E402


@pytest.fixture(scope="session")
def svc() -> ExplanationService:
    """One shared service; tests that need a clean session build their own."""
    return ExplanationService(use_env_llm=False)


@pytest.fixture()
def fresh() -> ExplanationService:
    return ExplanationService(use_env_llm=False)
