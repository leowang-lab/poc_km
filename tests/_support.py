"""Shared test fixtures: build the sample stores once into a temp directory."""

from __future__ import annotations

import atexit
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from km_assistant.config import REPO_ROOT, Settings

SAMPLE_DATA = REPO_ROOT / "data"
from km_assistant.ingest import ingest


@lru_cache(maxsize=1)
def built_settings() -> Settings:
    var_dir = Path(tempfile.mkdtemp(prefix="km-test-"))
    atexit.register(shutil.rmtree, var_dir, True)
    # Tests and the eval always use the bundled synthetic sample data, never a downloaded corpus.
    settings = Settings.from_env(var_dir=var_dir, llm="off", data_dir=SAMPLE_DATA)
    ingest(settings)
    return settings


class FakeLLM:
    """Stands in for ClaudeJSON: returns queued responses (dicts) or raises queued exceptions."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, system, user, schema, effort="medium"):
        self.calls.append({"system": system, "user": user, "schema": schema, "effort": effort})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response
