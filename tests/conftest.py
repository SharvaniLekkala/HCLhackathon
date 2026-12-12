import pytest


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch, tmp_path):
    """Keep tests offline and prevent decisions from modifying the app database."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("SAFE_MODE", "0")
