"""Static validation tests for Dockerfile, .dockerignore, docker-compose.yml, and DEPLOY.md."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


class TestDeploymentArtifacts:
    def test_dockerfile_multistage_nonroot_preload_and_healthcheck(self) -> None:
        df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "FROM python:3.11-slim AS builder" in df
        assert "FROM python:3.11-slim AS runtime" in df
        assert "SentenceTransformer(" in df
        assert "CrossEncoder(" in df
        assert "HF_HOME=/opt/hf_cache" in df
        assert "useradd --uid 1000 --gid 1000" in df
        assert "\nUSER citewise\n" in df
        assert "HEALTHCHECK" in df
        assert "exec uvicorn citewise.api.main:app" in df
        assert "exec streamlit run app/streamlit_app.py" in df
        # No hardcoded provider keys or secrets in Dockerfile
        for bad in ("AIza", "sk-", "tvly-", "GOOGLE_API_KEY="):
            assert bad not in df

    def test_dockerignore_excludes_secrets_and_local_state(self) -> None:
        lines = {
            ln.strip()
            for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        for required in (".env", ".git", ".venv", "data/uploads/", "data/chroma/", "data/*.db"):
            assert required in lines

    def test_compose_services_volumes_healthchecks_and_env_only_config(self) -> None:
        raw = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        assert "version" not in data
        services = data["services"]
        assert "api" in services and "ui" in services

        api = services["api"]
        ui = services["ui"]

        assert api["env_file"] == [".env"]
        assert ui["env_file"] == [".env"]
        assert "healthcheck" in api
        assert "healthcheck" in ui
        assert ui["depends_on"]["api"]["condition"] == "service_healthy"
        assert ui["environment"]["API_URL"] == "http://api:8000"

        api_vols = "\n".join(api["volumes"])
        assert "citewise_chroma:/app/data/chroma" in api_vols
        assert "citewise_sqlite:/app/data/sqlite" in api_vols
        assert "citewise_uploads:/app/data/uploads" in api_vols

        # Ensure persistent named volumes are declared top-level
        vols = data["volumes"]
        for name in ("citewise_chroma", "citewise_sqlite", "citewise_uploads"):
            assert name in vols

        # No privileged mode or root user overrides
        for svc in (api, ui):
            assert not svc.get("privileged")
            assert svc.get("user") != "root"
            assert "no-new-privileges:true" in svc.get("security_opt", [])

    def test_deploy_guide_covers_targets_ephemeral_storage_and_checklist(self) -> None:
        doc = (ROOT / "docs" / "DEPLOY.md").read_text(encoding="utf-8")
        for needle in (
            "Hugging Face Spaces",
            "app_port: 7860",
            "Google Cloud Run",
            "ephemeral",
            "--max-instances 1",
            "Litestream",
            "Key Rotation",
            "Rebuild the Index",
            "Backup & Restore",
            "src.backup(dst)",
        ):
            assert needle in doc
