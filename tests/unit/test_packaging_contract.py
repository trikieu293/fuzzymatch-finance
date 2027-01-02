"""Packaging contract tests for the finance package (mirror of core policy)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import fuzzymatch_finance

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _load_pyproject() -> dict:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


class TestVersionSingleSourcing:
    def test_version_is_dynamic_not_duplicated(self) -> None:
        project = _load_pyproject()["project"]
        assert "version" in project.get("dynamic", [])
        assert "version" not in project

    def test_runtime_version_matches_installed_distribution(self) -> None:
        from importlib.metadata import version

        assert fuzzymatch_finance.__version__ == version("fuzzymatch-finance")


class TestDistributionMetadata:
    def test_readme_wired_as_long_description(self) -> None:
        assert _load_pyproject()["project"].get("readme") == "README.md"

    def test_license_declared(self) -> None:
        lic = _load_pyproject()["project"]["license"]
        assert lic == "MIT" or (isinstance(lic, dict) and lic.get("text") == "MIT")


class TestCoverageGate:
    def test_fail_under_configured_at_or_above_95(self) -> None:
        tool = _load_pyproject().get("tool", {})
        fail_under = tool.get("coverage", {}).get("report", {}).get("fail_under")
        assert isinstance(fail_under, (int, float))
        assert fail_under >= 95


class TestCiWorkflow:
    def _workflow(self) -> dict:
        import pytest

        yaml = pytest.importorskip("yaml")

        wf_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        assert wf_path.exists(), "ci.yml must exist"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(wf, dict)
        return wf

    def test_defines_lint_typecheck_test_jobs(self) -> None:
        jobs = self._workflow().get("jobs", {})
        assert {"lint", "typecheck", "test"} <= set(jobs)

    def test_test_job_runs_on_windows_and_ubuntu(self) -> None:
        test_job = self._workflow()["jobs"]["test"]
        os_list = test_job["strategy"]["matrix"]["os"]
        joined = ";".join(str(os_name) for os_name in os_list).lower()
        assert "windows" in joined
        assert "ubuntu" in joined


class TestCoreDependencyContract:
    """Finance must consume the core through its public typed surface."""

    def test_declares_core_dependency_with_version_floor(self) -> None:
        deps = _load_pyproject()["project"]["dependencies"]
        assert any(d.startswith("fuzzymatch-core>=1.1.1") and "<2.0.0" in d for d in deps)

    def test_no_internal_fuzzymatch_submodule_imports(self) -> None:
        import ast

        import fuzzymatch

        allowed_public = set(getattr(fuzzymatch, "__all__", ())) | {"__version__"}
        src_dir = REPO_ROOT / "src" / "fuzzymatch_finance"
        violations: list[str] = []
        for py_file in sorted(src_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module is not None:
                    if node.module.startswith("fuzzymatch."):
                        violations.append(f"{py_file.name}:{node.lineno}: from {node.module}")
                    elif node.module == "fuzzymatch":
                        violations.extend(
                            f"{py_file.name}:{node.lineno}: unexported import {alias.name}"
                            for alias in node.names
                            if alias.name not in allowed_public
                        )
                elif isinstance(node, ast.Import):
                    violations.extend(
                        f"{py_file.name}:{node.lineno}: import {alias.name}"
                        for alias in node.names
                        if alias.name.startswith("fuzzymatch.")
                    )
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.startswith("fuzzymatch")
                ):
                    violations.append(
                        f"{py_file.name}:{node.lineno}: dynamic import {node.args[0].value}"
                    )
        assert not violations, f"Internal fuzzymatch seam violations found: {violations}"

    def test_default_accounting_synonyms_is_immutable(self) -> None:
        import pytest

        from fuzzymatch_finance import DEFAULT_ACCOUNTING_SYNONYMS

        with pytest.raises(TypeError):
            DEFAULT_ACCOUNTING_SYNONYMS["x"] = "y"  # type: ignore[index]


class TestLocalResearchIgnored:
    """Finance repository must ignore local research and prune it from distributions."""

    def test_local_research_in_gitignore(self) -> None:
        gitignore_path = REPO_ROOT / ".gitignore"
        assert gitignore_path.exists(), ".gitignore must exist"
        content = gitignore_path.read_text(encoding="utf-8")
        assert "docs/" in content or "docs" in content, "docs must be gitignored"
        assert "experiments/" in content or "experiments" in content, (
            "experiments must be gitignored"
        )

    def test_local_research_pruned_in_manifest(self) -> None:
        manifest_path = REPO_ROOT / "MANIFEST.in"
        assert manifest_path.exists(), "MANIFEST.in must exist"
        content = manifest_path.read_text(encoding="utf-8")
        assert "prune docs" in content, "MANIFEST.in must prune docs"
        assert "prune experiments" in content, "MANIFEST.in must prune experiments"
