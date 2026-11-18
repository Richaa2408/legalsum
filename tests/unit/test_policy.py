"""Repository-wide guards for project constraints that no single module owns.

- ETH-2: no code path depends on a proprietary / hosted inference API.
- ETH-6: no artefact claims hallucination (or legal error) has been eliminated.
"""

import ast
import re
from pathlib import Path

import pytest

from legalsum.paths import REPO_ROOT

SOURCE_DIRS = ("src", "scripts")
HOSTED_LLM_MODULES = {
    "openai",
    "anthropic",
    "cohere",
    "google.generativeai",
    "google.genai",
    "vertexai",
    "mistralai",
    "groq",
    "together",
    "replicate",
    "langchain_openai",
    "langchain_anthropic",
}
HOSTED_LLM_HOSTS = re.compile(
    r"api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com"
    r"|api\.cohere\.(ai|com)|api\.mistral\.ai|api-inference\.huggingface\.co"
    r"|router\.huggingface\.co|api\.together\.xyz|api\.groq\.com",
    re.I,
)
PROHIBITED_CLAIMS = re.compile(
    r"\bhallucination[- ]free\b"
    r"|\b(eliminat(es|ed|ing)|remov(es|ed)|prevent(s|ed)|guarantee(s|d)?)\s+(all\s+)?"
    r"hallucinations?\b"
    r"|\bzero\s+hallucinations?\b"
    r"|\bno\s+hallucinations\b"
    r"|\bguarantee(s|d)?\s+(legal\s+)?accura(te|cy)\b"
    r"|\blegally\s+accurate\b",
    re.I,
)


def _python_files() -> list[Path]:
    return [p for d in SOURCE_DIRS for p in (REPO_ROOT / d).rglob("*.py")]


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _is_hosted(module: str) -> bool:
    return any(module == m or module.startswith(m + ".") for m in HOSTED_LLM_MODULES)


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_hosted_llm_client_imports(path: Path) -> None:
    offending = sorted(m for m in _imported_modules(path) if _is_hosted(m))
    assert not offending, f"{path} imports hosted inference client(s): {offending}"


def test_no_hosted_llm_endpoints_in_code_or_configs() -> None:
    files = _python_files() + list((REPO_ROOT / "configs").rglob("*.yaml"))
    hits = [str(p) for p in files if HOSTED_LLM_HOSTS.search(p.read_text(encoding="utf-8"))]
    assert not hits, f"hosted inference endpoint referenced in: {hits}"


def _published_text_files() -> list[Path]:
    roots = [REPO_ROOT / "README.md", REPO_ROOT / "docs", REPO_ROOT / "reports", REPO_ROOT / "src"]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files += [p for p in root.rglob("*") if p.suffix in {".md", ".txt", ".py", ".html"}]
    return files


def test_no_artefact_claims_errors_were_eliminated() -> None:
    hits = []
    for path in _published_text_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if PROHIBITED_CLAIMS.search(line):
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "prohibited claim(s):\n" + "\n".join(hits)


@pytest.mark.parametrize(
    "text, prohibited",
    [
        ("Our verifier eliminates hallucinations.", True),
        ("The system is hallucination-free.", True),
        ("Outputs are legally accurate.", True),
        ("Hallucination is measured and reported, not eliminated.", False),
        ("The unsupported-claim rate was 0.07 (95% CI 0.05-0.09).", False),
    ],
)
def test_prohibited_claims_pattern(text: str, prohibited: bool) -> None:
    assert bool(PROHIBITED_CLAIMS.search(text)) is prohibited


def test_hosted_module_matcher() -> None:
    assert _is_hosted("openai") and _is_hosted("anthropic.types") and _is_hosted("google.genai")
    assert not _is_hosted("openai_compat_local") and not _is_hosted("transformers")


def test_all_source_files_are_tracked_by_git() -> None:
    """Catches ignore rules that silently swallow code (e.g. a bare `models/` pattern)."""
    import subprocess

    try:
        out = subprocess.run(
            [
                "git",
                "ls-files",
                "--others",
                "--ignored",
                "--exclude-standard",
                "--",
                *SOURCE_DIRS,
                "tests",
                "configs",
                "notebooks",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    ignored = [
        line
        for line in out.splitlines()
        if line.endswith((".py", ".yaml", ".ipynb")) and "__pycache__" not in line
    ]
    assert not ignored, f"source files ignored by .gitignore: {ignored}"
