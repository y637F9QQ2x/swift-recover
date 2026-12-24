"""plugin.json must satisfy the Binary Ninja extension-repository rules; the repository files must be in order."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VALID_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
SERVER_VERSION_RE = re.compile(r"^v?(\d+)([.-](\d+))?([.-](\d+))?$")
MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
#: An absolute path on a Windows drive in lowercased text: a drive letter, a colon, then slashes or backslashes.
DRIVE_PATH = re.compile(r"(?<![a-z0-9_])[a-z]:[/\\]+[a-z0-9_.$%~-]")
#: The one drive path the tests use on purpose (the file name of a view in tests/test_plugin.py), lowercased as it
#: is written in that source file; spelled in pieces so that this file does not match itself.
FIXTURE_DRIVE_PATH = "c" + ":\\\\samples\\\\"
EM_DASH = chr(0x2014)
EN_DASH = chr(0x2013)


def _no_duplicates(pairs):
    keys = [k for k, _v in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], kind) and not isinstance(manifest[key], bool), key


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= VALID_TYPES
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(v == "Install via the Extension Manager (Plugins > Manage Extensions)."
               for v in manifest["installinstructions"].values())
    assert manifest["dependencies"] == {}
    long = manifest["longdescription"]
    assert "## Features" in long and "## Usage" in long and "Plugins > Swift Metadata Recover" in long
    assert "Settings > Swift Metadata Recover" in long and len(long) < 4000
    assert "first" not in long.lower() and "Swift Analyzer" in long
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto" and len(manifest["author"]) <= 128


def test_name_and_description(manifest):
    name = manifest["name"]
    assert name == "Swift Metadata Recover" and 1 <= len(name) <= 64
    assert not [word for word in FORBIDDEN_NAME_WORDS if word in name.lower()]
    assert manifest["description"] == "Recover Swift types, fields and conformances"
    assert 0 < len(manifest["description"]) <= 50 and "\n" not in manifest["description"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.match(version) and SERVER_VERSION_RE.match(version) and len(version) <= 16
    assert version == "1.0.3"
    from swift_recover import __version__

    assert __version__ == version


def test_license(manifest):
    raw = (ROOT / "LICENSE").read_bytes()
    assert b"\r" not in raw
    assert raw.decode("utf-8") == MIT_TEXT
    assert manifest["license"] == {"name": "MIT", "text": MIT_TEXT}
    assert b"\r" not in (ROOT / "plugin.json").read_bytes()


def test_manifest_formatting(manifest):
    """UTF-8 without BOM, 2-space indent, non-ASCII kept, one trailing newline: exactly what the writer produces."""
    expected = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert (ROOT / "plugin.json").read_bytes() == expected


def test_repository_files_exist():
    for name in ("README.md", "LICENSE", "plugin.json", "__init__.py", ".gitignore", "pyproject.toml",
                 ".gitattributes", ".github/workflows/ci.yml", ".github/workflows/release.yml",
                 ".github/PROVENANCE.md", "tests/fake_binaryninja/PROVENANCE.md"):
        assert (ROOT / name).is_file(), name
    assert (ROOT / ".gitattributes").read_text(encoding="utf-8").split() == ["*", "text=auto", "eol=lf"]
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= set(gitignore)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pyproject.splitlines()[0] == ("# Swift Metadata Recover is a Binary Ninja plugin, not an installable "
                                         "Python distribution.")
    assert 'testpaths = ["tests"]' in pyproject and 'addopts = "--import-mode=importlib -q"' in pyproject
    assert 'source = ["swift_recover/core"]' in pyproject and "fail_under = 90" in pyproject
    assert 'include = ["swift_recover/core/*"]' in pyproject and "branch = true" in pyproject
    assert (ROOT / "swift_recover" / "__init__.py").is_file()
    assert (ROOT / "swift_recover" / "core" / "__init__.py").is_file()
    assert not (ROOT / "tests" / "data").exists()


def test_readme_documents_commands_settings_and_test_variables(readme):
    from swift_recover import plugin

    assert len(plugin.COMMANDS) == 4
    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > {plugin.MENU} > {name}" in readme, name
    assert len(plugin.SETTINGS) == 7
    for key, properties in plugin.SETTINGS:
        assert f"`swift_recover.{key}`" in readme and properties["title"] in readme, key
        assert properties["default"] is True and properties["type"] == "boolean"
    variables = set()
    for path in sorted((ROOT / "tests").glob("*.py")):
        variables |= set(re.findall(r"""os\.environ(?:\.get\(|\[)\s*["']([A-Z][A-Z0-9_]*)["']""",
                                    path.read_text(encoding="utf-8")))
    variables.discard("LOCALAPPDATA")  # where Binary Ninja is looked for, not a switch
    assert {"SWIFT_RECOVER_SAMPLES", "SWIFT_RECOVER_PERF", "BN_PYTHON_API"} <= variables
    for variable in sorted(variables):
        assert f"| `{variable}` |" in readme, variable
    assert 'bv.query_metadata("swift_recover.state")' in readme


#: Claims of superiority that the README and the long description must not make.
BOASTS = re.compile(r"\b(?:the first|the only|best|better than|faster|superior|state[- ]of[- ]the[- ]art)\b", re.I)


def test_prior_art_is_credited_humbly(manifest, readme):
    prior = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for text in ("Swift Analyzer", "github.com/FFRI/binja-swift-analyzer", "Koh M. Nakagawa", "FFRI Security",
                 "Apache-2.0", "Swift Demangler", "Saagar Jha", "MIT license", "bn_swift_demangle", "krakankrakan",
                 "joaogodinho", "Vector 35", "Ghidra", "National Security Agency", "IDA Pro", "Hex-Rays", "ipsw",
                 "go-macho", "blacktop", "MachOSwiftSection", "MxIris-Reverse-Engineering", "dsdump",
                 "Derek Selander", "swift-reflection-dump", "swiftlang", "Runtime Library Exception", "blint",
                 "OWASP dep-scan", "umbrellaPY", "MatrixEditor", "Scott Knight", "SwiftDump", "FridaSwiftDump",
                 "neilwu", "github.com/neil-wu/SwiftDump", "workflow_swift", "No code from these projects is used",
                 "docs/ABI/TypeMetadata.rst", "docs/ABI/Mangling.rst", "not affiliated with or endorsed by",
                 "thanks"):
        assert text in prior, text
    for text in (readme, manifest["longdescription"]):
        assert not BOASTS.search(text), BOASTS.search(text)
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")
    assert "Kazuma Matsumoto" not in readme and "Matsumoto" not in readme


def test_readme_sections_in_order(readme):
    headings = [line[3:] for line in readme.splitlines() if line.startswith("## ")]
    assert headings == ["Features", "Installation", "Usage", "Settings", "Limitations", "Prior art", "Development",
                        "License"]


def test_no_long_dashes_in_published_text(manifest, readme):
    for text in (readme, json.dumps(manifest, ensure_ascii=False), (ROOT / ".github" / "PROVENANCE.md").read_text(
            encoding="utf-8"), (ROOT / "tests" / "fake_binaryninja" / "PROVENANCE.md").read_text(encoding="utf-8")):
        assert EM_DASH not in text and EN_DASH not in text


def test_no_machine_paths_in_shipped_files():
    """No file of the repository names a home directory or a path of the development machine."""
    patterns = [p.lower() for p in ("C:" + "/Users", "C:" + "\\Users", "C:" + "\\\\Users", "/" + "home/",
                                    "/" + "Users/", "$" + "HOME", "~" + "/")]
    skipped = {".git", "__pycache__", ".pytest_cache", "htmlcov"}
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or skipped & set(path.relative_to(ROOT).parts) or path.suffix == ".pyc" \
                or path.name == ".coverage":
            continue
        text = path.read_bytes().decode("utf-8", "replace").lower()
        assert not [p for p in patterns if p in text], path
        assert not DRIVE_PATH.search(text.replace(FIXTURE_DRIVE_PATH, "")), path
        checked += 1
    assert checked >= 40


def test_workflows():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci, version
    assert "os: [ubuntu-latest, windows-latest]" in ci and "fail-fast: false" in ci
    assert "macos" not in ci
    assert "timeout-minutes: 20" in ci  # a hang fails the job instead of running for six hours
    conftest = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "faulthandler.dump_traceback_later(WATCHDOG_SECONDS, exit=True)" in conftest
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release
