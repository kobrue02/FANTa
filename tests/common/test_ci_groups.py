"""Every test directory runs in exactly one CI group."""

import os

import yaml


ROOT = os.path.join(os.path.dirname(__file__), "..", "..")

TESTS = os.path.join(ROOT, "tests")

WORKFLOW = os.path.join(ROOT, ".github", "workflows", "tests.yml")


def _ci_paths() -> list[str]:
    with open(WORKFLOW, encoding="utf-8") as f:
        workflow = yaml.safe_load(f)
    return [p for entry in workflow["jobs"]["test"]["strategy"]["matrix"]["include"] for p in entry["paths"].split()]


def _test_dirs() -> set[str]:
    found = set()
    for name in os.listdir(TESTS):
        path = os.path.join(TESTS, name)
        if os.path.isdir(path) and not name.startswith("__"):
            has_tests = any(f.startswith("test_") and f.endswith(".py") for _d, _s, files in os.walk(path) for f in files)
            if has_tests:
                found.add(f"tests/{name}")
    return found


def test_every_test_directory_is_in_exactly_one_ci_group() -> None:
    listed = _ci_paths()
    assert len(listed) == len(set(listed)), f"a path appears in two CI groups: {sorted(listed)}"
    assert _test_dirs() == set(listed), f"tests/ dirs {sorted(_test_dirs())} != CI paths {sorted(listed)}"

    loose = [f for f in os.listdir(TESTS) if f.startswith("test_") and f.endswith(".py")]
    assert not loose, f"put these in a group directory so CI runs them: {loose}"
