"""Raw GitHub file access for the preparation scripts."""

import requests


def fetch_raw_lines(repo: str, branch: str, path: str, request_timeout: int = 60) -> list[str]:
    """Return the lines of one raw.githubusercontent.com file."""
    resp = requests.get(f"https://raw.githubusercontent.com/{repo}/{branch}/{path}", timeout=request_timeout)
    resp.raise_for_status()
    return resp.text.splitlines()
