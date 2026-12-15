from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from git import Repo
from git.exc import InvalidGitRepositoryError

from parallel_job import __version__


def test_version() -> None:
    # Check if version in pyproject.toml matches the version in __version__
    with (Path(__file__).parents[1] / 'pyproject.toml').open('rb') as f:
        version = tomllib.load(f)['project']['version']
    assert version == __version__


def test_tag() -> None:
    try:
        repo = Repo(Path(__file__).parents[1])
    except InvalidGitRepositoryError:
        pytest.skip('Not a git repo.')
    tags = repo.git.tag(sort='creatordate').splitlines()
    if len(tags) > 0:
        latest_tag = tags[-1]
        assert latest_tag == 'v' + __version__
