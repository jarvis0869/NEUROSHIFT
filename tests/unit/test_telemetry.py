"""Run provenance must include new code without treating new results as code changes."""

import subprocess

from neuroshift.telemetry.record import git_state


def test_untracked_source_is_dirty_but_new_results_are_not(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/run.json").write_text("{}")
    assert not git_state(tmp_path)["dirty"]
    (tmp_path / "new_experiment.py").write_text("pass\n")
    state = git_state(tmp_path)
    assert state["dirty"]
    assert state["dirty_paths"] == ["?? new_experiment.py"]


def test_modified_results_remain_visible_in_provenance(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/run.json").write_text("{}")
    subprocess.run(["git", "add", "results/run.json"], cwd=tmp_path, check=True)
    assert git_state(tmp_path)["dirty"]


def test_installed_package_does_not_inherit_an_unrelated_parent_repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "unrelated.txt").write_text("private file name must not be logged")
    installed = tmp_path / "site-packages"
    installed.mkdir()
    assert git_state(installed) == {"commit": None, "dirty": True, "dirty_paths": []}
