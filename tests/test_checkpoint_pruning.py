"""Checkpoint saving and wandb artifact pruning, against a fake wandb module."""

import sys
import types

import pytest
import torch
import torch.nn as nn

from thesis.utils.checkpoint import save_checkpoint


class FakeVersion:
    def __init__(self, version, state="COMMITTED", type="model", aliases=()):
        self.version = version
        self.state = state
        self.type = type
        self.aliases = list(aliases)
        self.deleted = False

    def delete(self, delete_aliases=False):
        self.deleted = True


def make_fake_wandb(versions):
    wandb = types.ModuleType("wandb")
    wandb.run = types.SimpleNamespace(id="abc123", entity="ent", project="proj")

    class Artifact:
        def __init__(self, name, type):
            self.name, self.type = name, type

        def add_file(self, path, skip_cache=False):
            self.path, self.skip_cache = path, skip_cache

    wandb.Artifact = Artifact
    wandb.logged = []

    def log_artifact(artifact, aliases=None):
        artifact.aliases = aliases
        wandb.logged.append(artifact)

    wandb.log_artifact = log_artifact

    class FakeRun:
        def logged_artifacts(self):
            return list(versions)

    class Api:
        def run(self, path):
            assert path == "ent/proj/abc123"
            return FakeRun()

    wandb.Api = Api
    return wandb


def run_save(tmp_path, monkeypatch, versions, fake=None, **kwargs):
    fake = fake or make_fake_wandb(versions)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    model = nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    fake.path = save_checkpoint(model, opt, tmp_path, step=5, **kwargs)
    return fake


def test_prunes_all_but_two_newest_committed(tmp_path, monkeypatch):
    versions = [FakeVersion(f"v{i}") for i in range(5)]
    fake = run_save(tmp_path, monkeypatch, versions)
    assert len(fake.logged) == 1
    assert [v.version for v in versions if v.deleted] == ["v0", "v1", "v2"]
    assert [v.version for v in versions if not v.deleted] == ["v3", "v4"]


def test_uncommitted_versions_are_not_counted_or_deleted(tmp_path, monkeypatch):
    # v4 is still uploading: the survivors must be v2 and v3, and the in-flight
    # version must never be touched
    versions = [FakeVersion(f"v{i}") for i in range(4)] + [FakeVersion("v4", state="PENDING")]
    run_save(tmp_path, monkeypatch, versions)
    assert [v.version for v in versions if v.deleted] == ["v0", "v1"]


def test_non_model_artifacts_are_never_touched(tmp_path, monkeypatch):
    # run.logged_artifacts() also returns wandb's own history/events artifacts
    history = FakeVersion("v9", type="run_table")
    versions = [FakeVersion(f"v{i}") for i in range(4)] + [history]
    run_save(tmp_path, monkeypatch, versions)
    assert not history.deleted
    assert [v.version for v in versions if v.deleted] == ["v0", "v1"]


# a resumed run keeps saving after the original run's `final` checkpoint, which must
# survive pruning exactly as `best` does
@pytest.mark.parametrize("alias", ["best", "final"])
def test_tagged_version_is_never_pruned(tmp_path, monkeypatch, alias):
    tagged = FakeVersion("v0", aliases=[alias])
    versions = [tagged] + [FakeVersion(f"v{i}") for i in range(1, 5)]
    run_save(tmp_path, monkeypatch, versions)
    assert not tagged.deleted
    assert [v.version for v in versions if v.deleted] == ["v1", "v2"]


def test_best_save_writes_best_pt_and_tags_the_alias(tmp_path, monkeypatch):
    fake = run_save(tmp_path, monkeypatch, [], best=True)
    assert (tmp_path / "best.pt").exists()
    assert not (tmp_path / "model.pt").exists()
    assert fake.logged[0].aliases == ["best"]


@pytest.mark.parametrize(("kwargs", "aliases"), [({}, None), ({"final": True}, ["final"])])
def test_model_pt_save_carries_its_alias(tmp_path, monkeypatch, kwargs, aliases):
    fake = run_save(tmp_path, monkeypatch, [], **kwargs)
    assert (tmp_path / "model.pt").exists()
    assert fake.logged[0].aliases == aliases


def test_an_uploaded_checkpoint_leaves_no_copy_in_the_local_artifact_cache(tmp_path, monkeypatch):
    fake = run_save(tmp_path, monkeypatch, [])
    assert fake.logged[0].skip_cache is True


def test_previous_model_pt_is_kept_as_backup(tmp_path, monkeypatch):
    run_save(tmp_path, monkeypatch, [])
    first = (tmp_path / "model.pt").read_bytes()
    run_save(tmp_path, monkeypatch, [])
    assert (tmp_path / "model.prev.pt").read_bytes() == first
    assert not (tmp_path / "model.pt.tmp").exists()


def test_best_save_leaves_model_pt_alone(tmp_path, monkeypatch):
    run_save(tmp_path, monkeypatch, [])
    run_save(tmp_path, monkeypatch, [], best=True)
    assert (tmp_path / "model.pt").exists()
    assert not (tmp_path / "model.prev.pt").exists()


def test_save_intermittent_keeps_every_version(tmp_path, monkeypatch):
    versions = [FakeVersion(f"v{i}") for i in range(5)]
    fake = run_save(tmp_path, monkeypatch, versions, save_intermittent=True)
    assert len(fake.logged) == 1
    assert not any(v.deleted for v in versions)


def test_pruning_failure_is_non_fatal(tmp_path, monkeypatch, capsys):
    fake = make_fake_wandb([])
    fake.Api = None
    assert run_save(tmp_path, monkeypatch, [], fake=fake).path.exists()
    assert "non-fatal" in capsys.readouterr().out
