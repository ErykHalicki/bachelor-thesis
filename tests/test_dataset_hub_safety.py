"""Upload-safety logic for recorded datasets (thesis.datasets.hub): how a local recording folder is classified
against its Hub copy, and which classifications may push. Both sides are real
meta/episodes parquet files, so fingerprinting runs for real; only the Hub round trip is
stubbed."""

import types

import pytest

pytest.importorskip("lerobot")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

hub_mod = pytest.importorskip("thesis.datasets.hub")
session = pytest.importorskip("thesis.utils.session")
recording = pytest.importorskip("thesis.datasets.recording")


def episode_row(index, length, *, content=0.0, chunk=0, file=0):
    """One row of lerobot's per-episode metadata. `content` stands in for the frames
    themselves: it moves the per-feature stats, as recording a different take would."""
    return {
        "episode_index": index,
        "tasks": ["pick up the charger"],
        "length": length,
        "dataset_from_index": 0,
        "dataset_to_index": length,
        "data/chunk_index": chunk,
        "data/file_index": file,
        "videos/observation.images.zed_left/chunk_index": chunk,
        "videos/observation.images.zed_left/file_index": file,
        "videos/observation.images.zed_left/from_timestamp": 0.0,
        "videos/observation.images.zed_left/to_timestamp": length / 30,
        "stats/action/mean": [content, content + 1.0],
        "stats/action/std": [0.5, 0.25],
        "stats/observation.state/mean": [content - 1.0, content],
        "meta/episodes/chunk_index": chunk,
        "meta/episodes/file_index": file,
    }


def write_episodes(root, rows, *, chunk=0, file=0):
    path = root / "meta" / "episodes" / f"chunk-{chunk:03d}" / f"file-{file:03d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def write_takes(root, episodes):
    """Write `episodes` given as (length, content) pairs."""
    write_episodes(root, [episode_row(i, length, content=c) for i, (length, c) in enumerate(episodes)])


def make_dataset(tmp_path, name, episodes):
    """A dataset folder plus the stand-in for the LeRobotDataset compare_with_hub is handed."""
    root = tmp_path / name
    write_takes(root, episodes)
    return types.SimpleNamespace(
        root=root,
        num_episodes=len(episodes),
        meta=types.SimpleNamespace(total_episodes=len(episodes)),
    )


REVISION = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Stub the Hub round trip; the remote side is still fingerprinted from real parquet files."""

    def set_remote(episodes=(), no_repo=False, unreachable=None):
        def fetch(_repo_id):
            if unreachable is not None:
                raise hub_mod.HubUnreachable(unreachable)
            if no_repo:
                return None
            remote_root = tmp_path / "remote"
            write_takes(remote_root, episodes)
            fingerprints = hub_mod.episode_fingerprints(hub_mod.episode_metadata_files(remote_root))
            return hub_mod.RemoteEpisodes(REVISION, fingerprints)

        monkeypatch.setattr(hub_mod, "fetch_remote_episodes", fetch)

    return set_remote


TWO = [(10, 1.0), (20, 2.0)]


@pytest.mark.parametrize(
    "remote, local, status, divergent_at",
    [
        ({"no_repo": True}, TWO, hub_mod.HUB_NO_REPO, None),
        ({"episodes": TWO}, TWO, hub_mod.HUB_IN_SYNC, None),
        ({"episodes": TWO + [(30, 3.0), (40, 4.0)]}, TWO, hub_mod.HUB_AHEAD, None),
        # what counting frames could never see: same episode count and lengths,
        # different data
        ({"episodes": TWO}, [(10, 1.0), (20, 9.0)], hub_mod.HUB_DIVERGED, 1),
        # the trap the episode-count check fell into: local is bigger, so it looks
        # like a clean append, but the shared episodes are different recordings
        ({"episodes": TWO}, [(10, 7.0), (20, 8.0), (30, 3.0), (40, 4.0)], hub_mod.HUB_DIVERGED, 0),
    ],
    ids=["no_repo", "in_sync", "hub_ahead", "different_takes", "larger_but_divergent"],
)
def test_classification_and_push_safety(hub, tmp_path, remote, local, status, divergent_at):
    hub(**remote)
    c = hub_mod.compare_with_hub(make_dataset(tmp_path, "ds", local), "me/ds")
    assert c.status == status
    assert bool(c.safe_to_push) is (status in (hub_mod.HUB_NO_REPO, hub_mod.HUB_IN_SYNC))
    if divergent_at is not None:
        assert c.first_divergent_episode == divergent_at


def test_hub_holding_an_exact_prefix_is_safe_to_append(hub, tmp_path):
    hub(episodes=[(1625, 1.0), (121, 2.0)])
    local = [(1625, 1.0), (121, 2.0), (469, 3.0), (311, 4.0), (438, 5.0), (456, 6.0)]
    c = hub_mod.compare_with_hub(make_dataset(tmp_path, "ds", local), "me/ds")
    assert c.status == hub_mod.HUB_BEHIND
    assert c.safe_to_push
    assert (c.local_episodes, c.remote_episodes) == (6, 2)
    assert c.revision == REVISION


def test_unreachable_hub_is_never_mistaken_for_an_empty_one(hub, tmp_path):
    hub(unreachable="connection reset")
    c = hub_mod.compare_with_hub(make_dataset(tmp_path, "ds", [(10, 1.0)]), "me/ds")
    assert c.status == hub_mod.HUB_UNKNOWN
    assert not c.safe_to_push
    assert "connection reset" in (c.error or "")


def test_unreadable_local_metadata_is_unknown_rather_than_raising(hub, tmp_path):
    hub(episodes=[(10, 1.0)])
    dataset = make_dataset(tmp_path, "ds", [(10, 1.0)])
    hub_mod.episode_metadata_files(dataset.root)[0].write_bytes(b"not a parquet file")
    c = hub_mod.compare_with_hub(dataset, "me/ds")
    assert c.status == hub_mod.HUB_UNKNOWN
    assert not c.safe_to_push


def test_fingerprints_follow_episode_content_not_its_file_layout(tmp_path):
    # re-chunking a dataset must not make it look like different data
    one = tmp_path / "one"
    write_episodes(one, [episode_row(i, 10 * i + 5, content=float(i)) for i in range(3)])
    split = tmp_path / "split"
    write_episodes(split, [episode_row(i, 10 * i + 5, content=float(i), file=1) for i in range(2)], file=1)
    write_episodes(split, [episode_row(2, 25, content=2.0, chunk=1)], chunk=1)

    assert hub_mod.episode_fingerprints(hub_mod.episode_metadata_files(one)) == hub_mod.episode_fingerprints(
        hub_mod.episode_metadata_files(split)
    )


def test_fingerprints_are_ordered_by_episode_index_across_files(tmp_path):
    root = tmp_path / "ds"
    # a resumed session opens a new metadata file, and the Hub may serve them in any order
    write_episodes(root, [episode_row(2, 30, content=3.0)], file=1)
    write_episodes(root, [episode_row(0, 10, content=1.0), episode_row(1, 20, content=2.0)], file=0)
    reference = tmp_path / "ref"
    write_episodes(reference, [episode_row(i, 10 * (i + 1), content=float(i + 1)) for i in range(3)])

    assert hub_mod.episode_fingerprints(hub_mod.episode_metadata_files(root)) == hub_mod.episode_fingerprints(
        hub_mod.episode_metadata_files(reference)
    )


ALL_STATUSES = [
    hub_mod.HUB_NO_REPO, hub_mod.HUB_IN_SYNC, hub_mod.HUB_BEHIND,
    hub_mod.HUB_AHEAD, hub_mod.HUB_DIVERGED, hub_mod.HUB_UNKNOWN,
]


@pytest.mark.parametrize("status", ALL_STATUSES)
def test_every_status_reports_all_three_counts_and_a_verdict(status):
    c = hub_mod.HubComparison(
        status, local_episodes=6, remote_episodes=2, revision=REVISION,
        first_divergent_episode=1, error="boom",
    )
    lines = hub_mod.describe_hub_comparison(c, "me/ds", recorded_episodes=2)
    assert len(lines) >= 2, f"{status} produced no verdict line"
    assert "local: 6" in lines[0]
    assert "recorded this session: 2" in lines[0]
    unsafe = status in (hub_mod.HUB_AHEAD, hub_mod.HUB_DIVERGED)
    assert ("WARNING" in " ".join(lines)) == unsafe


def test_comparable_statuses_name_the_commit_they_were_compared_against():
    for status in (hub_mod.HUB_IN_SYNC, hub_mod.HUB_BEHIND, hub_mod.HUB_AHEAD, hub_mod.HUB_DIVERGED):
        c = hub_mod.HubComparison(
            status, 6, remote_episodes=2, revision=REVISION, first_divergent_episode=1
        )
        body = " ".join(hub_mod.describe_hub_comparison(c, "me/ds", recorded_episodes=2)[1:])
        assert REVISION[:7] in body, f"{status} did not name the commit"


def test_behind_message_counts_the_gap_not_the_session():
    c = hub_mod.HubComparison(hub_mod.HUB_BEHIND, 6, remote_episodes=2, revision=REVISION)
    lines = hub_mod.describe_hub_comparison(c, "me/ds", recorded_episodes=2)
    body = " ".join(lines[1:])
    assert "gains 4 episode(s)" in body
    assert "for 6 total" in body


@pytest.mark.parametrize(
    "ask, answers",
    [
        (lambda: session.confirm("go?"),
         {"y": True, "yes": True, "YES": True, "": False, "n": False, "sure": False}),
        (lambda: session.confirm_phrase("risky", "overwrite"),
         {"overwrite": True, "y": False, "": False, "Overwrite": False}),
    ],
    ids=["confirm_anything_but_yes_is_no", "confirm_phrase_rejects_a_reflexive_yes"],
)
def test_confirmation_prompts(monkeypatch, ask, answers):
    monkeypatch.setattr(session, "flush_pending_stdin", lambda: None)
    for answer, expected in answers.items():
        monkeypatch.setattr(session, "prompt", lambda _text, a=answer: a)
        assert ask() is expected


def test_archive_moves_the_folder_aside_instead_of_deleting(tmp_path):
    root = tmp_path / "me" / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text('{"total_episodes": 3}')

    archived = recording.archive_dataset_root(root)

    assert not root.exists()
    assert archived.parent == root.parent
    assert archived.name.startswith("ds.superseded-")
    assert (archived / "meta" / "info.json").read_text() == '{"total_episodes": 3}'
