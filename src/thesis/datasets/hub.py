"""Whether a local LeRobotDataset can be pushed over its Hub copy without destroying
episodes that exist only there: the two are compared episode by episode, by content
fingerprint, and only a push that adds to the Hub counts as safe."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq


# named from the local side (HUB_BEHIND = the Hub trails us). Only the first three
# can be pushed without risking data that exists nowhere else.
HUB_NO_REPO = "no_repo"
HUB_IN_SYNC = "in_sync"
HUB_BEHIND = "behind"
HUB_AHEAD = "ahead"
HUB_DIVERGED = "diverged"
HUB_UNKNOWN = "unknown"
SAFE_TO_PUSH = (HUB_NO_REPO, HUB_IN_SYNC, HUB_BEHIND)

# where an episode's bytes were filed, not what they are: re-chunking rewrites
# them without changing a recorded frame, so they stay out of the fingerprints
LAYOUT_COLUMN_SUFFIXES = ("chunk_index", "file_index")


class HubUnreachable(Exception):
    """The Hub copy may exist but could not be read, so its state is unknown."""


@dataclass(frozen=True)
class RemoteEpisodes:
    """What the Hub holds for a repo, read at a single commit."""

    revision: str  # full commit sha the fingerprints were read at
    fingerprints: list[str]


@dataclass(frozen=True)
class HubComparison:
    """Where the local recording folder stands against its Hub copy at upload time."""

    status: str
    local_episodes: int
    remote_episodes: int | None = None
    revision: str | None = None  # Hub commit the comparison was made against
    first_divergent_episode: int | None = None  # episode_index the two stop agreeing at
    error: str | None = None

    @property
    def safe_to_push(self) -> bool:
        return self.status in SAFE_TO_PUSH


def episode_metadata_files(root: Path) -> list[Path]:
    """The per-episode metadata parquet files of a lerobot dataset rooted at `root`."""
    return sorted((root / "meta" / "episodes").rglob("*.parquet"))


def episode_fingerprints(paths: list[Path]) -> list[str]:
    """One content hash per episode, ordered by episode_index.

    Hashes lerobot's own per-episode metadata row: length, tasks, frame range, video
    timestamps, and the per-feature statistics (min/max/mean/std/quantiles) of every
    recorded signal, cameras included. Those statistics are computed from the frames
    themselves, so two recordings hash alike only if they hold the same data -- which is
    what makes this an identity check rather than an educated guess. Both sides of a
    comparison are read through this same parquet path, so the values being hashed are
    the same doubles bit for bit.
    """
    rows: list[dict] = []
    for path in paths:
        table = pq.read_table(path)
        content = [name for name in table.schema.names if not name.endswith(LAYOUT_COLUMN_SUFFIXES)]
        rows.extend(table.select(content).to_pylist())
    rows.sort(key=lambda row: row["episode_index"])
    return [hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest() for row in rows]


def fetch_remote_episodes(repo_id: str) -> RemoteEpisodes | None:
    """Per-episode fingerprints of `repo_id` on the Hub, or ``None`` if no such dataset repo
    exists or one exists but was never pushed to. Raises HubUnreachable when the repo may
    hold data that could not be read, so a network failure is never read as an empty Hub.

    Everything is read at one commit, resolved up front: the Hub repo is a git repo that
    can be pushed to while this runs, and a comparison spread across two commits could
    describe a state that never existed. Only the small meta/episodes parquet files are
    downloaded, into the Hub's own cache, so this never touches the local recording folder
    and is safe to call for a repo we are writing to.
    """
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError

    api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type="dataset")
        files = api.list_repo_files(repo_id, repo_type="dataset", revision=info.sha)
    except RepositoryNotFoundError:
        return None
    except Exception as e:
        raise HubUnreachable(str(e)) from e
    if info.sha is None:
        raise HubUnreachable("the Hub reported no commit for this repo")
    revision = info.sha

    episode_files = sorted(
        f for f in files if f.startswith("meta/episodes/") and f.endswith(".parquet")
    )
    if not episode_files:
        # an empty repo was created but never pushed to, and is safe to push to; metadata
        # with no findable episodes is a layout this script does not know
        if not any(f.startswith("meta/") for f in files):
            return None
        raise HubUnreachable(f"no meta/episodes/*.parquet at commit {revision[:7]}")

    try:
        downloaded = [
            Path(
                hf_hub_download(
                    repo_id=repo_id, filename=f, repo_type="dataset", revision=revision
                )
            )
            for f in episode_files
        ]
        return RemoteEpisodes(revision, episode_fingerprints(downloaded))
    except Exception as e:
        raise HubUnreachable(str(e)) from e


def compare_with_hub(dataset, repo_id: str) -> HubComparison:
    """Classify the local recording folder against its Hub copy, episode by episode.

    push_to_hub uploads the whole local folder through upload_folder, which overwrites
    files sharing a path and never deletes remote-only ones. Appending is therefore only
    safe when the Hub holds exactly a prefix of what we hold: otherwise a push either
    replaces remote episodes with unrelated local ones, or strands remote data files under
    metadata that no longer references them.

    "Exactly a prefix" is settled by comparing per-episode content fingerprints (see
    episode_fingerprints), so a second machine recording into the same repo_id is caught
    however closely its episodes happen to line up with ours in count and length.

    Never raises: this runs while the session is already shutting down, and a comparison
    that cannot be made is reported as HUB_UNKNOWN -- which gates the push behind the typed
    confirmation -- rather than replacing whatever ended the session.
    """
    try:
        local = episode_fingerprints(episode_metadata_files(Path(dataset.root)))
    except Exception as e:
        return HubComparison(
            HUB_UNKNOWN, int(dataset.meta.total_episodes), error=f"local metadata unreadable: {e}"
        )
    try:
        remote = fetch_remote_episodes(repo_id)
    except Exception as e:
        return HubComparison(HUB_UNKNOWN, len(local), error=str(e))
    if remote is None:
        return HubComparison(HUB_NO_REPO, len(local))

    shared = min(len(local), len(remote.fingerprints))
    first_divergent = next(
        (i for i in range(shared) if local[i] != remote.fingerprints[i]), None
    )
    if first_divergent is not None:
        status = HUB_DIVERGED
    elif len(remote.fingerprints) > len(local):
        status = HUB_AHEAD
    elif len(remote.fingerprints) == len(local):
        status = HUB_IN_SYNC
    else:
        status = HUB_BEHIND
    return HubComparison(
        status,
        len(local),
        remote_episodes=len(remote.fingerprints),
        revision=remote.revision,
        first_divergent_episode=first_divergent,
    )


def describe_hub_comparison(c: HubComparison, repo_id: str, recorded_episodes: int) -> list[str]:
    """The three counts that matter -- what is local, what is on the Hub, what this session
    added -- followed by what uploading would actually do. Kept separate from the prompt so
    the wording can be exercised without a recording session."""
    on_hub = {HUB_NO_REPO: "none yet", HUB_UNKNOWN: "unknown"}.get(c.status, str(c.remote_episodes))
    lines = [
        f"Episodes -- local: {c.local_episodes} | on the Hub: {on_hub} | "
        f"recorded this session: {recorded_episodes}"
    ]
    if c.status == HUB_NO_REPO:
        lines.append(f"Uploading creates '{repo_id}' with all {c.local_episodes} local episode(s).")
        return lines
    if c.status == HUB_UNKNOWN:
        lines.append(f"Could not compare '{repo_id}' with its Hub copy: {c.error}")
        lines.append("Uploading would push the whole local dataset blind, over whatever is there.")
        return lines
    if c.remote_episodes is None:
        return lines

    at = f"at commit {c.revision[:7]}" if c.revision else "on the Hub"
    if c.status == HUB_IN_SYNC:
        lines.append(
            f"The Hub {at} holds these same {c.remote_episodes} episode(s), frame statistics and "
            "all. Uploading changes nothing unless a previous push was interrupted partway."
        )
    elif c.status == HUB_BEHIND:
        lines.append(
            f"The Hub {at} holds exactly the first {c.remote_episodes} of these episodes. "
            f"Uploading pushes the whole local dataset, so the Hub gains "
            f"{c.local_episodes - c.remote_episodes} episode(s), for {c.local_episodes} total."
        )
    elif c.status == HUB_AHEAD:
        lines.append(
            f"WARNING: the Hub {at} has {c.remote_episodes - c.local_episodes} episode(s) this "
            f"local copy does not. Uploading would strand their files on the Hub under "
            f"{c.local_episodes}-episode metadata, corrupting the dataset."
        )
    elif c.status == HUB_DIVERGED and c.first_divergent_episode == 0:
        lines.append(
            f"WARNING: the Hub {at} holds a different recording -- the two disagree from their "
            "very first episode. Uploading would overwrite the Hub's."
        )
    elif c.status == HUB_DIVERGED:
        lines.append(
            f"WARNING: this copy and the Hub {at} share their first {c.first_divergent_episode} "
            f"episode(s) but hold different recordings from episode_index "
            f"{c.first_divergent_episode} on. Uploading would overwrite the Hub's from there."
        )
    return lines
