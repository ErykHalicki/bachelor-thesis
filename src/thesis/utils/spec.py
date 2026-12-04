ACTION = "action"


def is_sampled(step):
    """Whether an index step names a sampled row (`"@goal"`) rather than a relative offset."""
    return isinstance(step, str) and step.startswith("@")


def _parse_part(part):
    if isinstance(part, str):
        if part.strip().startswith("@"):
            return [part.strip()]
        if ".." in part:
            lo, hi = part.split("..")
            hi, _, step = hi.partition(":")
            step = int(step) if step.strip() else 1
            if step <= 0:
                raise ValueError(f"range step must be positive in '{part}'")
            return list(range(int(lo), int(hi) + 1, step))
    return [int(part)]


def parse_index(index):
    """Index spec -> list of ints, plus `"@name"` tokens for sampled rows.

    Accepts a list, or a compact string of comma-separated entries where each entry is an
    int, an inclusive range "a..b", or "@name":
        "0..47"        -> [0, 1, ..., 47]
        "-12..-1"      -> [-12, -11, ..., -1]
        "-8..-2, 0"    -> [-8, -7, ..., -2, 0]
        "5..30:5"      -> [5, 10, ..., 30]   (a strided range, upper bound inclusive if hit)
        "@goal"        -> ["@goal"]   (the row the algorithm's `samples.goal` draws)
    An `"@name"` entry is not a relative offset: the dataset draws it per sample by the
    algorithm's `samples:` block (datasets/samples.py), e.g. a hindsight goal, and at eval
    it comes from the goal the actor is given.
    """
    if isinstance(index, int):
        return [index]
    parts = index.split(",") if isinstance(index, str) else index
    return [i for part in parts for i in _parse_part(part)]


def spec_fields(name, spec):
    """The batch fields a spec entry reads, always as a list.

    `from` is normally one field name (default: the entry name). A list instead means the
    entry reads several fields with one window and stitches them into a single input --
    two camera views side by side through one encoder pass, rather than a token stream
    each. Everything downstream of the stitch sees one stream.
    """
    if "parts" in spec:
        return []
    field = spec.get("from", name)
    return [field] if isinstance(field, str) else [str(f) for f in field]


def tokens_per_step(spec):
    """Tokens one index step of a stream contributes: views * grid area, summed over its
    `parts` for a composite stream."""
    if "parts" in spec:
        return sum(tokens_per_step(p) for p in spec["parts"].values())
    grid = tuple(spec.get("grid", (1, 1)))
    return int(spec.get("views", 1)) * int(grid[0]) * int(grid[1])


# what a part takes from its composite stream: where and when it is read
PART_INHERITS = ("index", "raw_index", "fps", "via", "act_only")


def raw_index(spec):
    """The raw rows a spec entry's batch field is loaded at, defaulting to its `index`.

    They differ when one index step of a stream is made of several raw rows: a V-JEPA
    tubelet is 2 frames, so `index` counts tubelets while `raw_index` lists the frames
    they are built from, `raw_steps_per_index` of them per index step, in order. It is
    also where a stream's raw sampling rate lives -- 10 frames at 5 fps out of a 30 fps
    recording is a `raw_index` strided by 6.

    Dataset backends load `raw_index`; the trunk's token layout and RoPE positions read
    `index`. With one raw row per index step (everything but true tubelets) they are the
    same list and neither side has to know the difference.
    """
    return spec.get("raw_index", spec["index"])


def split_index(index):
    """parse_index split into (sorted relative int offsets, sampled row names in order)."""
    steps = parse_index(index)
    sampled = [s[1:] for s in steps if is_sampled(s)]
    relative = sorted(s for s in steps if not is_sampled(s))
    return relative, sampled


def sampled_names(*specs):
    """Every sampled row name (`"@name"` index steps) the spec dicts' entries read, sorted."""
    names = set()
    for spec in specs:
        for entry in dict(spec or {}).values():
            if hasattr(entry, "get") and "index" in entry:
                names.update(split_index(raw_index(entry))[1])
    return sorted(names)


def window_lengths(modality_spec):
    """`{key: {"index": ...}} -> {key: len(index)}`."""
    return {key: len(parse_index(spec["index"])) for key, spec in modality_spec.items()}


def flow_source_entries(predict_spec):
    """Pseudo spec entries for the raw windows that `source:` blocks of flow streams read
    (A2A seeding, see algorithms/README.md): `{"<stream>.source": {"from": ..., "index": ...}}`.

    Only field-mode sources (those naming a batch field via `from`/`index`) appear here;
    a stream-mode source (`stream:`) reuses an encoded conditioning stream and needs no
    rows of its own. Dataset backends fold these into their window unions exactly like
    real entries, so the seed rows arrive in the batch; the algorithm registers matching
    selectors. A sampled row (`"@goal"`) is rejected: a seed is history.
    """
    out = {}
    for name, spec in dict(predict_spec or {}).items():
        src = spec.get("source") if hasattr(spec, "get") else None
        if not src or src.get("stream"):
            continue
        if "index" not in src:
            raise ValueError(
                f"flow stream '{name}': a field-mode `source:` needs an `index` naming "
                f"the raw rows that seed it (or use `stream:` to reuse an encoded stream)"
            )
        if any(is_sampled(s) for s in parse_index(src["index"])):
            raise ValueError(
                f"flow stream '{name}': a source seed is history; a sampled row is not allowed"
            )
        out[f"{name}.source"] = {
            "from": src.get("from") or spec.get("from", name),
            "index": src["index"],
        }
    return out


def action_entry(modality_spec):
    """`(name, field)` of the entry carrying the robot's actions, or None if there is none.

    Stream names are otherwise arbitrary, but a few things have to know which stream the
    actions are: how long a chunk is, which prediction a rollout executes, and which
    statistics unnormalize it back into the arm's units. An entry claims that with
    `role: action`; without one, an entry reading the `action` field claims it by
    convention, which is what every config did before the role existed.

    Two claimants is a build-time error rather than a first-past-the-post pick, since
    every caller assumes exactly one.
    """
    for name, entry in modality_spec.items():
        role = entry.get("role")
        if role is not None and role != ACTION:
            raise ValueError(
                f"entry '{name}' declares unknown role '{role}'; the only role is '{ACTION}'."
            )
    claimed = [n for n, e in modality_spec.items() if e.get("role") == ACTION]
    found = claimed or [n for n, e in modality_spec.items() if e.get("from", n) == ACTION]
    if len(found) > 1:
        raise ValueError(
            f"entries {sorted(found)} all carry actions; exactly one may. "
            f"Mark it with `role: {ACTION}`."
        )
    if not found:
        return None
    return found[0], modality_spec[found[0]].get("from", found[0])


# The environment contract: an environment `provides` a set of keys, whatever acts in it (a
# learned policy, a scripted expert, a teleoperator, a training algorithm, an evaluator)
# `requires` one, and nothing runs unless the first covers the second. Keys are the dataset
# column names a sensor fills (`observation.state`, `observation.images.<camera>`,
# `observation.depth.<camera>`), or `privileged.<name>` for what only a simulator knows or can
# do: object poses, its full state, putting the world into a chosen state, judging success.
# A real robot provides no privileged key, so nothing that needs one can be pointed at it.
PRIVILEGED = "privileged."


def check_requirements(requires, provides, actor="the policy", env="this environment"):
    """Raise unless every key `actor` requires is one `env` provides."""
    missing = sorted(set(requires) - set(provides))
    if not missing:
        return
    privileged = [k for k in missing if k.startswith(PRIVILEGED)]
    lines = [f"{actor} needs {missing}, which {env} does not provide."]
    if privileged:
        lines.append(f"{privileged} is privileged simulator state: only a simulator can supply it, never a real robot.")
    lines.append(f"{env} provides: {sorted(provides)}")
    raise ValueError("\n".join(lines))


def _plain_block(block):
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(block):
            block = OmegaConf.to_container(block, resolve=True)
    except ImportError:
        pass
    return {str(k): dict(v) for k, v in dict(block or {}).items()}


def expand_spec(block, *others):
    """A `conditioning`/`predict` block as plain dicts with every `like:` resolved.

    `like: <entry>` copies another entry (its `type`, `via` and `residual` excepted) under
    the entry's own keys, so a stream read at another row keeps one definition:
    `next_state: {like: state, index: "10", via: null}`. The name is looked up in this
    block, then in `others` (pass the conditioning block when expanding `predict`, so a
    predicted stream can be `like` a conditioning one). Every reader of a spec (the model,
    the datasets) goes through this."""
    raw = _plain_block(block)
    pools = [raw] + [_plain_block(o) for o in others]
    out = {}
    for name, entry in raw.items():
        entry, seen = dict(entry), [(0, name)]
        while "like" in entry:
            base = entry.pop("like")
            where = next((i for i, pool in enumerate(pools) if base in pool), None)
            if where is None or (where, base) in seen:
                why = "a cycle" if where is not None else "not a spec entry"
                raise ValueError(f"'{name}' is like '{base}', which is {why}")
            seen.append((where, base))
            inherited = {k: v for k, v in pools[where][base].items()
                         if k not in ("type", "via", "residual")}
            entry = {**inherited, **entry}
        out[name] = entry
    return _expand_parts(out)


def _expand_parts(block):
    """A composite stream (`parts: {name: spec}`) is one stream to the model -- its parts'
    tokens side by side per step, narrower parts zero-padded to the widest `dim` -- but its
    parts are ordinary entries to the data: each becomes `<stream>.<part>`, read at the
    stream's rows, and marked `part_of`. The composite keeps `parts` as {entry: spec} and
    has no `from` of its own. `like:` copies `parts`, so a stream like a composite one is
    composite at its own rows:

        state: {index: "0", parts: {scene: {from: observation.image, ...}, proprio: {...}}}
        next_state: {like: state, index: "10"}   # next_state.scene, next_state.proprio
    """
    out = {}
    for name, entry in block.items():
        parts = entry.get("parts")
        if not parts:
            out[name] = entry
            continue
        if "from" in entry:
            raise ValueError(f"composite stream '{name}' reads its parts' fields, not `from`")
        entry = dict(entry)
        subs = {}
        for part, pspec in dict(parts).items():
            sub = {k: entry[k] for k in PART_INHERITS if k in entry}
            sub.update({k: v for k, v in dict(pspec).items() if k not in PART_INHERITS})
            sub["part_of"] = name
            subs[f"{name}.{part}"] = sub
        entry["parts"] = subs
        entry["dim"] = max(int(p["dim"]) for p in subs.values())
        out[name] = entry
        out.update(subs)
    return out
