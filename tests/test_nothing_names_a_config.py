"""No test and no library code names a shipped config. Scripts may.

A config is chosen by whoever launches a run, and the launchers are `scripts/` and `debug/`
(job files included): they may name the config they launch. Below them, code that names one
(`run=value_genesis` in a test, `scene_config="cube_zed"` as a default in `envs/`) breaks
when that file is renamed, retuned or deleted, and keeps alive a config nothing else uses.
Library code takes the config, or its file, as an argument; a test builds the config it
needs inline, or writes a config tree of its own in `tmp_path` when the config system is
what it tests.

Checked on every string literal in `tests/`, `main.py` and `src/thesis` outside `scripts/`
and `debug/` (docstrings and comments are free, so usage examples can name a config):

1. No literal names a shipped config: as a path (`eval/b601`), an override (`run=b601_irl`,
   `algorithm/encoder@algorithm=resnet18`) or a defaults entry (`/eval: b601`).
2. No literal reaches the shipped config tree (`configs`, `configs/...`), so nothing can
   load a file from it by a name the checks cannot see. The exceptions are listed with
   their reasons: DOORWAYS in source, and `test_configs.py`, which composes whatever it
   finds there.
3. A doorway holds no literal that is a shipped config's bare name (`"cube_zed"`).
"""

import ast
import pathlib
import re

TESTS = pathlib.Path(__file__).resolve().parent
REPO = TESTS.parent
CONFIGS = REPO / "configs"
# the launchers: they pick the configs, so they may name them
LAUNCHERS = ("scripts", "debug")
SOURCE = sorted(p for p in (REPO / "src" / "thesis").rglob("*.py")
                if p.relative_to(REPO / "src" / "thesis").parts[0] not in LAUNCHERS) + [REPO / "main.py"]
GLOBS_THE_TREE = {"test_configs.py"}
# the source files that open the shipped config tree, and what for; none picks a file by a
# name of its own
DOORWAYS = {
    "main.py": "Hydra's entry point; lists the runs when none is chosen",
    "src/thesis/utils/ckpt_utils.py": "recomposes the choices a finished run stored",
    "src/thesis/experiments/agent/calibration.py": "the rig's camera poses, a file the harness writes",
    "src/thesis/experiments/agent/server.py": "the rig's lens calibrations, found by camera serial",
    "src/thesis/envs/binding.py": "loads the sim binding a config names",
}
# a test's fake absolute paths (`/rig/configs/...`) reach nothing
REACHES_FROM_TESTS = re.compile(r"^configs(/|$)")
REACHES = re.compile(r"(^|/)configs(/|$)")
# Hydra resolves `config_path` beside the file that gives it, and `config_name` is the entry
# config it was told to start from
HYDRA_ENTRY = {"config_path", "config_name"}


def shipped():
    """(group, name) of every shipped config: `eval/b601.yaml` is ("eval", "b601")."""
    files = (p.relative_to(CONFIGS).with_suffix("") for p in CONFIGS.rglob("*.yaml"))
    return sorted((p.parent.as_posix(), p.name) for p in files if p.parent.as_posix() != ".")


def naming(group, name):
    group, name = re.escape(group), re.escape(name)
    return re.compile(
        rf"(?<![\w.])/?{group}(?:/|(?:@[\w.]+)?\s*[=:]\s*){name}(?![\w/])")


def literals(tree):
    """(line, text, keyword) of every string literal that is not a docstring; `keyword` is the
    argument name when the literal is passed as `name="..."`."""
    skip, keyword = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skip.add(id(first.value))
        if isinstance(node, ast.keyword):
            keyword[id(node.value)] = node.arg
    return [(node.lineno, node.value, keyword.get(id(node))) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip]


def named(text, patterns):
    return [f"names the shipped config {group}/{name}"
            for (group, name), pattern in patterns.items() if pattern.search(text)]


def violations(path, patterns, reaches=REACHES, may_reach=False):
    """What one Python file does that the rules forbid."""
    where = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.name
    bare = {name for _, name in patterns} if may_reach else set()
    found = []
    for line, text, keyword in literals(ast.parse(path.read_text())):
        problems = named(text, patterns)
        if keyword not in HYDRA_ENTRY:
            if not may_reach and reaches.search(text):
                problems.append("reaches the shipped config tree")
            if text in bare:
                problems.append(f"names the shipped config {text}")
        found += [f"{where}:{line} {problem}: {text!r}" for problem in problems]
    return found


def patterns():
    found = {key: naming(*key) for key in shipped()}
    assert found, "no shipped configs found"
    return found


def test_no_test_names_a_shipped_config():
    pats = patterns()
    found = [v for path in sorted(TESTS.rglob("*.py")) if path != pathlib.Path(__file__).resolve()
             for v in violations(path, pats, REACHES_FROM_TESTS, may_reach=False)
             if not (path.name in GLOBS_THE_TREE and "reaches" in v)]
    assert not found, "tests depend on shipped configs:\n  " + "\n  ".join(found)


def test_no_source_file_names_a_shipped_config():
    pats = patterns()
    found = [v for path in SOURCE
             for v in violations(path, pats, may_reach=path.relative_to(REPO).as_posix() in DOORWAYS)]
    assert not found, ("library code depends on shipped configs (take the config or its file as an "
                       "argument, or name it from a script):\n  " + "\n  ".join(found))


def test_every_doorway_is_still_one():
    """A file leaves DOORWAYS when it stops opening the config tree."""
    for name in DOORWAYS:
        path = REPO / name
        assert path.is_file(), f"{name} is listed as a doorway and does not exist"
        opens = any(REACHES.search(text) for _, text, _ in literals(ast.parse(path.read_text())))
        assert opens, f"{name} no longer opens the config tree; take it out of DOORWAYS"


def test_the_checks_catch_each_way_of_naming_a_config(tmp_path):
    pats = {("eval", "rig_a"): naming("eval", "rig_a"),
            ("algorithm/encoder", "small"): naming("algorithm/encoder", "small")}
    path = tmp_path / "case.py"

    def count(source, **kw):
        path.write_text(source + "\n")
        return len(violations(path, pats, **kw))

    for source, expected in {
        'compose("base", overrides=["eval=rig_a"])': 1,
        'compose("eval/rig_a")': 1,
        'x = "- override /eval: rig_a"': 1,
        'x = ["algorithm/encoder@algorithm=small"]': 1,
        'x = root / "configs"': 1,
        'x = "configs/embodiment/arm.yaml"': 1,
        'x = root / f"configs/sim_scene/{name}.yaml"': 1,
        'def load(scene="rig_a"): ...': 0,
        'hydra.main(config_path="configs", config_name="main")': 0,
        'x = f"run={name}"': 0,
        'x = "eval=rig_a_wide"': 0,
        'x = "retrieval=rig_a"': 0,
        'def f():\n    """eval=rig_a is named in prose only."""': 0,
        'x = "eval=mine"  # not eval=rig_a': 0,
    }.items():
        assert count(source) == expected, source
    # a doorway may open the tree, and may not hold a config's bare name
    assert count('x = root / "configs"', may_reach=True) == 0
    assert count('def load(scene="rig_a"): ...', may_reach=True) == 1
    assert count('compose(config_name="small")', may_reach=True) == 0
    assert count('x = "/rig/configs/cameras.yaml"', reaches=REACHES_FROM_TESTS) == 0
