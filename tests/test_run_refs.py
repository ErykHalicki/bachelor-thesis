"""resume_map/load_map: the per-run fallbacks behind multirun resume. A multirun shares
every override across its arms, so the maps are passed once and each arm picks its own
entry -- keyed by its wandb name or by the `run=` arm it was launched with. The scalar
keys always win over the maps."""

import pytest
from omegaconf import OmegaConf

from main import resolve_run_refs


@pytest.mark.parametrize(("cfg", "arm", "expected"), [
    pytest.param(dict(name="a", resume="rid", load="/x.pt"), None, ("rid", "/x.pt"),
                 id="scalars_pass_through"),
    pytest.param(dict(name="a", resume_map={"a": "rid_a", "b": "rid_b"},
                      load_map={"a": "/a.pt", "b": "/b.pt"}), None, ("rid_a", "/a.pt"),
                 id="maps_resolve_by_name"),
    pytest.param(dict(name="c", resume_map={"a": "rid_a"}, load_map={"a": "/a.pt"}), None,
                 (None, None), id="missing_entry_means_fresh"),
    pytest.param(dict(name="a", resume="explicit", resume_map={"a": "rid_a"}), None,
                 ("explicit", None), id="scalar_wins_over_map"),
    pytest.param(dict(resume_map={"a": "rid_a"}), None, (None, None), id="no_name"),
    pytest.param(dict(name="a"), None, (None, None), id="no_maps"),
    # a jobspec that relabels the run with `name=` still keys its map by the arm, the only
    # name its `run=` sweep line carries; matching `name` alone silently trained from scratch
    pytest.param(dict(name="pnpt_act", resume_map={"act_b601_pnpt": "licb7s5e"},
                      load_map={"act_b601_pnpt": "/tmp/ck_licb7s5e.pt"}), "act_b601_pnpt",
                 ("licb7s5e", "/tmp/ck_licb7s5e.pt"), id="maps_resolve_by_arm"),
    pytest.param(dict(name="a", resume_map={"a": "rid_a", "arm": "rid_arm"}), "arm",
                 ("rid_a", None), id="name_wins_over_arm"),
    pytest.param(dict(name="a", resume_map={"b": "rid_b"}), "arm", (None, None),
                 id="arm_miss_still_means_fresh"),
])
def test_resolve_run_refs(cfg, arm, expected):
    assert resolve_run_refs(OmegaConf.create(cfg), arm) == expected
