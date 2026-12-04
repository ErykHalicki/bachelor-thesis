# configs

Hydra config groups. A command picks one option per group; a `run/` file is a workflow
entry point that pre-selects the groups a workflow always uses, and the rest stay open:

```bash
source .venv/bin/activate
python main.py run=goal_pusht algorithm=gc_gcbc          # goal reaching on Push-T, GCBC
python main.py run=b601_genesis_train algorithm=ht_b601_genesis
python main.py experiment=base dataset=pusht_expert algorithm=lewm_pusht eval=holdout
```

`base.yaml` is Hydra's default config and the entry point. It owns the run-level keys
(`debug`, `wandb`, `resume`/`load`, `posthoc_prefix`, `seed`), and any of them can be
overridden on the CLI or by a run config.

The groups other than `run/` hold types: a method, a dataset, an eval, a rig. A study's
runs live in `run/`, one subfolder per study.

## The groups

| group | holds |
| --- | --- |
| `run/` | workflow entry points (training per environment, collection, recording, teleop, the real-arm eval, smoke) and study runs; subfolders group a study's runs: `run/<study>/<arm>.yaml` is `run=<study>/<arm>`, and an arm can build on another with `- /run/<name>` in its defaults |
| `algorithm/` | a method: its modality spec, encoders, losses and actor. `*_common` files are a family's shared body; `gc_env/` and `jepa_env/` say what a state, goal or frame is in each environment |
| `dataset/` | which repo, which episodes, which columns |
| `eval/` | how a trained model is scored: held-out loss, goal reaching in a sim, rollouts on a rig |
| `experiment/` | training-loop recipes (batch size, steps, checkpoint cadence); `experiment.tasks` picks the stages |
| `embodiment/` | the physical rig an on-robot eval drives |
| `mixture/` | the embodiments and RLDS datasets a cross-embodiment mixture reads |
| `sim/`, `sim_scene/` | simulator settings; the Genesis world around a simulated arm |

`algorithm/vision/` is a group nested inside `algorithm/`: it holds the camera head,
chosen with `- override vision: <option>` at the END of an algorithm's defaults list.

A finished run is changed by `algorithm.*` overrides (CLI or an eval's `model_overrides`),
never by editing its yaml: a post-hoc eval rebuilds the model from the config the run stored.

## Reference

- **[docs/.agents/config-spec.md](../docs/.agents/config-spec.md)**: every key of the modality spec:
  `conditioning`/`predict` entries, encoders, losses, A2A sources, augmentation, probes.
