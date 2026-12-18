# configs

Hydra config groups. A command picks one option per group; a `run/` file is a workflow
entry point that pre-selects the groups a workflow always uses, and the rest stay open:

```bash
source .venv/bin/activate
python main.py run=value_genesis                          # the goal-conditioned value on Genesis data
python main.py run=value_oxe algorithm/encoder@algorithm=resnet18      # on Open-X, ResNet-18 instead of DINOv3 ViT-B
python main.py run=agent_genesis                          # the agent harness on the Genesis rig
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
| `algorithm/` | a method: its modality spec, encoders, losses and actor. `*_common` files are a family's shared body; `observation/` says what a state and a goal are in each setup, and `encoder/` is the frozen image backbone the cameras go through |
| `dataset/` | which repo, which episodes, which columns |
| `eval/` | how a trained model is scored: held-out loss, goal reaching in a sim, rollouts on a rig |
| `experiment/` | training-loop recipes (batch size, steps, checkpoint cadence); `experiment.tasks` picks the stages |
| `embodiment/` | the physical rig an on-robot eval drives |
| `mixture/` | the embodiments and RLDS datasets a cross-embodiment mixture reads |
| `sim/`, `sim_scene/` | simulator settings; the Genesis world around a simulated arm |

`algorithm/observation/` and `algorithm/encoder/` are groups nested inside `algorithm/`,
chosen with `algorithm/observation@algorithm=<setup>` and `algorithm/encoder@algorithm=<backbone>`.
Two values cross between them: an encoder file states the token width (`image_dim`) and
defines `encoders.image`; an observation file states the grid that backbone is pooled to
(`backbone_grid`) and the tokens per camera the trunk sees (`image_grid`), and names an
encoder on its camera parts: `image` itself, or one chained after it. Anything else an
observation needs, such as Open-X's per-embodiment proprio layer or its pixel unshuffle of
the backbone's patch tokens, is its own encoder in the observation file.

A finished run is changed by `algorithm.*` overrides (CLI or an eval's `model_overrides`),
never by editing its yaml: a post-hoc eval rebuilds the model from the config the run stored.

## Reference

- **[docs/.agents/config-spec.md](../docs/.agents/config-spec.md)**: every key of the modality spec:
  `conditioning`/`predict` entries, encoders, losses, A2A sources, augmentation, probes.
