# algorithms

The method layer: models, losses and the inference API. It imports `planning`, `datasets`
(the `samples` draws) and `utils` below it, never `envs` or `experiments`.

The modality spec and the batch contract it implies are documented in
[docs/.agents/config-spec.md](../../../docs/.agents/config-spec.md). In this layer, the
`PredictiveModel` base is the only code that reads `from`/`encoder`; the trunks it feeds
see only geometry keys and tensors.

## One model, every method in config

There is one model class, `GenericModel` (`name: generic_model`). Every method is a config
over it: flow policies, next-latent world models, goal-conditioned values and policies. The
shipped one is the goal-conditioned value (`gc_trl`). Adding a method is a config change,
not a subclass. The pieces:

- **Streams.** `conditioning:` entries are inputs; `predict:` entries are outputs, each
  with a `type`:
  - `flow`: seeds noise and targets `x1 - x0`.
  - `direct`: reads its `input` stream's tokens and targets the next latent.
  - `mse` / `ht`: learned-query regression.
  - `value`: a targetless query head, with `link: sigmoid | identity`.
  - `gaussian`: a policy head, with `squash: tanh | bounded | none`.
- **`like: <entry>`** copies another entry (except its `type`, `via` and `residual`), so a
  stream read at another row keeps one definition, e.g. `next_state: {like: state, index: 10}`.
- **Composite streams.** `parts: {name: spec}` is one stream to the model: its parts'
  tokens sit side by side per step, zero-padded to the widest `dim`. To the data, each part
  is an ordinary entry `<stream>.<part>`. The B601's state is camera tokens plus joints this
  way, so every net and world model reads and predicts both.
- **Sampled rows.** An index of `@name` is drawn per sample by the `samples:` block, using
  `datasets/samples.py`:
  - kinds: final, hindsight, between, ahead;
  - this is how hindsight goals, waypoints and subgoals are made;
  - the batch carries the drawn offsets as `sample.<name>`;
  - at act time the goal fills those rows (`model.goal_fields`).
- **Nets.** `model:` is one trunk, `type: transformer | mlp`. `nets: {name: {streams, inputs,
  model}}` splits the predict streams over separate trunks, each reading only its
  `inputs`: a critic, a value, a policy and a world model that share nothing. A
  `via: null` stream listed in `inputs` (the action chunk) is a token input of that net
  alone.
- **Targets.** `targets: {net: rate}` keeps EMA copies, updated by `after_step()`.
  `evaluate(streams, latent, inputs=, params=live | target | frozen)` runs any net on any
  latents. Frozen means live weights detached, so an actor's gradient reaches only its
  input.
- **Residual world models.** On an mse stream, `residual: <state stream>` regresses the
  change in units of a running per-token, per-dim std (`delta_std_<stream>`) and returns
  states at inference.
- **Losses** (`losses:`):
  - `prediction`, `flow`, `ht`, `sigreg`, ... in `losses.py`;
  - the RL terms in `rl_losses.py`: `td`, `trl`, `awr`, `ddpg`, `sac`, `infonce`, `reach`,
    `imagine` (Dreamer), `multistep`.
- **Actors** (`actor:`, in `planning/actors.py`): `policy`, `chain` (HIQL), `rerank`, `mpc`
  (CEM, value or latent-distance cost), `hierarchical` (H-JEPA), `mcts` (gcsearch).
  `model.act(obs)` runs the configured actor; an eval may swap it with `set_actor`.

`configs/algorithm/gc_trl.yaml` is the method; it names an observation file
(`observation/*`) for its state and goal streams and an encoder file (`encoder/*`) for the
image backbone, so the value runs on Open-X or the B601 unchanged.

## Other modules

`lerobot_policy.py` wraps LeRobot's own policies (ACT, diffusion, pi0, SmolVLA) behind the
same API. `pixel_decoder.py` decodes latents back to pixels: a pixel probe is a GenericModel config
with a `pixel_decoder` encoder, `ae_recon` terms and `trainable:` naming only the decoder.
