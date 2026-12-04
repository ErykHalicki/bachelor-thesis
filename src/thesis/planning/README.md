# planning

How a model picks an action at test time: the `actor:` block of an algorithm config
(`actors.py`), built over a model and called by `model.act(obs)`. Sits below `algorithms/`
in the layer order, so it never imports a model class: it drives the model only through
`encode`, `evaluate`, `encode_input`, `policy_action`, `linked` and `required_inputs`
(GenericModel's API).

| actor | picks the action by | streams it reads |
| --- | --- | --- |
| `policy` | the policy's output (sampled when exploring) | `policy` |
| `chain` | HIQL: a subgoal head, then the low policy on it | `steps` |
| `rerank` | the best of `samples` policy proposals by Q (or V after the world model) | `policy`, `q` or `value` + `model` |
| `mpc` | CEM through the world model, scored by V at the end or the latent goal distance | `model`, `value` or `goal` |
| `hierarchical` | an `mpc` over macro-actions picks a subgoal, an `mpc` below reaches it | `high`, `low` |
| `mcts` | progressive-widening tree search (`mcts.py`, gcsearch) | `policy`, `model`, `value` |

Every actor leaves `model.last_value` (its own value estimate of the choice, or None), which
the practice loop reads to claim success.

```yaml
actor:
  type: mcts
  policy: action
  model: next_state
  value: value
  state: state
  action_input: chunk
  noise: {sigma: 0.5}
  search: {sims: 24, gamma: 0.95, c: 0.7, k: 1.0, alpha: 0.5, stop_value: 0.95, hit_value: 0.95}
```
