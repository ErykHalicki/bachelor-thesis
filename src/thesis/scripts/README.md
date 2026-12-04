# scripts/

Entry points that don't belong in `main.py`'s Hydra flow. Each takes `--help`.

```bash
source .venv/bin/activate

# float the B601 follower on its own gravity model, so it can be pushed by hand
./src/thesis/scripts/b601/gravity_compensation.sh

# answer action-chunk requests from a GPU box, for on-robot rollouts
./src/thesis/scripts/serve.sh
```

Teleoperating and recording are not scripts: they are the same rollout session a policy is
deployed in, with the leader arm as the actor (`thesis.envs.teleop`):

```bash
python main.py run=b601_teleop                                   # drive the arm, record nothing
python main.py run=b601_record eval.repo_id=<user>/<dataset>     # record, resume, push to the Hub
python main.py run=b601_genesis_demos                            # scripted demos in Genesis, unattended
```

The b601 scripts need the `b601` extra (`uv pip install -e ".[b601]"`). They detect the
arms' USB ports on first run and cache them in `src/thesis/scripts/b601/.env` — delete it
to force re-detection after a cable swap.

Full operating reference, including the recording workflow:
**[docs/.claude/b601-scripts.md](../../../docs/.claude/b601-scripts.md)**.
