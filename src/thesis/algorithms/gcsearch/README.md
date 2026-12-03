# gcsearch: goal-conditioned search and serial practice

A learned goal value, goal policy, chunk Q-function and world model on one feature vector z
per observation, progressive-widening MCTS over them, and serial practice (one world, no
resets, success judged by the value) that improves all of them after every episode. Ported
from the state Push-T prototype in `scratch/gc_search`, and generalized to OCBench from state
or from camera frames.

## Pieces

| module | contents |
|---|---|
| `envs/` | batched goal-reaching envs on the device: `pusht` (PyTorch physics port, CUDA graph), `ocbench` (MJWarp block tasks, `observation: state` or `pixels`). The interface is in `envs/__init__.py` |
| `encoders.py` | obs -> z. `state`: the env's features, goals are `goal_dims` of z. `pixels`: a frozen `thesis.algorithms.encoders` backbone per camera (mean-pooled) + robot joints, goals are the image part |
| `buffer.py` | real episodes as z rows `obs_stride` env steps apart, every normalized env action, snapshots; batches drawn on the device |
| `nets.py` | `Learner`: V (TRL, expectile), HT policy, Q, residual world model, feature `Normalizer` |
| `search.py` | batched PW-MCTS; terminals by the value (`terminal: value`) or the env's check on predicted features (`oracle`, state only) |
| `planners.py` | `search` (max_depth 1 = best-of-N one-step lookahead), `q_rerank` (no world model), `policy` |
| `goals.py` | practice goals: `uniform` (random env state) or `buffer_v` (recent buffer rows with V in a band); held-out tasks |
| `rollout.py` | action conversion and batched evaluation |
| `data.py` | offline episodes: `pusht_npz`, `ocbench_npz` (dense state, or sparse frames whose interval equals the chunk) |
| `expert.py`, `collect_expert.py` | a privileged Push-T expert (CEM in the true physics, keypoint cost; 32/32 random tasks in ~9 decisions) and the demonstration collector (successful episodes only, resumable) |
| `pretrain.py`, `practice.py` | entry points |
| `baselines/` | comparison methods, one per module (`gcbc`, `flow_gcbc`, `gciql`, `hiql`, `crl`, `sac`, `dreamer`) on `common.py`; `agents.py` registers them; entry points `offline.py` (pretraining data only) and `online.py` (the same serial practice protocol) |

One decision is `env.chunk` env steps. The policy outputs a normalized chunk (chunk x
action_dim); the env executes it times `action_scale`. Robot hours are decisions x chunk /
control rate.

## Running

The fair Push-T pipeline (1000 expert demonstrations -> pretraining on them alone -> serial
practice) runs as three dependent jobs: `scripts/local/gcsearch_expert_pipeline.sh`
(`configs/gcsearch/pusht_expert.yaml`). The older `pusht.yaml` pretrains on the prototype's
self-play data, which came from ~61k episodes of parallel practice; use it for development only.

```
sbatch scripts/local/gcsearch.sbatch pretrain configs/gcsearch/pusht.yaml
sbatch --gres=shard:1 scripts/local/gcsearch.sbatch practice configs/gcsearch/pusht.yaml
sbatch --array=0-3 --gres=shard:1 scripts/local/gcsearch.sbatch practice configs/gcsearch/pusht.yaml search.max_depth=1
```

Configs: `configs/gcsearch/{pusht,ocbench_state,ocbench_pixels}.yaml`; any key can be
overridden as `a.b=value`. A practice run writes `log.json` (per-episode rows and every
evaluation), `best.pt`, `last.pt`, `final.pt` to `practice.out_dir`, and logs to wandb
project `thesis-gcsearch`. Evaluation scores every planner in `eval.planners` on fixed
uniformly random tasks in a separate batched env.
