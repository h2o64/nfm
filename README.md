# nfm

Minimal implementation of Normalizing Flow Flow Maps (NF²M): Boltzmann sampling of peptides with a conditional normalizing flow q(x_0 | x_t) trained along a diffusion path, used by sequential importance sampling (NF²M-IS) and its multiple importance sampling variant (NF²M-MIS). The package also trains and evaluates every baseline of the main results table: SNIS with unconditional TarFlow/StarFlow, and SNIS with the flow maps FALCON, FALCON-A, F2D2 and SCALLOP distilled from a flow-matching velocity field.

![NF²M sampling](assets/nfm.png)

Each NF²M step starts from a sample x_t of the noisy marginal, draws M candidates from the learned posterior q(x_0 | x_t) (blue), reweights them toward the true posterior p(x_0 | x_t) with the Boltzmann density, and draws x_s at the next noise level from the reweighted transition (purple). The last step lands on the Boltzmann distribution.

![Conditional flow](assets/conditional_flow.png)

q(x_0 | x_t) is a conditional TarFlow or StarFlow. The figure shows the StarFlow of chignolin, where x_t (written y_t) enters the deep block as a causal prefix and t reaches every block through AdaLN-Zero. Sampling (left) runs each block autoregressively from z to x_0, and density evaluation (right) runs each block in one causal pass from x_0 to z. The other systems take x_t through cross-attention instead of a prefix.

The systems are ALA-2 (`aldp`), ALA-3 (`aaa`), ALA-4 (`ace_aaa_nme`), ALA-6 (`aaaaaa`) and chignolin (`chignolin`). Every hyperparameter is the one of the paper's appendix.

## Install

```bash
python -m venv venv
venv/bin/pip install -e ".[test]"
```

`transferable_samplers` is pinned to a commit of a GitHub fork that installs over SSH only, so the machine needs an SSH key registered on GitHub. It provides the datasets, the batched force field, the metrics, the plots and the unconditional TarFlow.

## Environment variables

- `NFM_DATA_DIR`: the folder holding `sequential-boltzmann-generators-data`, where the datasets are downloaded on first use. The data module appends that folder name itself, so the variable points to its parent.
- `NFM_OUTPUT_DIR`: root of every run. A training run writes `config.yaml` and `checkpoint.pt` to a fixed directory such as `$NFM_OUTPUT_DIR/nfm/aaa` or `$NFM_OUTPUT_DIR/falcon/aaa`, resumes from it when relaunched, and is found there by the evaluation scripts. Results go to `$NFM_OUTPUT_DIR/results/<method>/<system>/seed_<seed>/` as `results.pkl` plus energy and Ramachandran plots.

## Reproducing the main results

![Main results](assets/results.png)

The paper's main table: energy and torus Wasserstein distances against 10⁴ reference samples, mean ± std over three seeds, best in bold and second underlined. The commands below reproduce every column.

All commands run from the repository root with `venv/bin/python`, and every option is a Hydra override. Evaluations run the networks in bf16, as in the paper; `bf16=false` runs them in fp32. Below, `SYS` is one of the five systems. Each evaluation is repeated for `seed=0,1,2`, which a Hydra multirun does in one call (`-m seed=0,1,2`).

**SNIS with the unconditional flow.** The paper uses TarFlow on `aldp`, `aaa` and `chignolin`, StarFlow on `ace_aaa_nme` and `aaaaaa`.

```bash
python scripts/train/train_flow.py dataset=SYS net=tarflow/SYS     # or net=starflow/SYS
python scripts/eval/eval_snis.py -m dataset=SYS model=flow seed=0,1,2
```

**NF²M-IS and NF²M-MIS.** On ALA-6, NF²M-MIS uses its own variant (`nfm/aaaaaa_mis`), trained separately.

```bash
python scripts/train/train_nfm.py dataset=SYS
python scripts/train/train_nfm.py dataset=aaaaaa net=nfm/aaaaaa_mis
python scripts/eval/eval_nfm.py -m dataset=SYS sampler=is,mis seed=0,1,2
```

**Flow maps.** The velocity teacher comes first, then one pretraining per family (ESD for FALCON and FALCON-A, LSD for F2D2 and SCALLOP), then the four distillations, each warm-started from the averaged weights of its pretraining.

```bash
python scripts/train/train_flow_map.py dataset=SYS training=flow_matching
python scripts/train/train_flow_map.py -m dataset=SYS training=esd,lsd
python scripts/train/train_flow_map.py -m dataset=SYS training=falcon,falcon_a,f2d2,scallop
python scripts/eval/eval_snis.py -m dataset=SYS model=falcon,falcon_a,f2d2,scallop seed=0,1,2
```

**Hardware.** The paper's inference times and chunk sizes are for one A100-80GB, and chignolin NF²M-MIS needs the 80 GB. On chignolin, the NF²M flow and the flow maps train on four GPUs, the latter at the same global batch of 1024, and the paper's 21.7 h of NF²M training is this four-GPU wall clock. The training scripts and `eval_snis.py` run under `torchrun`, for example

```bash
torchrun --nproc_per_node=4 scripts/train/train_flow_map.py dataset=chignolin training=falcon
```

while `eval_nfm.py` runs on one GPU. On A100-SXM4 nodes, multi-GPU runs need `NCCL_P2P_DISABLE=1`: with torch 2.14 and NCCL 2.30.7, NCCL's peer-to-peer path returned corrupt data there, and then hung.

`eval_snis.py` splits its proposals across `torchrun` processes and reports inference times summed over them. FALCON and FALCON-A are the expensive evaluations because of their per-step Jacobian: about 2.4 GPU-hours per seed on ALA-3, 18 on ALA-6 and 50 on chignolin (10⁵ proposals).

**Aggregating the seeds.**

```python
import glob, pickle
import numpy as np

runs = [pickle.load(open(path, 'rb'))['results'] for path in glob.glob(f'{output_dir}/results/nfm_is/aaa/seed_*/results.pkl')]
for key in ['energy_w2', 'torus_w2']:
    values = [run['metrics'][key] for run in runs]
    print(key, np.mean(values), np.std(values, ddof=1))
times = [run['total_time'] for run in runs]
print('inference (s)', np.mean(times), np.std(times, ddof=1))
```

## Tests

```bash
venv/bin/python -m pytest
```

## Slides

The slides of the paper are available [here](https://docs.google.com/presentation/d/1TFgPCJ5bkSp3mrdngJynRkxrVDhvhPkiADODrx3OdCc/edit?usp=sharing).

## Citation

If you use this code, please cite

```bibtex
@misc{grenioux2026bridgingstochasticflowmaps,
      title={Bridging Stochastic Flow Maps and Boltzmann Generators with Normalizing Flows},
      author={Louis Grenioux and RuiKang OuYang and Luhuan Wu},
      year={2026},
      eprint={2609.31978},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2609.31978},
}
```
