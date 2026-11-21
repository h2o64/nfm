# nfm

Boltzmann sampling of peptides with Normalizing Flow Flow Maps (NF²M). A conditional normalizing flow q(x_0 | x_t), trained along a diffusion path, proposes clean configurations from noisy ones, and sequential importance sampling (NF²M-IS) or its multiple importance sampling variant (NF²M-MIS) corrects them toward the Boltzmann distribution, one noise level at a time. This repository reproduces the experiments of the paper: NF²M and its baselines on five peptides, and NF²M trained once on many peptides and sampling unseen ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/nfm_dark.png">
  <img alt="NF²M sampling" src="assets/nfm.png">
</picture>

## Install

```bash
python -m venv venv
venv/bin/pip install -e ".[test]"
```

`transferable_samplers`, which provides the datasets, the force field and the metrics, is pinned to a commit of a GitHub fork that installs over SSH, so the machine needs an SSH key registered on GitHub.

The datasets are downloaded to `$NFM_DATA_DIR` on first use. Every training run writes its checkpoint to `$NFM_OUTPUT_DIR`, for example `$NFM_OUTPUT_DIR/nfm/aaa`, resumes from it when relaunched, and is found there by the evaluations, which write their results to `$NFM_OUTPUT_DIR/results`.

## Single peptides

`SYS` is one of `aldp`, `aaa`, `ace_aaa_nme`, `aaaaaa` and `chignolin`.

SNIS with an unconditional flow, a TarFlow except on `ace_aaa_nme` and `aaaaaa`, which use `net=starflow/SYS`:

```bash
python scripts/train/train_flow.py dataset=SYS net=tarflow/SYS
python scripts/eval/eval_snis.py -m dataset=SYS model=flow seed=0,1,2
```

NF²M-IS and NF²M-MIS, the latter using its own flow on `aaaaaa`:

```bash
python scripts/train/train_nfm.py dataset=SYS
python scripts/train/train_nfm.py dataset=aaaaaa net=nfm/aaaaaa_mis
python scripts/eval/eval_nfm.py -m dataset=SYS sampler=is,mis seed=0,1,2
```

SNIS with the flow maps FALCON, FALCON-A, F2D2 and SCALLOP, distilled from a flow-matching teacher after an ESD or LSD pretraining:

```bash
python scripts/train/train_flow_map.py dataset=SYS training=flow_matching
python scripts/train/train_flow_map.py -m dataset=SYS training=esd,lsd
python scripts/train/train_flow_map.py -m dataset=SYS training=falcon,falcon_a,f2d2,scallop
python scripts/eval/eval_snis.py -m dataset=SYS model=falcon,falcon_a,f2d2,scallop seed=0,1,2
```

On chignolin, the NF²M flow and the flow maps train on four GPUs, for example with `torchrun --nproc_per_node=4 scripts/train/train_nfm.py dataset=chignolin`. On A100-SXM4 nodes, multi-GPU runs need `NCCL_P2P_DISABLE=1`.

## Transferable

NF²M and the TarFlow of the baselines are trained on the peptides of 2 to 8 residues of ManyPeptidesMD. NF²M-IS and NF²M-MIS are compared with SNIS and SBG on its 90 test peptides, which the evaluations split across the `torchrun` processes.

```bash
torchrun --nproc_per_node=4 scripts/train/train_nfm_transferable.py
torchrun --nproc_per_node=4 scripts/train/train_flow_transferable.py
torchrun --nproc_per_node=4 scripts/eval/eval_nfm_transferable.py sampler=is     # or sampler=mis
torchrun --nproc_per_node=4 scripts/eval/eval_snis_transferable.py sampler=snis  # or sampler=sbg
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
