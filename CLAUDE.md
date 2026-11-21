# nfm

Minimal implementation of NF²M and of the baselines of the paper's main table, and of its transferable setting on ManyPeptidesMD (NF²M with a conditional StarFlow, SNIS and SBG with the TarFlow of Prose). `README.md` holds the commands that reproduce the results.

## Layout

- `src/nfm/diffusion/`: `noiser.py` (VP, EDM and linear noising processes, DDPM kernel, preconditioning) and `model.py` (`FlowPosteriorModel`: training loss of q(x_0 | x_t) and the NF²M-IS/MIS transitions, with the centroid term of the importance weights).
- `src/nfm/flows/`: conditional TarFlow and StarFlow, the unconditional StarFlow, the transferable StarFlows (`transferable_starflow.py`, unconditional and conditional) and conditional TarFlow (`transferable_tarflow.py`), and `PrecondFlow`. Conditional flows cache their conditioning with `condition(xt, t)`, and `forward`/`reverse` take `idx` to gather its rows. The transferable flows also take the encodings and permutations of the peptide, unbatched when one peptide is shared by every row (sampling), batched with a mask of real atoms for padded training batches, the padded atoms being last in every ordering. The unconditional transferable TarFlow is `transferable_samplers`'.
- `src/nfm/mcmc/`: MAExL, MALA and the step-size adaptations, as plain functions.
- `src/nfm/molecules/`: data module wrappers (single peptides and ManyPeptidesMD) and train loader, Boltzmann target, E-W2/T-W2 and plots, all on top of `transferable_samplers`.
- `src/nfm/flow_maps/`: DiT networks, the seven losses (flow matching, ESD, LSD, FALCON, FALCON-A, F2D2, SCALLOP) and the models with `loss`, `sample` and `log_prob`.
- `src/nfm/utils/`: EMA and torchrun helpers.
- `scripts/train/`: `train_flow.py`, `train_nfm.py`, `train_flow_map.py`, their transferable versions `train_flow_transferable.py` and `train_nfm_transferable.py`, and the shared loop in `utils.py`.
- `scripts/eval/`: `eval_nfm.py` (NF²M-IS/MIS), `eval_snis.py` (unconditional flows and flow maps), `eval_nfm_transferable.py` and `eval_snis_transferable.py` (SNIS and SBG), which loop over the test peptides, and `utils.py`.
- `scripts/convert_checkpoint.py`: checkpoints of the paper's runs to nfm run directories.
- `configs/`: Hydra groups `dataset`, `noiser`, `net` (`tarflow`, `starflow`, `nfm`, `dit`), `training` and `inference` (`nfm`, `snis`). Per-system files are chosen by defaults-list interpolation such as `net: nfm/${dataset}`. The transferable setting is the system `up_to_8aa`, whose inference values are keyed by number of residues.
- `test/`: six small CPU test files.
- `assets/`: figures of the paper; the banner of `README.md` has a light (`nfm.png`) and a dark (`nfm_dark.png`) version.

## Conventions

- Every value in the configs is the paper's. Do not add options, ablations or sweeps. The conditional flows build every cross-attention variant of the architecture sweeps from their arguments, whose defaults are the selected ones, but the configs hold the selected variants only.
- The centroid correction only enters importance weights (NF²M-IS/MIS and SNIS of the unconditional flows; SNIS and SBG of the transferable unconditional flows through `SourceEnergy` of `transferable_samplers`). MAExL and MALA target the Boltzmann density without it, and the flow maps are mean-free.
- The transferable evaluations report the samples before any post-hoc MALA.
- Divergences are exact at inference; the F2D2 loss keeps its one-probe Hutchinson target.
- bf16 lives inside the networks only: autocast in training, bf16 linear layers at inference (`bf16` in the eval configs). Coordinates, affine parameters after the head, log-determinants, log-densities and weights stay fp32.
- Paths come from `NFM_DATA_DIR` and `NFM_OUTPUT_DIR` only. A run directory holds `config.yaml` and `checkpoint.pt` (`{'model', 'ema', 'optimizer', 'scheduler', 'step'}`); evaluations read `checkpoint['ema']['model']`.
- Code style follows DREEM: a one-line module header, a `# Libraries` section, section-header comments, docstrings with `Args:`/`Returns:`, no type hints.

## Commands

```bash
venv/bin/pip install -e ".[test]"
venv/bin/python -m pytest
NFM_DATA_DIR=... NFM_OUTPUT_DIR=... venv/bin/python scripts/train/train_nfm.py dataset=aaa
NFM_DATA_DIR=... NFM_OUTPUT_DIR=... venv/bin/python scripts/eval/eval_nfm.py dataset=aaa sampler=is seed=0
```
