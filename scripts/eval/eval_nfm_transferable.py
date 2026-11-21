# Sample the test peptides of ManyPeptidesMD with NF2M-IS or NF2M-MIS and evaluate the samples

# Libraries
import os
import time
import hydra
import torch
from hydra.utils import instantiate
from torch.utils._pytree import tree_map
from nfm.diffusion.model import FlowPosteriorModel
from nfm.flows.precondition import PrecondFlow
from nfm.molecules.data import load_peptides
from nfm.molecules.target import Boltzmann
from nfm.utils.ddp import init_distributed
from utils import set_seed, load_run, InferenceFlow, evaluate_peptide, save_results


@hydra.main(version_base=None, config_path='../../configs', config_name='eval_nfm_transferable')
def main(cfg):
    rank, world_size, device = init_distributed()
    inference = cfg.inference[cfg.sampler]

    # Load the model, whose preconditioning mean is shared by the atoms of every peptide
    train_cfg, weights = load_run(cfg.run_dir)
    noiser = instantiate(train_cfg.noiser)
    model = FlowPosteriorModel(noiser, PrecondFlow(instantiate(train_cfg.net), noiser, 1))
    model.load_state_dict(weights)
    model.to(device).eval()
    flow = model.flow

    # Load the peptides, the first process downloading them
    datamodule = load_peptides(cfg.dataset, rank)

    # Run the peptides of this process, each one unpadded and from the same seed, skipping the evaluated ones
    for sequence in list(cfg.peptides)[rank::world_size]:
        out_dir = os.path.join(cfg.out_dir, sequence)
        if os.path.exists(os.path.join(out_dir, 'results.pkl')):
            continue
        os.makedirs(out_dir, exist_ok=True)
        set_seed(cfg.seed)
        context = datamodule.prepare_eval(sequence, 'test')
        target = Boltzmann(context.target_energy, cfg.dataset.energy_chunk_size)
        num_atoms, length = context.true_data.samples.shape[1], len(sequence)
        peptide = tree_map(lambda x: x.to(device), {'encodings': context.system_cond.encodings,
                                                    'permutations': context.system_cond.permutations})
        model.flow = InferenceFlow(flow, inference.sample_chunk_size[length], cfg.inference.log_prob_chunk_size[length],
                                   cfg.bf16, peptide)

        # Run the shared first step from a single x_T
        torch.cuda.synchronize()
        start = time.time()
        num_particles, num_levels = cfg.inference.num_particles, inference.num_levels
        num_candidates = inference.num_candidates[length]
        ts = noiser.time_steps(num_levels)
        omega = torch.full((num_particles, 1, 1), cfg.dataset.maexl_omega[sequence], device=device)
        x, omega = model.sample_transition_seqis(noiser.sample_prior((1, num_atoms, 3)), ts[-1], ts[-2], target,
                                                 num_particles * num_candidates, num_samples=num_particles,
                                                 maexl_steps=cfg.inference.maexl_steps, maexl_omega=omega)

        # Run the next steps, the candidates of every particle being drawn by blocks of particles
        for k in range(num_levels - 1, 0, -1):
            if cfg.sampler == 'is':
                x, omega = model.sample_transition_seqis(x, ts[k], ts[k - 1], target, num_candidates,
                                                         block_size=inference.sample_chunk_size[length],
                                                         maexl_steps=cfg.inference.maexl_steps, maexl_omega=omega)
            else:
                x, omega = model.sample_transition_seqmis(x, ts[k], ts[k - 1], target, num_candidates,
                                                          inference.num_components,
                                                          block_size=inference.sample_chunk_size[length],
                                                          maexl_steps=cfg.inference.maexl_steps, maexl_omega=omega)
        torch.cuda.synchronize()
        sampling_time = time.time() - start

        # Evaluate and save
        metrics, energies = evaluate_peptide(x, target, context, out_dir)
        print(f'{sequence} NF2M-{cfg.sampler.upper()} seed {cfg.seed}: E-W2 {metrics["energy-w2"]:.3f}, '
              f'T-W2 {metrics["torus-w2"]:.3f}, TICA-W2 {metrics["tica-w2"]:.3f}, inference {sampling_time:.1f}s')
        save_results(out_dir, cfg, {'metrics': metrics, 'sampling_time': sampling_time,
                                    'samples': x.cpu() * context.normalization_std, 'energies': energies})


if __name__ == '__main__':
    main()
