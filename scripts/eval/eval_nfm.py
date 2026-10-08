# Sample a peptide with NF2M-IS or NF2M-MIS and evaluate the samples on the test split

# Libraries
import os
import time
import hydra
import torch
from hydra.utils import instantiate
from nfm.diffusion.model import FlowPosteriorModel
from nfm.flows.precondition import PrecondFlow
from nfm.mcmc.mala import mala
from utils import set_seed, load_run, load_target, InferenceFlow, evaluate, save_results


@hydra.main(version_base=None, config_path='../../configs', config_name='eval_nfm')
def main(cfg):
    device = torch.device('cuda')
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    inference = cfg.inference[cfg.sampler]

    # Load the model, its flow running in bf16 or in fp32
    train_cfg, weights = load_run(cfg.run_dir)
    noiser = instantiate(train_cfg.noiser)
    model = FlowPosteriorModel(noiser, PrecondFlow(instantiate(train_cfg.net), noiser, cfg.dataset.num_atoms))
    model.load_state_dict(weights)
    model.to(device).eval()
    model.flow = InferenceFlow(model.flow, inference.sample_chunk_size, cfg.inference.log_prob_chunk_size, cfg.bf16)

    # Load the target and the test reference
    target, std, context = load_target(cfg.dataset)

    # Run the shared first step from a single x_T
    torch.cuda.synchronize()
    start = time.time()
    num_particles, num_levels = cfg.inference.num_particles, inference.num_levels
    ts = noiser.time_steps(num_levels)
    omega = torch.full((num_particles, 1, 1), cfg.dataset.maexl_omega, device=device)
    x, omega = model.sample_transition_seqis(noiser.sample_prior((1, cfg.dataset.num_atoms, 3)), ts[-1], ts[-2], target,
                                             num_particles * inference.num_candidates, num_samples=num_particles,
                                             maexl_steps=cfg.inference.maexl_steps, maexl_omega=omega)

    # Run the next steps, the candidates of every particle being drawn by blocks of particles
    for k in range(num_levels - 1, 0, -1):
        if cfg.sampler == 'is':
            x, omega = model.sample_transition_seqis(x, ts[k], ts[k - 1], target, inference.num_candidates,
                                                     block_size=inference.sample_chunk_size,
                                                     maexl_steps=cfg.inference.maexl_steps, maexl_omega=omega)
        else:
            x, omega = model.sample_transition_seqmis(x, ts[k], ts[k - 1], target, inference.num_candidates,
                                                      inference.num_components, block_size=inference.sample_chunk_size,
                                                      maexl_steps=cfg.inference.maexl_steps, maexl_omega=omega)
    torch.cuda.synchronize()
    sampling_time = time.time() - start

    # Polish with MALA on the Boltzmann density
    x_mala, _ = mala(x, target, cfg.dataset.mala_tau, cfg.inference.mala_steps)
    torch.cuda.synchronize()
    total_time = time.time() - start

    # Evaluate and save
    metrics, samples, energies = evaluate(x_mala, target, std, context, cfg.out_dir)
    print(f'{cfg.dataset.name} NF2M-{cfg.sampler.upper()} seed {cfg.seed}: E-W2 {metrics["energy_w2"]:.3f}, '
          f'T-W2 {metrics["torus_w2"]:.3f}, inference {total_time:.1f}s')
    save_results(cfg.out_dir, cfg, {'metrics': metrics, 'sampling_time': sampling_time, 'total_time': total_time,
                                    'samples': samples, 'energies': energies})


if __name__ == '__main__':
    main()
