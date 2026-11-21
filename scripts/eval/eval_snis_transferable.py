# Sample the test peptides of ManyPeptidesMD by SNIS or SBG from an unconditional flow and evaluate the samples

# Libraries
import os
import time
import hydra
import torch
from hydra.utils import instantiate
from torch.utils._pytree import tree_map
from transferable_samplers.samplers.smc_sampler import SMCSampler
from transferable_samplers.samplers.snis_sampler import SNISSampler
from transferable_samplers.utils.dataclasses import SourceEnergy
from nfm.flows.common import standard_normal_log_prob
from nfm.flows.transferable_starflow import TransferableStarFlow
from nfm.molecules.data import load_peptides
from nfm.molecules.target import Boltzmann
from nfm.utils.ddp import init_distributed
from utils import set_seed, load_run, cast_linear_layers_to_bf16, evaluate_peptide, save_results


def build_source_energy(model, system_cond, cfg, num_atoms, length, device):
    """Wraps an unconditional flow, with the identity of a peptide bound, as the proposal of transferable_samplers

    NOTE: The flow runs under bf16 autocast if cfg.bf16, its energy -log q(x) staying in fp32. The proposal energies
    carry the centroid correction of transferable_samplers.

    Args:
        * model (TarFlow or TransferableStarFlow): Unconditional flow, its linear layers in bf16 if cfg.bf16
        * system_cond (SystemCond): Unbatched encodings and permutations of the peptide
        * cfg (DictConfig): Evaluation config
        * num_atoms (int): Number of atoms of the peptide
        * length (int): Number of residues of the peptide
        * device (torch.device): Device of the process

    Returns:
        * source (SourceEnergy): Proposals with their energies, and energies with their gradients, in chunks
    """
    def identity(num_samples):
        """Permutations and encodings of the peptide, unbatched for the StarFlow, which shares them over the rows"""
        if isinstance(model, TransferableStarFlow):
            return tree_map(lambda v: v.to(device), (system_cond.permutations, system_cond.encodings))
        batch = system_cond.for_batch(num_samples, device)
        return batch.permutations, batch.encodings

    def sample_fn(num_samples):
        permutations, encodings = identity(num_samples)
        z = torch.randn((num_samples, num_atoms, 3), device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg.bf16):
            x, log_det = model.reverse(z, permutations, encodings=encodings, return_logdet=True)
        return x.float(), log_det.float() - standard_normal_log_prob(z)

    def energy_fn(x):
        permutations, encodings = identity(x.shape[0])
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg.bf16):
            z, log_det = model(x, permutations, encodings=encodings)
        return -standard_normal_log_prob(z.float()) - log_det.float()

    return SourceEnergy(sample_fn, energy_fn, cfg.inference.sample_chunk_size[length],
                        cfg.inference.energy_chunk_size[length], cfg.inference.grad_chunk_size[length],
                        use_com_adjustment=True)


@hydra.main(version_base=None, config_path='../../configs', config_name='eval_snis_transferable')
def main(cfg):
    rank, world_size, device = init_distributed()
    inference = cfg.inference

    # Load the unconditional flow, frozen so that the SBG gradients keep only the activations of the coordinates,
    # its linear layers in bf16 if asked
    train_cfg, weights = load_run(cfg.run_dir)
    model = instantiate(train_cfg.net)
    model.load_state_dict(weights)
    model.to(device).eval().requires_grad_(False)
    if cfg.bf16:
        cast_linear_layers_to_bf16(model)

    # Load the peptides, the first process downloading them, then leave the process group so that the samplers of
    # transferable_samplers, which split their proposals across its processes, run every peptide on one process
    datamodule = load_peptides(cfg.dataset, rank)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

    # Build the sampler: SNIS resamples its proposals, SBG anneals them to the target by unadjusted Langevin moves with
    # systematic resampling at every step, the last one included
    if cfg.sampler == 'snis':
        sampler = SNISSampler(inference.snis.num_proposals, inference.logw_quantile_filter)
    else:
        sampler = SMCSampler(inference.num_samples, inference.sbg.init_eps, num_annealing_steps=inference.sbg.num_steps,
                             ess_threshold=1.0, resampling_method='systematic',
                             energy_cutoff_filter=inference.sbg.energy_cutoff,
                             logw_quantile_filter=inference.logw_quantile_filter)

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
        source = build_source_energy(model, context.system_cond, cfg, num_atoms, length, device)

        # Sample, keeping the first 10^4 resampled proposals of SNIS
        torch.cuda.synchronize()
        start = time.time()
        samples, _ = sampler.sample(source, target.target_energy)
        torch.cuda.synchronize()
        sampling_time = time.time() - start
        x = samples['resampled' if cfg.sampler == 'snis' else 'smc'].samples[:inference.num_samples]

        # Evaluate and save
        metrics, energies = evaluate_peptide(x, target, context, out_dir)
        print(f'{sequence} {cfg.sampler.upper()} seed {cfg.seed}: E-W2 {metrics["energy-w2"]:.3f}, '
              f'T-W2 {metrics["torus-w2"]:.3f}, TICA-W2 {metrics["tica-w2"]:.3f}, inference {sampling_time:.1f}s')
        save_results(out_dir, cfg, {'metrics': metrics, 'sampling_time': sampling_time,
                                    'samples': x.cpu() * context.normalization_std, 'energies': energies})


if __name__ == '__main__':
    main()
