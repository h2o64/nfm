# Sample a peptide by SNIS from the unconditional flow or a flow map and evaluate the samples on the test split

# Libraries
import os
import time
import hydra
import torch
from hydra.utils import get_class, instantiate
from nfm.diffusion.model import com_log_weight
from nfm.flows.common import standard_normal_log_prob
from nfm.mcmc.mala import mala
from nfm.molecules.data import atom_types, bond_distances
from nfm.utils.ddp import init_distributed, gather
from utils import set_seed, load_run, load_target, cast_linear_layers_to_bf16, evaluate, save_results


def load_model(cfg, topology):
    """Builds the unconditional flow or the flow map of a training run and loads its averaged weights"""
    train_cfg, weights = load_run(cfg.run_dir)
    if cfg.model == 'flow':
        model = instantiate(train_cfg.net)
    else:
        net = get_class(train_cfg.training.network)(atom_types(topology), bond_distances(topology), **train_cfg.net)
        model = instantiate(train_cfg.training.model, net=net)
    model.load_state_dict(weights)
    return model


@torch.no_grad()
def propose(model, cfg, num_samples):
    """Draws proposals and their log-densities, under bf16 autocast if cfg.bf16

    Args:
        * model (torch.nn.Module): Unconditional flow or flow map, its linear layers in bf16 if cfg.bf16
        * cfg (DictConfig): Evaluation config
        * num_samples (int): Number of proposals

    Returns:
        * x (torch.Tensor of shape (num_samples, num_atoms, 3)): Proposals
        * log_q (torch.Tensor of shape (num_samples,)): Their log-densities
    """
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg.bf16):
        if cfg.model == 'flow':
            z = torch.randn((num_samples, cfg.dataset.num_atoms, 3), device='cuda')
            x, log_det = model.reverse(z, return_logdet=True)
            return x.float(), standard_normal_log_prob(z) - log_det.float()
        x, log_q = model.sample(num_samples, cfg.inference[cfg.model].num_steps, return_log_prob=True)
        return x.float(), log_q


@hydra.main(version_base=None, config_path='../../configs', config_name='eval_snis')
def main(cfg):
    rank, world_size, device = init_distributed()
    set_seed(cfg.seed + 100000 * rank)
    inference = cfg.inference[cfg.model]
    assert inference.num_proposals % world_size == 0

    # Load the target, the test reference and the model, its linear layers in bf16 if asked
    target, std, context = load_target(cfg.dataset, rank)
    model = load_model(cfg, context.topology).to(device).eval()
    if cfg.bf16:
        cast_linear_layers_to_bf16(model)

    # Draw the proposals of this process and their log-weights, the flows having learnt a centroid-augmented density
    torch.cuda.synchronize()
    start = time.time()
    num_proposals = inference.num_proposals // world_size
    xs, log_ws = [], []
    for i in range(0, num_proposals, inference.chunk_size):
        x, log_q = propose(model, cfg, min(inference.chunk_size, num_proposals - i))
        log_w = target.log_prob(x) - log_q
        if cfg.model == 'flow':
            log_w = log_w + com_log_weight(x)
        xs.append(x)
        log_ws.append(log_w)
    torch.cuda.synchronize()
    proposal_time = gather(torch.tensor([time.time() - start], device=device)).sum().item()
    x, log_w = gather(torch.cat(xs)), gather(torch.cat(log_ws))
    if rank > 0:
        return

    # Resample
    start = time.time()
    x = x[torch.multinomial(torch.softmax(log_w, dim=0), cfg.inference.num_samples, replacement=True)]
    torch.cuda.synchronize()
    sampling_time = proposal_time + time.time() - start

    # Polish with MALA on the Boltzmann density, the compilation of the force-field gradient being left untimed
    target.log_prob_and_grad(x)
    torch.cuda.synchronize()
    start = time.time()
    x, _ = mala(x, target, cfg.dataset.mala_tau, inference.mala_steps)
    torch.cuda.synchronize()
    total_time = sampling_time + time.time() - start

    # Evaluate and save
    os.makedirs(cfg.out_dir, exist_ok=True)
    metrics, samples, energies = evaluate(x, target, std, context, cfg.out_dir)
    print(f'{cfg.dataset.name} SNIS {cfg.model} seed {cfg.seed}: E-W2 {metrics["energy_w2"]:.3f}, '
          f'T-W2 {metrics["torus_w2"]:.3f}, inference {total_time:.1f}s')
    save_results(cfg.out_dir, cfg, {'metrics': metrics, 'sampling_time': sampling_time, 'total_time': total_time,
                                    'samples': samples, 'energies': energies})


if __name__ == '__main__':
    main()
