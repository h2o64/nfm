# Train the velocity teacher, a flow-map pretraining or a flow-map distillation on a peptide

# Libraries
import os
import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_class, instantiate
from nfm.flow_maps.model import FlowMatching
from nfm.flow_maps.networks import AtomDiT
from nfm.molecules.data import load_peptide, atom_types, bond_distances
from nfm.utils.ddp import init_distributed
from utils import set_seed, flow_map_optimizer, fit


def load_ema(run_dir, device):
    """Averaged weights of the last checkpoint of a run"""
    return torch.load(os.path.join(run_dir, 'checkpoint.pt'), map_location=device)['ema']['model']


@hydra.main(version_base=None, config_path='../../configs', config_name='train_flow_map')
def main(cfg):
    # Set up the process
    rank, world_size, device = init_distributed()
    set_seed(cfg.seed + rank)

    # Load the data, centroid-augmented for the velocity teacher only
    datamodule = load_peptide(cfg.dataset, cfg.training.com_augmentation, rank)
    types, distances = atom_types(datamodule.topology), bond_distances(datamodule.topology)

    # Load the frozen velocity teacher
    kwargs = {}
    if cfg.training.teacher is not None:
        teacher = FlowMatching(AtomDiT(types, distances, **cfg.net))
        teacher.load_state_dict(load_ema(cfg.training.teacher, 'cpu'))
        kwargs['teacher'] = teacher.net.to(device).eval().requires_grad_(False)

    # Build the model, warm-started from the averaged weights of its pretraining
    net = get_class(cfg.training.network)(types, distances, **cfg.net)
    model = instantiate(cfg.training.model, net=net, **kwargs)
    if cfg.training.init is not None:
        model.load_state_dict(load_ema(cfg.training.init, 'cpu'))
    model.to(device)

    # Compile the losses carrying a jvp without the DDP graph splitting, which fails on them across processes
    if world_size > 1 and HydraConfig.get().runtime.choices.training in ['esd', 'lsd', 'falcon', 'f2d2', 'scallop']:
        torch._dynamo.config.optimize_ddp = False

    # Train
    optimizer, scheduler = flow_map_optimizer(model, cfg.training, cfg.training.num_steps)
    fit(model, lambda module, x: module(x), datamodule.data_train, optimizer, scheduler, cfg.training.num_steps, cfg,
        rank, world_size)


if __name__ == '__main__':
    main()
