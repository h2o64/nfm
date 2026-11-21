# Convert an EMA checkpoint of the paper's runs into an nfm run directory, usable by the evaluation scripts

# Libraries
import os
import hydra
import torch
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf
from nfm.diffusion.model import FlowPosteriorModel
from nfm.flows.precondition import PrecondFlow
from nfm.molecules.data import load_peptide, atom_types, bond_distances

# Floating-point buffers of the paper's models, which have no shadow parameter
BUFFERS = ('sigma_data', 'mean_data', 'attn_mask', '_log2pi')

# Renames of the paper's keys missing from the nfm models: the attention of the nfm flows, the trunk and velocity
# head of the dual-head network for the single-head LSD runs, and the sub-layers of the transferable TarFlow
RENAMES = [('.attention.', '.self_attn.'), ('net.blocks.', 'net.trunk.'), ('net.head.', 'net.u_head.'),
           ('.mha.mha.', '.'), ('.mha.', '.')]


def ema_weights(checkpoint):
    """Averaged weights of a checkpoint of the paper's runs, prefixed by net. for the velocity teachers

    NOTE: The velocity teachers store their averaged weights under 'ema'. The other checkpoints store the raw
    weights under 'model.' and the averaged parameters as shadow parameters, in the order of the parameters.
    """
    if 'ema' in checkpoint:
        return {'net.' + key: value for key, value in checkpoint['ema'].items()}
    weights = {key[len('model.'):]: value for key, value in checkpoint.items() if key.startswith('model.')}
    names = [key for key, value in weights.items() if value.is_floating_point() and not key.endswith(BUFFERS)]
    assert len(names) == sum(key.startswith('shadow_params.') for key in checkpoint)
    for i, name in enumerate(names):
        weights[name] = checkpoint[f'shadow_params.{i}']
    return weights


def rename(key, state):
    """Applies the renames to a key of the paper's models as long as it is not a key of the nfm model"""
    for old, new in RENAMES:
        if key not in state:
            key = key.replace(old, new)
    return key


def build_model(cfg):
    """Builds the nfm model of a training config: NF2M, an unconditional flow or a flow map"""
    if 'noiser' in cfg:
        noiser = instantiate(cfg.noiser)
        # The transferable flows share one mean over the atoms of every peptide
        num_atoms = cfg.dataset.num_atoms if 'sequence' in cfg.dataset else 1
        return FlowPosteriorModel(noiser, PrecondFlow(instantiate(cfg.net), noiser, num_atoms))
    if 'model' in cfg.training:
        topology = load_peptide(cfg.dataset, False).topology
        net = get_class(cfg.training.network)(atom_types(topology), bond_distances(topology), **cfg.net)
        return instantiate(cfg.training.model, net=net)
    return instantiate(cfg.net)


@hydra.main(version_base=None, config_path='../configs', config_name='train_nfm')
def main(cfg):
    # Build the model of the training config
    model = build_model(cfg)
    state = model.state_dict()

    # Rename the weights
    checkpoint = torch.load(cfg.checkpoint, map_location='cpu', weights_only=False)
    weights = {rename(key, state): value for key, value in ema_weights(checkpoint).items()}

    # Load them, dropping the unused buffers and keeping the initialization of the missing divergence head
    model.load_state_dict({key: value for key, value in weights.items() if key in state}, strict=False)
    print(f'Loaded {sum(key in weights for key in state)} of the {len(state)} tensors of the model')

    # Save the run
    os.makedirs(cfg.out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(cfg.out_dir, 'config.yaml'), resolve=True)
    num_updates = checkpoint['step'] if 'ema' in checkpoint else checkpoint['num_updates']
    torch.save({'ema': {'model': model.state_dict(), 'num_updates': int(num_updates)}},
               os.path.join(cfg.out_dir, 'checkpoint.pt'))


if __name__ == '__main__':
    main()
