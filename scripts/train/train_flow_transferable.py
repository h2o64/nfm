# Train an unconditional TarFlow or StarFlow on the peptides of ManyPeptidesMD by maximum likelihood

# Libraries
import hydra
import torch
from hydra.utils import instantiate
from nfm.flows.common import num_dims, standard_normal_log_prob
from nfm.molecules.data import load_peptides
from nfm.utils.ddp import init_distributed
from utils import set_seed, flow_optimizer, fit


def loss_fn(module, batch):
    """Negative log-likelihood per real dimension of a batch of padded peptides under the N(0, I) base"""
    z, log_det = module(batch['x'], batch['permutations'], encodings=batch['encodings'], mask=batch['mask'])
    return -(standard_normal_log_prob(z, batch['mask']) + log_det) / num_dims(z, batch['mask'])


@hydra.main(version_base=None, config_path='../../configs', config_name='train_flow_transferable')
def main(cfg):
    # Set up the process
    rank, world_size, device = init_distributed()
    set_seed(cfg.seed + rank)

    # Keep the attention off cuDNN, whose backward is not finite on the padded rows that the TarFlow masks entirely
    torch.backends.cuda.enable_cudnn_sdp(False)

    # Load the peptides with the centroid augmentation
    datamodule = load_peptides(cfg.dataset, rank)

    # Train
    model = instantiate(cfg.net).to(device)
    optimizer, scheduler = flow_optimizer(model, cfg.training, cfg.training.steps)
    fit(model, loss_fn, datamodule.data_train, optimizer, scheduler, cfg.training.steps, cfg, rank, world_size)


if __name__ == '__main__':
    main()
