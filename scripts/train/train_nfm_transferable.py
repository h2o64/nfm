# Train the conditional normalizing flow q(x_0 | x_t) of NF2M on the peptides of ManyPeptidesMD

# Libraries
import hydra
from hydra.utils import instantiate
from nfm.diffusion.model import FlowPosteriorModel
from nfm.flows.precondition import PrecondFlow
from nfm.molecules.data import load_peptides
from nfm.utils.ddp import init_distributed
from utils import set_seed, flow_optimizer, fit


def loss_fn(module, batch):
    """Negative log-likelihood per real dimension of a batch of padded peptides"""
    return module(batch['x'], encodings=batch['encodings'], permutations=batch['permutations'], mask=batch['mask'])


@hydra.main(version_base=None, config_path='../../configs', config_name='train_nfm_transferable')
def main(cfg):
    # Set up the process
    rank, world_size, device = init_distributed()
    set_seed(cfg.seed + rank)

    # Load the peptides with the centroid augmentation
    datamodule = load_peptides(cfg.dataset, rank)

    # Build the model, whose preconditioning mean is shared by the atoms of every peptide
    noiser = instantiate(cfg.noiser)
    model = FlowPosteriorModel(noiser, PrecondFlow(instantiate(cfg.net), noiser, 1)).to(device)

    # Train
    optimizer, scheduler = flow_optimizer(model, cfg.training, cfg.training.steps)
    fit(model, loss_fn, datamodule.data_train, optimizer, scheduler, cfg.training.steps, cfg, rank, world_size)


if __name__ == '__main__':
    main()
