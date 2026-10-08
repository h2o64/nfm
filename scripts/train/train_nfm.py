# Train the conditional normalizing flow q(x_0 | x_t) of NF2M on a peptide

# Libraries
import hydra
from hydra.utils import instantiate
from nfm.diffusion.model import FlowPosteriorModel
from nfm.flows.precondition import PrecondFlow
from nfm.molecules.data import load_peptide
from nfm.utils.ddp import init_distributed
from utils import set_seed, flow_optimizer, fit


@hydra.main(version_base=None, config_path='../../configs', config_name='train_nfm')
def main(cfg):
    # Set up the process
    rank, world_size, device = init_distributed()
    set_seed(cfg.seed + rank)

    # Load the data with the centroid augmentation
    datamodule = load_peptide(cfg.dataset, True, rank)

    # Build the model
    noiser = instantiate(cfg.noiser)
    model = FlowPosteriorModel(noiser, PrecondFlow(instantiate(cfg.net), noiser, cfg.dataset.num_atoms)).to(device)

    # Train
    num_steps = cfg.training.epochs * (len(datamodule.data_train) // cfg.training.batch_size)
    optimizer, scheduler = flow_optimizer(model, cfg.training, num_steps)
    fit(model, lambda module, x: module(x), datamodule.data_train, optimizer, scheduler, num_steps, cfg, rank,
        world_size)


if __name__ == '__main__':
    main()
