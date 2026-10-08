# Train an unconditional TarFlow or StarFlow on a peptide by maximum likelihood

# Libraries
import hydra
from hydra.utils import instantiate
from nfm.flows.common import standard_normal_log_prob
from nfm.molecules.data import load_peptide
from nfm.utils.ddp import init_distributed
from utils import set_seed, flow_optimizer, fit


def loss_fn(module, x):
    """Negative log-likelihood per dimension under the N(0, I) base"""
    z, log_det = module(x)
    return -(standard_normal_log_prob(z) + log_det) / x[0].numel()


@hydra.main(version_base=None, config_path='../../configs', config_name='train_flow')
def main(cfg):
    # Set up the process
    rank, world_size, device = init_distributed()
    set_seed(cfg.seed + rank)

    # Load the data with the centroid augmentation
    datamodule = load_peptide(cfg.dataset, True, rank)

    # Train, the skipped steps leaving the schedule where it is
    model = instantiate(cfg.net).to(device)
    num_steps = cfg.training.epochs * (len(datamodule.data_train) // cfg.training.batch_size)
    optimizer, scheduler = flow_optimizer(model, cfg.training, num_steps)
    fit(model, loss_fn, datamodule.data_train, optimizer, scheduler, num_steps, cfg, rank, world_size,
        advance_schedule_on_skips=False)


if __name__ == '__main__':
    main()
