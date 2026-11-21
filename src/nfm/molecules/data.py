# Single-peptide datasets of Tan et al. (2025) and ManyPeptidesMD, loaded through transferable_samplers

# Libraries
import itertools
import os
import types
import numpy as np
import torch
from transferable_samplers.data.many_peptides_datamodule import ManyPeptidesDataModule
from transferable_samplers.data.single_peptide_datamodule import SinglePeptideDataModule
from ..utils.ddp import barrier


def load_peptide(cfg, com_augmentation, rank=0):
    """Loads a peptide, the first process downloading it to $NFM_DATA_DIR when missing

    NOTE: The training samples are centred, divided by the scalar std, randomly rotated and, with
    com_augmentation, shifted by a centroid drawn from N(0, I / num_atoms).

    Args:
        * cfg (DictConfig): Dataset config with sequence, temperature and num_atoms
        * com_augmentation (bool): Whether to augment the centroid of the training samples
        * rank (int): Rank of the process (default is 0)

    Returns:
        * datamodule (SinglePeptideDataModule): Data module with data_train, std and topology
    """
    datamodule = SinglePeptideDataModule(
        data_dir=os.environ['NFM_DATA_DIR'],
        num_dimensions=3,
        num_atoms=cfg.num_atoms,
        sequence=cfg.sequence,
        temperature=cfg.temperature,
        com_augmentation=com_augmentation,
    )
    if rank == 0:
        datamodule.prepare_data()
    barrier()
    datamodule.setup('fit')
    return datamodule


def load_peptides(cfg, rank=0):
    """Loads ManyPeptidesMD, the first process downloading it to $NFM_DATA_DIR/transferable-samplers when missing

    NOTE: The training samples are centred, divided by the scalar std, randomly rotated, shifted by a centroid drawn
    from N(0, I / num_atoms) and padded to cfg.num_atoms atoms. They carry the identity and the orderings of the
    atoms of their peptide, which the evaluation context of a test peptide also holds.

    Args:
        * cfg (DictConfig): Dataset config with num_atoms, num_aa_min, num_aa_max, std and the test peptides as the
            keys of maexl_omega
        * rank (int): Rank of the process (default is 0)

    Returns:
        * datamodule (ManyPeptidesDataModule): Data module with data_train, a stream of padded samples, and
            prepare_eval
    """
    datamodule = ManyPeptidesDataModule(
        data_dir=os.path.join(os.environ['NFM_DATA_DIR'], 'transferable-samplers'),
        num_dimensions=3,
        num_atoms=cfg.num_atoms,
        num_aa_min=cfg.num_aa_min,
        num_aa_max=cfg.num_aa_max,
        precomputed_std=cfg.std,
        com_augmentation=True,
        test_sequences=list(cfg.maexl_omega),
        system_cond_ids=['encodings', 'permutations'],
    )
    if rank == 0:
        datamodule.prepare_data()
    barrier()
    # Set the two fields of the Lightning trainer that setup reads
    datamodule.trainer = types.SimpleNamespace(limit_train_batches=1, world_size=1)
    datamodule.setup('fit')
    return datamodule


def train_loader(dataset, batch_size, rank=0, world_size=1, start=0):
    """Infinite iterator over shuffled training batches, sharded across ranks

    NOTE: A stream of padded peptides yields the samples x of shape (batch_size, num_atoms, 3) with their encodings,
    permutations and mask of real atoms. Its shards are drawn at random by every rank, so a resumed run does not skip
    any batch.

    Args:
        * dataset (torch.utils.data.Dataset): Training dataset, whose items hold the samples under 'x', or stream of
            padded peptides
        * batch_size (int): Batch size of the process
        * rank (int): Rank of the process (default is 0)
        * world_size (int): Number of processes (default is 1)
        * start (int): Number of batches already drawn, which a resumed run skips (default is 0)
    """
    if isinstance(dataset, torch.utils.data.IterableDataset):
        for batch in torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True):
            yield {key: batch[key] for key in ['x', 'encodings', 'permutations', 'mask']}
        return
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4,
                                         pin_memory=True, drop_last=True)
    epoch, skip = divmod(start, len(loader))
    while True:
        sampler.set_epoch(epoch)
        for batch in itertools.islice(loader, skip, None):
            yield batch['x']
        epoch, skip = epoch + 1, 0


def atom_types(topology):
    """Rank of the element of every atom among the sorted distinct elements of the peptide"""
    elements = np.array([atom.element.number for atom in topology.atoms])
    return torch.from_numpy(np.unique(elements, return_inverse=True)[1])


def bond_distances(topology):
    """Number of bonds on the shortest path between every pair of atoms, capped at 99"""
    num_atoms = topology.n_atoms
    dist = torch.full((num_atoms, num_atoms), 100, dtype=torch.long)
    dist.fill_diagonal_(0)
    for bond in topology.bonds:
        dist[bond[0].index, bond[1].index] = dist[bond[1].index, bond[0].index] = 1
    # Run Floyd-Warshall
    for k in range(num_atoms):
        dist = torch.minimum(dist, dist[:, k:k + 1] + dist[k:k + 1, :])
    return dist.clamp(max=99)
