# Boltzmann target of a peptide on normalized coordinates

# Libraries
import torch


class Boltzmann:
    """Boltzmann density exp(-E(x)) on coordinates divided by the data std, E being in units of kT"""

    def __init__(self, target_energy, chunk_size):
        """Builds the target

        Args:
            * target_energy (TargetEnergy): Batched force field of transferable_samplers
            * chunk_size (int): Number of configurations per force-field call
        """
        self.target_energy = target_energy
        self.target_energy.chunk_size = chunk_size

    def log_prob(self, x):
        """Evaluates -E(x) for x of shape (batch_size, num_atoms, 3)"""
        return -self.target_energy.energy(x).flatten()

    @torch.no_grad()
    def log_prob_and_grad(self, x):
        """Evaluates -E(x) and its gradient for x of shape (batch_size, num_atoms, 3)"""
        energy, grad = self.target_energy.energy_and_grad(x)
        return -energy.flatten(), -grad
