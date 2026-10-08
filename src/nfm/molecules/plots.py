# Energy histogram and Ramachandran plots saved as PNG

# Libraries
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transferable_samplers.evaluation.plots.plot_energies import plot_energies
from transferable_samplers.evaluation.plots.plot_ramachandran import plot_ramachandran


def plot_samples(out_dir, samples, energies, reference, topology):
    """Saves the energy histogram against the reference and the per-residue Ramachandran plots

    Args:
        * out_dir (str): Output directory
        * samples (torch.Tensor of shape (num_samples, num_atoms, 3)): Samples in nm
        * energies (torch.Tensor of shape (num_samples,)): Their energies in kT
        * reference (SamplesData): Reference samples in nm and their energies in kT
        * topology (mdtraj.Topology): Topology of the peptide
    """
    def save(fig, key):
        fig.savefig(os.path.join(out_dir, key.strip('/').replace('/', '_') + '.png'), dpi=150)
        plt.close(fig)

    plot_energies(save, reference.E_target, {'samples': energies})
    plot_ramachandran(save, samples, topology)
