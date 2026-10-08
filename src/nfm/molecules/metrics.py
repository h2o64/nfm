# Energy and torus Wasserstein distances to the reference samples

# Libraries
import os
from transferable_samplers.evaluation.metrics.wasserstein_distances import energy_wasserstein, torus_wasserstein


def compute_metrics(samples, energies, reference, topology):
    """E-W2 and T-W2 between the first 10^4 samples and the first 10^4 reference samples

    Args:
        * samples (torch.Tensor of shape (num_samples, num_atoms, 3)): Samples in nm
        * energies (torch.Tensor of shape (num_samples,)): Their energies in kT
        * reference (SamplesData): Reference samples in nm and their energies in kT
        * topology (mdtraj.Topology): Topology of the peptide

    Returns:
        * metrics (dict): 'energy_w2' and 'torus_w2'
    """
    n = min(10_000, samples.shape[0], reference.samples.shape[0])
    return {
        'energy_w2': energy_wasserstein(energies[:n], reference.E_target[:n])['/energy-w2'],
        'torus_w2': torus_wasserstein(reference.samples[:n], samples[:n], topology, workers=os.cpu_count())['/torus-w2'],
    }
