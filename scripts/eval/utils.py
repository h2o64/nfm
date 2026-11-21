# Helpers shared by the evaluation scripts

# Libraries
import os
import pickle
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from transferable_samplers.evaluation.evaluator import PeptideEnsembleEvaluator
from transferable_samplers.utils.dataclasses import SamplesData
from nfm.molecules.data import load_peptide
from nfm.molecules.metrics import compute_metrics
from nfm.molecules.plots import plot_samples
from nfm.molecules.target import Boltzmann


def set_seed(seed):
    """Seeds the three random number generators"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_run(run_dir):
    """Returns the config of a training run and the averaged weights of its last checkpoint"""
    cfg = OmegaConf.load(os.path.join(run_dir, 'config.yaml'))
    weights = torch.load(os.path.join(run_dir, 'checkpoint.pt'), map_location='cpu')['ema']['model']
    return cfg, weights


def load_target(cfg, rank=0):
    """Returns the Boltzmann target, the data std and the 10^4-frame test reference of the peptide

    Args:
        * cfg (DictConfig): Dataset config
        * rank (int): Rank of the process, the first one downloading the peptide (default is 0)

    Returns:
        * target (Boltzmann): Target on normalized coordinates
        * std (torch.Tensor of shape ()): Scalar std of the training coordinates
        * context (EvalContext): Test reference samples and energies, and topology
    """
    datamodule = load_peptide(cfg, True, rank)
    context = datamodule.prepare_eval(cfg.sequence, 'test')
    return Boltzmann(context.target_energy, cfg.energy_chunk_size), datamodule.std, context


def cast_linear_layers_to_bf16(module):
    """Casts the linear layers of a module to bf16, in place

    NOTE: Under bf16 autocast, the module then computes exactly what it computes with fp32 weights, as in training.
    Its matrix products run in bf16, and its embeddings, norms and residual streams in fp32.

    Args:
        * module (torch.nn.Module): Module with fp32 weights

    Returns:
        * module (torch.nn.Module): The same module
    """
    for layer in module.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.to(torch.bfloat16)
    return module


class InferenceFlow(torch.nn.Module):
    """Runs a conditional density in chunks of rows, in bf16 autocast or in fp32"""

    def __init__(self, flow, sample_chunk_size, log_prob_chunk_size, bf16=True, peptide=None):
        """Wraps the conditional density, casting its linear layers to bf16 if bf16

        Args:
            * flow (PrecondFlow): Conditional density
            * sample_chunk_size (int): Number of samples per call
            * log_prob_chunk_size (int): Number of log-densities per call
            * bf16 (bool): Whether to run the linear layers in bf16 under autocast (default is True)
            * peptide (dict): Unbatched encodings and permutations of the peptide, for the transferable flows
                (default is None)
        """
        super().__init__()
        self.flow = cast_linear_layers_to_bf16(flow) if bf16 else flow
        self.bf16 = bf16
        self.sample_chunk_size = sample_chunk_size
        self.log_prob_chunk_size = log_prob_chunk_size
        self.peptide = peptide or {}

    def condition(self, xt, t):
        """Conditioning cache of x_t at the times t"""
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            return self.flow.condition(xt, t, **self.peptide)

    def log_prob(self, x0, cond, idx=None):
        """Evaluates log q(x_0 | x_t) chunk by chunk"""
        idx = torch.arange(x0.shape[0], device=x0.device) if idx is None else idx
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            return torch.cat([
                self.flow.log_prob(x0_chunk, cond, idx_chunk)
                for x0_chunk, idx_chunk in zip(x0.split(self.log_prob_chunk_size), idx.split(self.log_prob_chunk_size))
            ])

    def sample(self, eps, cond, idx=None):
        """Maps the base noise to x_0 chunk by chunk and returns the log-density"""
        idx = torch.arange(eps.shape[0], device=eps.device) if idx is None else idx
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            out = [
                self.flow.sample(eps_chunk, cond, idx_chunk)
                for eps_chunk, idx_chunk in zip(eps.split(self.sample_chunk_size), idx.split(self.sample_chunk_size))
            ]
        return torch.cat([x0 for x0, _ in out]), torch.cat([log_prob for _, log_prob in out])


def evaluate(x, target, std, context, out_dir):
    """Computes the E-W2 and T-W2 of normalized samples and saves their plots

    Args:
        * x (torch.Tensor of shape (num_samples, num_atoms, 3)): Normalized samples
        * target (Boltzmann): Target on normalized coordinates
        * std (torch.Tensor of shape ()): Scalar std of the training coordinates
        * context (EvalContext): Test reference and topology
        * out_dir (str): Output directory of the plots

    Returns:
        * metrics (dict): 'energy_w2' and 'torus_w2'
        * samples (torch.Tensor of shape (num_samples, num_atoms, 3)): Samples in nm
        * energies (torch.Tensor of shape (num_samples,)): Their energies in kT
    """
    with torch.no_grad():
        energies = -target.log_prob(x).cpu()
    samples = x.cpu() * std
    metrics = compute_metrics(samples, energies, context.true_data, context.topology)
    plot_samples(out_dir, samples, energies, context.true_data, context.topology)
    return metrics, samples, energies


def evaluate_peptide(x, target, context, out_dir):
    """Computes the E-W2, T-W2 and TICA-W2 of the normalized samples of a test peptide of ManyPeptidesMD and saves
    their plots

    NOTE: As in Prose, the samples of the wrong chirality are mirrored before the metrics, which use 10^4 samples.

    Args:
        * x (torch.Tensor of shape (num_samples, num_atoms, 3)): Normalized samples
        * target (Boltzmann): Target on normalized coordinates
        * context (EvalContext): Test reference, topology and TICA model of the peptide
        * out_dir (str): Output directory of the plots

    Returns:
        * metrics (dict): 'energy-w2', 'torus-w2', 'tica-w2' and the other metrics of transferable_samplers
        * energies (torch.Tensor of shape (num_samples,)): Energies of the samples in kT
    """
    def save(fig, key):
        fig.savefig(os.path.join(out_dir, key.strip('/').replace('/', '_') + '.png'), dpi=150)
        plt.close(fig)

    with torch.no_grad():
        energies = -target.log_prob(x).cpu()
    metrics = PeptideEnsembleEvaluator().evaluate({'samples': SamplesData(x.cpu(), energies)}, context, save)
    return {key.removeprefix('samples/'): value for key, value in metrics.items()}, energies


def save_results(out_dir, config, results):
    """Pickles the config and the results to out_dir/results.pkl"""
    with open(os.path.join(out_dir, 'results.pkl'), 'wb') as f:
        pickle.dump({'config': OmegaConf.to_container(config, resolve=True), 'results': results}, f)
