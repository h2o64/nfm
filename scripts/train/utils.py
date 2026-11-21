# Training loop shared by the training scripts

# Libraries
import math
import os
import random
from functools import partial
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils._pytree import tree_map
from tqdm import tqdm
from nfm.molecules.data import train_loader
from nfm.utils.ddp import all_finite
from nfm.utils.ema import EMA


def set_seed(seed):
    """Seeds the three random number generators"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def flow_optimizer(model, cfg, num_steps):
    """AdamW with the one-cycle schedule of the flow recipe"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay,
                                  fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=num_steps,
                                                    pct_start=cfg.pct_start, anneal_strategy='cos', cycle_momentum=False,
                                                    div_factor=cfg.div_factor, final_div_factor=cfg.final_div_factor)
    return optimizer, scheduler


def flow_map_lr(step, cfg, num_steps):
    """Learning-rate factor of the cosine, sqrt-anneal and flat-then-sqrt schedules

    NOTE: The cosine and sqrt-anneal schedules warm up linearly from 1e-6, the flat-then-sqrt one holds the
    maximum rate for decay_steps steps and has no warmup.
    """
    if cfg.schedule == 'flat_sqrt':
        return 1.0 / math.sqrt(max(step / cfg.decay_steps, 1.0))
    min_lr = 1e-6 / cfg.lr
    warmup = max(1, int(cfg.warmup_pct * num_steps))
    if step <= warmup:
        return min_lr + step / warmup * (1.0 - min_lr)
    if cfg.schedule == 'cosine':
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (num_steps - warmup))) * (1.0 - min_lr)
    return math.sqrt(warmup / step)


def flow_map_optimizer(model, cfg, num_steps):
    """AdamW or RAdam with the schedule of the flow-map recipes"""
    assert cfg.optimizer in ['adamw', 'radam'] and cfg.schedule in ['cosine', 'sqrt_anneal', 'flat_sqrt']
    if cfg.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                      weight_decay=cfg.weight_decay, fused=True)
    else:
        optimizer = torch.optim.RAdam(model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), eps=cfg.eps,
                                      weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, partial(flow_map_lr, cfg=cfg, num_steps=num_steps))
    return optimizer, scheduler


def fit(model, loss_fn, dataset, optimizer, scheduler, num_steps, cfg, rank=0, world_size=1,
        advance_schedule_on_skips=True):
    """Trains a model in bf16, keeping an EMA of its weights

    NOTE: Training resumes from out_dir/checkpoint.pt when it exists, where the data order left it. A step whose
    loss or gradient norm is not finite on some process is skipped, and training stops after 500 skipped steps in
    a row.

    Args:
        * model (torch.nn.Module): Model, already on its device
        * loss_fn (function): Maps (module, batch) to the per-sample loss, module wrapping model for DDP and compile,
            the batch being a tensor of samples or, for a stream of padded peptides, a dict
        * dataset (torch.utils.data.Dataset): Training dataset or stream of padded peptides, split across the processes
        * optimizer (torch.optim.Optimizer): Optimizer
        * scheduler (torch.optim.lr_scheduler.LRScheduler): Learning-rate schedule
        * num_steps (int): Number of steps
        * cfg (DictConfig): Full config, with out_dir and training.{batch_size, grad_clip, ema_decay, save_every, compile}
        * rank (int): Rank of the process (default is 0)
        * world_size (int): Number of processes (default is 1)
        * advance_schedule_on_skips (bool): Whether the skipped steps advance the schedule (default is True)

    Returns:
        * ema (EMA): Moving average of the weights
    """
    # Resume or start the run
    device = next(model.parameters()).device
    ema = EMA(model, cfg.training.ema_decay)
    checkpoint_path = os.path.join(cfg.out_dir, 'checkpoint.pt')
    start = 0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model'])
        ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start = checkpoint['step']
    elif rank == 0:
        os.makedirs(cfg.out_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(cfg.out_dir, 'config.yaml'), resolve=True)
    # Split the batches across the processes, from the batch where the run stopped
    assert cfg.training.batch_size % world_size == 0
    batches = train_loader(dataset, cfg.training.batch_size // world_size, rank, world_size, start)
    # Wrap the model, the static graph letting some parameters go without gradients (the divergence head in LSD)
    module = model
    if world_size > 1:
        module = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], static_graph=True)
    if cfg.training.compile:
        module = torch.compile(module)
    # Train
    num_skips = 0
    pbar = tqdm(range(start, num_steps), initial=start, total=num_steps, disable=rank > 0, mininterval=10)
    for step in pbar:
        batch = tree_map(lambda x: x.to(device, non_blocking=True), next(batches))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = loss_fn(module, batch).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        finite = all_finite(loss, grad_norm)
        if finite:
            optimizer.step()
            ema.update(model)
            num_skips = 0
        else:
            num_skips += 1
            assert num_skips < 500, f'The 500 steps up to step {step + 1} were all skipped'
        if finite or advance_schedule_on_skips:
            scheduler.step()
        pbar.set_postfix(loss=loss.item(), grad_norm=grad_norm.item(), lr=scheduler.get_last_lr()[0], refresh=False)
        # Persist the run
        if rank == 0 and ((step + 1) % cfg.training.save_every == 0 or step + 1 == num_steps):
            torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'step': step + 1}, checkpoint_path)
    return ema
