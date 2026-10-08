# Minimal torch.distributed helpers for torchrun launches

# Libraries
import os
import torch


def init_distributed():
    """Initializes the NCCL process group when launched by torchrun with several processes, once per process

    Returns:
        * rank (int): Global rank
        * world_size (int): Number of processes
        * device (torch.device): Device of the process
    """
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    if world_size == 1:
        return 0, 1, torch.device('cuda')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
    return int(os.environ['RANK']), world_size, torch.device('cuda', local_rank)


def barrier():
    """Synchronizes the processes, if any"""
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def all_finite(*tensors):
    """Whether every tensor is finite on every process"""
    finite = torch.stack([torch.isfinite(tensor).all() for tensor in tensors]).all().float()
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
    return bool(finite.item())


def gather(x):
    """Concatenates the tensors x of every process along the first dimension"""
    if not torch.distributed.is_initialized():
        return x
    xs = [torch.empty_like(x) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(xs, x.contiguous())
    return torch.cat(xs)
