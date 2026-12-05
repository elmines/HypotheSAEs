import torch
@torch.no_grad
def decoupled_l1(optimizer: torch.optim.Optimizer, *args, **kwargs):
    for param_group in optimizer.param_groups:
        if not (weight_decay := param_group.get('my_decay')):
            continue
        lr = param_group['lr']
        step_size = lr * weight_decay
        for p in param_group['params']:
            new_val = torch.sign(p) * torch.clamp(torch.abs(p) - step_size, min=0)
            p.copy_(new_val)

__all__ = ['decoupled_l1']