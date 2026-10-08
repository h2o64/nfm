# Exponential moving average of the weights of a model

# Libraries
import copy
import torch


class EMA:
    """Exponential moving average of the parameters, with the warm-up decay min(decay, (1 + n) / (10 + n))"""

    def __init__(self, model, decay=0.999):
        """Builds the average from a copy of the model

        Args:
            * model (torch.nn.Module): Model to average
            * decay (float): Decay rate (default is 0.999)
        """
        self.model = copy.deepcopy(model).requires_grad_(False)
        self.decay = decay
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model):
        """Moves the average toward the current parameters of model"""
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        torch._foreach_lerp_(list(self.model.parameters()), list(model.parameters()), 1.0 - decay)

    def state_dict(self):
        """Returns the averaged weights and the number of updates"""
        return {'model': self.model.state_dict(), 'num_updates': self.num_updates}

    def load_state_dict(self, state_dict):
        """Restores the averaged weights and the number of updates"""
        self.model.load_state_dict(state_dict['model'])
        self.num_updates = state_dict['num_updates']
