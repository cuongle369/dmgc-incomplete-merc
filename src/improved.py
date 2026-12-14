"""Selected improvements: same-modality graph, LS and optional supervised gate.

The legacy GraphNet defaults and published checkpoint loader remain unchanged.
Names of learned tensors match the audited convergence3_20261022 checkpoints.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .net import GraphNet

VARIANTS = ('baseline_ls', 'supervised_gate_ls')


class ImprovedGraphNet(GraphNet):
    def __init__(self, widths, hops, window, classes, architecture='supervised_gate_ls'):
        if architecture not in VARIANTS:
            raise ValueError(f'Unknown improved architecture: {architecture}')
        super().__init__(widths, 'modality', 'no_recovery', hops, window, classes,
                         same_modality=True)
        self.architecture = architecture
        if architecture == 'supervised_gate_ls':
            # Preserve initialization/RNG of all shared parameters.
            with torch.random.fork_rng(devices=[]):
                self.confidence_gate = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.confidence_gate[-1].weight)
            nn.init.zeros_(self.confidence_gate[-1].bias)

    def forward(self, x, mask, speaker):
        out = super().forward(x, mask, speaker)
        if self.architecture == 'baseline_ls':
            return out
        ps = [out[k].detach().softmax(-1) for k in ('local', 'context')]
        entropy = [-(p * p.clamp_min(1e-8).log()).sum(-1, keepdim=True)
                   / torch.log(p.new_tensor(float(self.classes))) for p in ps]
        margins = [p.topk(2, dim=-1).values.diff(dim=-1).neg() for p in ps]
        out['gate_logit'] = (self.mask_gate(mask) + self.confidence_gate(
            torch.cat([mask, *entropy, *margins], -1)))[:, 0]
        g = out['gate_logit'].sigmoid() * out['available']
        out['gate'] = g
        out['logits'] = ((1-g[:, None]) * out['local'].log_softmax(-1)
                         + g[:, None] * out['context'].log_softmax(-1))
        return out


def gate_supervision_loss(out, labels):
    """Labels used only in training loss; detached predictions define eligibility."""
    local_correct = out['local'].detach().argmax(-1) == labels
    context_correct = out['context'].detach().argmax(-1) == labels
    eligible = (local_correct ^ context_correct) & out['available']
    if eligible.any():
        return F.binary_cross_entropy_with_logits(
            out['gate_logit'][eligible], context_correct[eligible].to(out['gate_logit'].dtype))
    return out['gate_logit'].sum() * 0


def training_loss(out, labels, architecture):
    if architecture not in VARIANTS:
        raise ValueError(architecture)
    loss = F.cross_entropy(out['logits'], labels, label_smoothing=0.05)
    if architecture == 'supervised_gate_ls':
        loss = loss + 0.1 * gate_supervision_loss(out, labels)
    return loss


class ValidationStopper:
    """Strict WF1 improvement, first maximum including epoch zero."""
    def __init__(self, max_epochs=100, min_epochs=35, patience=15):
        if not (1 <= min_epochs <= max_epochs and patience >= 1):
            raise ValueError('Require 1 <= min_epochs <= max_epochs and patience >= 1')
        self.max_epochs, self.min_epochs, self.patience = max_epochs, min_epochs, patience
        self.best, self.best_epoch, self.last_epoch = -1.0, 0, -1

    def update(self, epoch, wf1):
        if epoch != self.last_epoch + 1 or not (0 <= wf1 <= 1):
            raise ValueError('Require consecutive epochs from zero and finite WF1 in [0,1]')
        self.last_epoch = epoch
        improved = wf1 > self.best
        if improved:
            self.best, self.best_epoch = wf1, epoch
        stop = epoch >= self.max_epochs or (
            epoch >= self.min_epochs and epoch - self.best_epoch >= self.patience)
        return improved, stop
