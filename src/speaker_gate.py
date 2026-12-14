"""Speaker-gated edges (B2) on the same-modality modality graph.

Builds on `ImprovedGraphNet` ('baseline_ls': same-modality edges + label smoothing). Each attention edge gets a
learned weight w = 2*sigmoid(theta) in (0, 2), applied as an additive bias log(w) on the attention score, i.e.
a_ij is proportional to w_ij * exp(score_ij). theta starts at zero, so w = 1 and the model equals 'baseline_ls'.

Gate sites:
  'graph'   - message passing (every hop): theta[l] has shape [receiver modality, sender modality, same speaker]
  'context' - context readout: theta has shape [read modality, same speaker]
Edges inside one utterance count as same speaker. Only same/different speaker is used, never the speaker identity.
B2 origin: the authors' earlier speaker-gated GraphSmile experiments (w = 2*sigmoid(theta[receiver modality, same speaker])).

Block ablations (`ablation=`; parameters and initialization are unchanged, unused ones receive no gradient):
  'no_graph'         - no message passing (H = 0): the context readout reads the initial nodes z
  'local_only'       - gamma = 0: Local head only
  'context_only'     - gamma = 1 when context is available (Local head only otherwise)
  'fixed_gate'       - gamma = 0.5 when context is available, instead of the learned mask gate
  'no_same_modality' - drop the same-modality edges between utterances (cross-modality graph only)
'shuffled_speakers' is a data ablation: see shuffle_speakers().
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .improved import ImprovedGraphNet

SITES = ('graph', 'context')
GATE_PARAMS = ('speaker_theta', 'speaker_theta_context')
MODEL_ABLATIONS = ('no_graph', 'local_only', 'context_only', 'fixed_gate', 'no_same_modality')
ABLATIONS = MODEL_ABLATIONS + ('shuffled_speakers',)


def shuffle_speakers(parts, seed):
    """Permute the speaker sequence inside every dialogue (fixed by seed, own RNG).

    Keeps each dialogue's speaker counts but breaks which utterances share a speaker."""
    rng = np.random.default_rng(10_000 + seed)
    for part in parts:
        for vid in sorted(part):
            part[vid]['speakers'] = rng.permutation(np.asarray(part[vid]['speakers']))


def log_gate(theta):
    """log w for w = 2*sigmoid(theta)."""
    return F.logsigmoid(theta) + torch.log(torch.tensor(2.0, device=theta.device))


class SpeakerGatedGraphNet(ImprovedGraphNet):
    def __init__(self, widths, hops, window, classes, sites=SITES, ablation=None):
        super().__init__(widths, hops, window, classes, 'baseline_ls')
        if not sites or any(s not in SITES for s in sites):
            raise ValueError(f'sites must be a non-empty subset of {SITES}')
        if ablation is not None and ablation not in MODEL_ABLATIONS:
            raise ValueError(f'ablation must be None or one of {MODEL_ABLATIONS}')
        self.sites = tuple(sites)
        self.ablation = ablation
        # Zero init consumes no RNG: all shared weights equal 'baseline_ls' under the same seed.
        self.speaker_theta = nn.ParameterList(
            [nn.Parameter(torch.zeros(3, 3, 2)) for _ in range(hops)] if 'graph' in sites else [])
        self.speaker_theta_context = nn.Parameter(torch.zeros(3, 2)) if 'context' in sites else None

    def forward(self, x, mask, speaker):
        # Same computation as GraphNet.forward (graph='modality', variant='no_recovery', same_modality=True),
        # plus the speaker-gate biases.
        n = len(mask)
        pos = torch.arange(n, device=mask.device)
        z = torch.stack([e(torch.where(mask[:, i, None].bool(), a, 0)) + self.identity[i]
                         for i, (e, a) in enumerate(zip(self.enc, x))], 1) * mask[:, :, None]
        count = mask.sum(1, keepdim=True)
        h = z.sum(1) / count.clamp_min(1)
        h = torch.where(count > 0, h, self.empty)
        near = (pos[:, None] - pos[None, :]).abs() <= self.window
        external = near & (pos[:, None] != pos[None, :])
        source = count[:, 0] > 0

        u = pos.repeat_interleave(3)
        modal = torch.arange(3, device=mask.device).repeat(n)
        observed = mask.reshape(-1).bool()
        cross = modal[:, None] != modal[None, :]
        if self.ablation != 'no_same_modality':
            cross = cross | (u[:, None] != u[None, :])
        allowed = near[u[:, None], u[None, :]] & cross & observed[None, :]
        initial = torch.where(observed[:, None], z.reshape(-1, 128), self.missing[modal])
        nodes = initial
        node_speaker = speaker[u]
        same = (node_speaker[:, None] == node_speaker[None, :]).long()
        for l in range(0 if self.ablation == 'no_graph' else self.hops):
            bias = log_gate(self.speaker_theta[l])[modal[:, None], modal[None, :], same] if 'graph' in self.sites else None
            msg = self.attend(self.q[l](nodes), self.k[l](nodes), self.v[l](nodes), allowed, bias)
            nodes = initial + msg
        readable = external[:, u] & observed[None, :]
        bias = None
        if 'context' in self.sites:
            same_context = (speaker[:, None] == node_speaker[None, :]).long()
            bias = log_gate(self.speaker_theta_context)[modal[None, :].expand(n, -1), same_context]
        ctx = self.attend(self.q[-1](h), self.k[-1](nodes), self.v[-1](nodes), readable, bias)

        available = (external & source[None, :]).any(-1)
        local = self.local(h)
        context = self.context(ctx)
        gate = {'local_only': torch.zeros_like(available[:, None], dtype=local.dtype),
                'context_only': available[:, None].to(local.dtype),
                'fixed_gate': 0.5 * available[:, None].to(local.dtype)}.get(self.ablation)
        if gate is None:
            gate = self.mask_gate(mask).sigmoid() * available[:, None]
        logits = (1 - gate) * local.log_softmax(-1) + gate * context.log_softmax(-1)
        return dict(logits=logits, local=local, context=context, gate=gate[:, 0], available=available,
                    generated=torch.zeros_like(z), z=z, ctx=ctx, r=h)

    def gate_table(self):
        """Learned w = 2*sigmoid(theta): graph[hop][receiver][sender][different, same speaker], context[read][different, same]."""
        out = {}
        if 'graph' in self.sites:
            out['graph'] = [(2 * torch.sigmoid(t)).tolist() for t in self.speaker_theta]
        if 'context' in self.sites:
            out['context'] = (2 * torch.sigmoid(self.speaker_theta_context)).tolist()
        return out


def param_groups(model, gate_lr):
    """AdamW groups: speaker-gate thetas get their own learning rate (they receive tiny gradients)."""
    gate = [p for n, p in model.named_parameters() if n.split('.')[0] in GATE_PARAMS]
    rest = [p for n, p in model.named_parameters() if n.split('.')[0] not in GATE_PARAMS]
    return [{'params': rest}] + ([{'params': gate, 'lr': gate_lr}] if gate else [])
