"""Explicitly defined replacements, not reconstructions of legacy PKL forwards."""
import importlib.util
import math
from pathlib import Path

import torch
from torch import nn


def load_reference(name, filename):
    path = Path(__file__).resolve().parents[1] / 'residual_mlp' / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = load_reference('matching_reference_networks', 'networks.py')
ResponseSurrogate = reference.ResponseSurrogate


class InputFeatures(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('input_mean', torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('input_std', torch.tensor(std, dtype=torch.float32))

    def polar(self, context):
        raw = context * self.input_std + self.input_mean
        magnitude = raw.norm(dim=-1, keepdim=True).clamp(0, 1)
        # Avoid undefined phase at zero magnitude; do not divide by zero.
        unit = raw / magnitude.clamp_min(1e-8)
        unit = torch.where(magnitude > 1e-8, unit, torch.zeros_like(unit))
        return magnitude, unit[:, 1:2], unit[:, :1]


class MixtureDesigner(InputFeatures):
    """Five-component by default; logistic-normal density on actuator bounds."""
    is_flow = False
    is_distribution = True

    def __init__(self, config):
        super().__init__(config['input_mean'], config['input_std'])
        width = config['width']
        self.components = config['mdn_components']
        self.net = nn.Sequential(nn.Linear(3, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU())
        self.fc_pi = nn.Linear(width, self.components)
        self.fc_mu = nn.Linear(width, 2 * self.components)
        self.fc_sigma = nn.Linear(width, 2 * self.components)

    def distribution(self, context):
        h = self.net(torch.cat(self.polar(context), -1))
        logits = self.fc_pi(h)
        mu = self.fc_mu(h).reshape(-1, self.components, 2)
        # Bounded positive scales make sampling and log-density finite.
        sigma = 0.03 + 1.97 * torch.sigmoid(self.fc_sigma(h).reshape(-1, self.components, 2))
        return logits, mu, sigma

    def log_prob(self, context, lengths):
        logits, mu, sigma = self.distribution(context)
        y = lengths.clamp(1e-5, 1 - 1e-5)
        z = torch.logit(y)[:, None, :]
        normal = (-0.5 * ((z - mu) / sigma).square()
                  - sigma.log() - 0.5 * math.log(2 * math.pi)).sum(-1)
        jacobian = -torch.log(y * (1 - y)).sum(-1)
        return torch.logsumexp(logits.log_softmax(-1) + normal, -1) + jacobian

    def regularization_choices(self, context):
        logits, mu, _ = self.distribution(context)
        return torch.sigmoid(mu), logits.softmax(-1)

    def sample(self, context, count=32, generator=None):
        if count < 1:
            raise ValueError('Candidate count must be positive')
        logits, mu, sigma = self.distribution(context)
        # Keep distinct component centers before filling the remaining slots by sampling.
        keep = min(count, self.components)
        order = logits.argsort(-1, descending=True)[:, :keep]
        centers = mu.gather(1, order[..., None].expand(-1, -1, 2))
        if count == keep:
            return centers.sigmoid()
        indices = torch.multinomial(logits.softmax(-1), count - keep,
                                    replacement=True, generator=generator)
        gather = indices[..., None].expand(-1, -1, 2)
        noise = torch.randn(len(context), count - keep, 2,
                            device=context.device, generator=generator)
        sampled = mu.gather(1, gather) + sigma.gather(1, gather) * noise
        return torch.cat([centers, sampled], 1).sigmoid()


class ResponseResidualAux(InputFeatures):
    """Response-search baseline + independent residual MLPs + complex auxiliary task.

    The baseline comes from a learned response surrogate. No uncalibrated
    apparatus geometry or recovered legacy physics formula is claimed.
    """
    is_flow = False
    is_distribution = False

    def __init__(self, config):
        super().__init__(config['input_mean'], config['input_std'])
        width = config['width']
        self.residual_limit = config['residual_limit']
        self.members = nn.ModuleList([
            nn.Sequential(nn.Linear(7, width), nn.ReLU(),
                          nn.Linear(width, max(8, width // 2)), nn.ReLU(),
                          nn.Linear(max(8, width // 2), 4))
            for _ in range(config['ensemble_size'])
        ])

    def forward(self, context, baseline):
        mag, sine, cosine = self.polar(context)
        phase = torch.atan2(sine, cosine) / math.pi
        # Scale dB and phase explicitly; all feature transforms are checkpointed.
        db = (20 * torch.log10(mag.clamp_min(1e-6))) / 120
        features = torch.cat([db, mag, phase, sine, cosine, baseline], -1)
        output = torch.stack([member(features) for member in self.members], 1)
        delta = self.residual_limit * output[..., :2].tanh()
        lengths = (baseline[:, None, :] + delta).clamp(0, 1)
        raw_aux = output[..., 2:]
        auxiliary = raw_aux / torch.sqrt(1 + raw_aux.square().sum(-1, keepdim=True))
        return lengths, auxiliary


def response_baseline(forward, context, grid_size=9, batch_size=256):
    """Bounded deterministic search, independent of inverse train/val/test labels."""
    axis = torch.linspace(0, 1, grid_size, device=context.device)
    grid = torch.cartesian_prod(axis, axis)
    selected = []
    with torch.no_grad():
        for batch in context.split(batch_size):
            n, k = len(batch), len(grid)
            responses = forward(batch[:, None, :].expand(-1, k, -1).reshape(-1, 2),
                                grid[None, :, :].expand(n, -1, -1).reshape(-1, 2))
            best = responses.square().sum(-1).reshape(n, k).argmin(-1)
            selected.append(grid[best])
    return torch.cat(selected, 0)


def build(name, config):
    if name == 'mdn_high_reflection':
        return MixtureDesigner(config)
    if name == 'response_residual_aux':
        return ResponseResidualAux(config)
    raise ValueError(f'Unknown reconstructed architecture: {name}')
