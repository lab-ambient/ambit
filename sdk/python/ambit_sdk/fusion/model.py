from typing import Sequence
import torch
from torch import nn


def _masked_softmax(logits, mask, dim):
    # Invalid entries must never dominate very negative, but valid, logits.
    # Empty rows are replaced before softmax so backward never sees NaNs.
    masked = logits.masked_fill(~mask, float('-inf'))
    masked = torch.where(mask.any(dim=dim, keepdim=True), masked, torch.zeros_like(masked))
    return masked.softmax(dim=dim) * mask.to(logits.dtype)


class FusionModel(nn.Module):
    """Fuse (tokens, valid_mask, quality) triples into [B,K,D] plus [B] validity.

    Time filtering belongs to the request adapter. Quality is a declared scalar
    feature, not confidence. Shapes/modalities are fixed in a deployed package.
    Invalid values are sanitized before any arithmetic, including attention.
    """
    def __init__(self, input_dims: Sequence[int], hidden_dim=16, output_tokens=2, strategy='gated'):
        super().__init__()
        if not input_dims or any(type(d) is not int or d <= 0 for d in input_dims):
            raise ValueError('input_dims must contain positive integers')
        if strategy not in ('concat', 'gated', 'latent') or type(hidden_dim) is not int or type(output_tokens) is not int or hidden_dim < 1 or output_tokens < 1:
            raise ValueError('invalid fusion configuration')
        self.input_dims = tuple(input_dims)
        self.hidden_dim, self.output_tokens, self.strategy = hidden_dim, output_tokens, strategy
        self.projections = nn.ModuleList(nn.Linear(d, hidden_dim) for d in input_dims)
        self.gates = nn.ModuleList(nn.Linear(hidden_dim + 1, 1) for _ in input_dims)
        self.concat = nn.Linear(len(input_dims) * (hidden_dim + 1), output_tokens * hidden_dim)
        self.expand = nn.Linear(hidden_dim, output_tokens * hidden_dim)
        self.queries = nn.Parameter(torch.randn(output_tokens, hidden_dim) * 0.1)
        self.modality = nn.Parameter(torch.randn(len(input_dims), hidden_dim) * 0.1)

    def forward(self, *streams):
        if len(streams) != 3 * len(self.input_dims):
            raise ValueError('expected tokens, mask, quality for each registered modality')
        if not torch.jit.is_tracing():
            batch = streams[0].shape[0] if streams[0].ndim == 3 else -1
            for i, dim in enumerate(self.input_dims):
                x, mask, quality = streams[3*i:3*i+3]
                if x.ndim != 3 or x.shape[0] != batch or batch < 1 or x.shape[1] < 1 or x.shape[2] != dim:
                    raise ValueError('invalid token dimensions; batch rows must be aligned')
                if x.dtype != torch.float32 or mask.dtype != torch.bool or quality.dtype != torch.float32:
                    raise ValueError('expected float32 tokens/quality and bool mask')
                if mask.shape != x.shape[:2] or quality.shape != mask.shape:
                    raise ValueError('mask and quality shapes must match tokens')
                if x.device != mask.device or x.device != quality.device or x.device != self.modality.device:
                    raise ValueError('all tensors must use the same device')
                if not torch.isfinite(x[mask]).all() or not torch.isfinite(quality[mask]).all():
                    raise ValueError('valid inputs must be finite')
        pooled, present, qualities, encoded, masks = [], [], [], [], []
        for i, projection in enumerate(self.projections):
            x, mask, quality = streams[i * 3:i * 3 + 3]
            clean = torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))
            z = projection(clean) + self.modality[i]
            z = torch.where(mask.unsqueeze(-1), z, torch.zeros_like(z))
            count = mask.sum(dim=1, keepdim=True).clamp(min=1).to(z.dtype)
            pooled.append(z.sum(dim=1) / count)
            present.append(mask.any(dim=1))
            qualities.append(torch.where(mask, quality, torch.zeros_like(quality)).sum(dim=1, keepdim=True) / count)
            encoded.append(z)
            masks.append(mask)
        availability = torch.stack(present, dim=1)
        valid = availability.any(dim=1)
        if self.strategy == 'concat':
            combined = torch.cat([torch.cat([z, p.unsqueeze(-1).to(z.dtype)], dim=-1) for z, p in zip(pooled, present)], dim=-1)
            result = self.concat(combined).reshape(-1, self.output_tokens, self.hidden_dim)
        elif self.strategy == 'gated':
            logits = torch.cat([gate(torch.cat([z, q], dim=-1)) for gate, z, q in zip(self.gates, pooled, qualities)], dim=1)
            weights = _masked_softmax(logits, availability, dim=1)
            z = (torch.stack(pooled, dim=1) * weights.unsqueeze(-1)).sum(dim=1)
            result = self.expand(z).reshape(-1, self.output_tokens, self.hidden_dim)
        else:
            z, mask = torch.cat(encoded, dim=1), torch.cat(masks, dim=1)
            logits = torch.einsum('kd,btd->bkt', self.queries, z) / self.hidden_dim ** 0.5
            weights = _masked_softmax(logits, mask.unsqueeze(1), dim=-1)
            result = weights @ z
        result = torch.where(valid[:, None, None], result, torch.zeros_like(result))
        return result, valid
