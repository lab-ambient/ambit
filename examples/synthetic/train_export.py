"""Two synthetic tasks exercise the SAME SDK/runtime. No real sensor claims."""
import argparse
from collections import OrderedDict
from pathlib import Path
import json
import torch
from torch import nn
from ambit_sdk.fusion import FusionModel
from ambit_sdk.export import export_package


class DemoModel(nn.Module):
    def __init__(self, task, strategy):
        super().__init__()
        self.fusion = FusionModel([3, 2], strategy=strategy)
        self.head = nn.Linear(16, 2 if task == 'classification' else 1)

    def forward(self, a, a_mask, a_quality, b, b_mask, b_quality):
        tokens, valid = self.fusion(a, a_mask, a_quality, b, b_mask, b_quality)
        values = self.head(tokens.mean(dim=1))
        return torch.where(valid[:, None], values, torch.zeros_like(values)), valid


def batch(n):
    a, b = torch.randn(n, 8, 3), torch.randn(n, 5, 2)
    am, bm = torch.rand(n, 8) > .1, torch.rand(n, 5) > .1
    am[torch.rand(n) < .15] = False
    bm[torch.rand(n) < .15] = False
    return OrderedDict(a=a, a_mask=am, a_quality=torch.ones(n, 8), b=b, b_mask=bm, b_quality=torch.ones(n, 5))


def target(data):
    def mean(x, mask):
        return torch.where(mask, x[:, :, 0], 0).sum(1) / mask.sum(1).clamp(min=1)
    return mean(data['a'], data['a_mask']) + mean(data['b'], data['b_mask'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('artifacts'))
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--strategy', choices=['concat', 'gated', 'latent'], default='gated')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    torch.set_num_threads(1)
    reports = {}
    for task in ['classification', 'regression']:
        torch.manual_seed(42)
        model = DemoModel(task, args.strategy)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        model.train()
        for _ in range(args.steps):
            data = batch(32)
            values, valid = model(*data.values())
            y = target(data)
            loss = nn.functional.cross_entropy(values[valid], (y[valid] > 0).long()) if task == 'classification' else nn.functional.mse_loss(values[valid, 0], y[valid])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            test = batch(256)
            values, valid = model(*test.values())
            truth = target(test)
            metric = ((values[valid].argmax(1) == (truth[valid] > 0)).float().mean() if task == 'classification' else (values[valid, 0] - truth[valid]).square().mean()).item()
        sample = batch(1)
        sample['a_mask'][:] = True
        sample['b_mask'][:] = True
        missing = {k: v.clone() for k, v in sample.items()}
        missing['b_mask'][:] = False
        empty = {k: v.clone() for k, v in missing.items()}
        empty['a_mask'][:] = False
        destination = args.output / task
        export_package(model, sample, destination, name=f'synthetic-{task}', task={'type': task, 'synthetic': True}, cases={'missing': missing, 'empty': empty}, model_card=f'# Synthetic {task}\n\nSynthetic engineering example; not validated on real-world sensing data.\nSeed: 42. Training steps: {args.steps}. Fusion: {args.strategy}.\n')
        reports[task] = {'metric': 'accuracy' if task == 'classification' else 'mse', 'value': metric, 'seed': 42, 'steps': args.steps, 'synthetic': True}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'training-report.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
