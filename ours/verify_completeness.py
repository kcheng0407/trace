#!/usr/bin/env python3
"""Check the independent-bias decomposition against the actual model forward.

Run `python -m ours.verify_completeness` for a data-free synthetic check.
This is a numerical diagnostic, not a reproduction of the paper's benchmarks.
"""
import argparse
import json
import os
import torch

if __package__:
    from .model import Model
    from .attribution import exact_decomposition
else:
    from model import Model
    from attribution import exact_decomposition


def check_completeness(model, arr, mask, time, static=None):
    """Return numerical errors; compare to a separate, ordinary forward pass."""
    model.eval()
    with torch.no_grad():
        contributions, bias, cached_logit = exact_decomposition(
            model, arr, mask, time, static, bias_mode='independent')
        actual_logit = model(arr, mask, time, static)[0]
    reconstructed = contributions.sum(dim=(1, 2)) + bias
    gap = (reconstructed - actual_logit).abs()
    return {
        'dtype': str(arr.dtype),
        'max_absolute_gap': gap.max().item(),
        'mean_absolute_gap': gap.mean().item(),
        'max_cached_forward_error': (cached_logit - actual_logit).abs().max().item(),
        # Absolute tolerance handles logits near zero; relative tolerance scales
        # with the prediction. The test suite separately checks the operators.
        'passed': bool(torch.allclose(reconstructed, actual_logit,
                                     rtol=1e-5 if arr.dtype == torch.float32 else 1e-10,
                                     atol=1e-5 if arr.dtype == torch.float32 else 1e-10)
                       and torch.allclose(cached_logit, actual_logit, rtol=1e-6, atol=1e-10)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype', choices=['float32', 'float64'], default='float64')
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    os.environ.update(TRACE_HEADS='2', TRACE_LAYERS='2',
                      TRACE_NO_SOFTMAX='true', TRACE_FFN='true')
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    model = Model(input_dim=4, feature_dim=8, hidden_size=16,
                  window_size=3, length=10, device='cpu').to(dtype).eval()
    arr = torch.randn(2, 10, 4, dtype=dtype)
    mask = (torch.rand_like(arr) > .3).to(dtype)
    mask[:, 0, :] = 1
    arr *= mask
    time = torch.arange(10, dtype=dtype)[:, None].expand(-1, 2)
    report = check_completeness(model, arr, mask, time)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
