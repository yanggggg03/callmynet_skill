"""Shared measured-data training/checkpoints for the two new model types."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data import SCHEMA, fingerprint, load, local_path
from .networks import ResponseSurrogate, build, load_reference, response_baseline

# Reuse the existing runtime's tensor/checkpoint/support-distance implementation.
reference = load_reference('matching_reference_engine', 'engine.py')
initialize, tensor = reference.initialize, reference.tensor
save_json, state_cpu, weighted = reference.save_json, reference.state_cpu, reference.weighted


def make_runtime(model_name):
    def train(args):
        device = initialize(args.seed, args.threads, args.device)
        path, out = local_path(args.data), local_path(args.output)
        arrays, metadata = load(path)
        out.mkdir(parents=True, exist_ok=True)
        ti, vi = arrays['train_idx'], arrays['val_idx']
        mean = arrays['x'][ti].mean(0)
        std = np.maximum(arrays['x'][ti].std(0), 1e-6)
        bounds = np.asarray(metadata['length_bounds'], dtype=np.float32)
        low, span = bounds[:, 0], bounds[:, 1] - bounds[:, 0]
        context = tensor((arrays['x'] - mean) / std, device)
        lengths = tensor((arrays['y'] - low) / span, device)
        after = tensor(arrays['after'], device)
        rng = torch.Generator().manual_seed(args.seed)
        config = {
            'architecture_version': 1, 'width': args.width,
            'input_mean': mean.tolist(), 'input_std': std.tolist(),
            'mdn_components': args.mdn_components, 'ensemble_size': args.ensemble_size,
            'baseline_grid': args.baseline_grid, 'residual_limit': args.residual_limit,
            'aux_weight': args.aux_weight, 'high_reflection_weight': args.high_reflection_weight,
            'high_reflection_threshold': 0.85, 'high_reflection_slope': 0.05,
        }
        forward = ResponseSurrogate(args.surrogate_width, 3).to(device)
        optimizer = torch.optim.AdamW(forward.parameters(), lr=args.lr, weight_decay=1e-5)
        loader = DataLoader(TensorDataset(context[ti], lengths[ti], after[ti]),
                            batch_size=args.batch_size, shuffle=True, generator=rng)
        history = {'surrogate': [], 'inverse': []}
        best, stale, best_forward = float('inf'), 0, None
        print(f'Model={model_name}; data={path}; splits={[len(arrays[k+"_idx"]) for k in ("train", "val", "test")]}', flush=True)
        for epoch in range(1, args.surrogate_epochs + 1):
            forward.train()
            total = 0.
            for x, y, target in loader:
                loss = (forward(x, y) - target).square().mean()
                update(loss, optimizer, forward)
                total += float(loss.detach()) * len(x)
            forward.eval()
            with torch.no_grad():
                val = float((forward(context[vi], lengths[vi]) - after[vi]).square().mean())
            history['surrogate'].append({'epoch': epoch, 'train_mse': total/len(ti), 'val_complex_mse': val})
            print(f'forward epoch={epoch} val_complex_mse={val:.6f}', flush=True)
            if val < best:
                best, stale, best_forward = val, 0, state_cpu(forward)
            else:
                stale += 1
            if stale >= args.patience:
                break
        forward.load_state_dict(best_forward)
        forward.eval().requires_grad_(False)
        inverse = build(model_name, config).to(device)
        # Only response_residual_aux needs the baseline; no target labels enter its search.
        baseline = (response_baseline(forward, context, args.baseline_grid)
                    if model_name == 'response_residual_aux' else torch.zeros_like(context))
        quality = np.sum(arrays['after'] ** 2, axis=1)
        cfg = metadata['config']
        weight = np.maximum(cfg['quality_weight_floor'], np.exp(-quality / cfg['quality_power_scale']))
        if model_name == 'mdn_high_reflection':
            amplitude = np.linalg.norm(arrays['x'], axis=1)
            weight *= 1 + args.high_reflection_weight / (1 + np.exp(-(amplitude - .85)/.05))
        mask = (np.ones(len(quality), dtype=bool) if cfg['inverse_max_matched_mag'] is None
                else quality <= cfg['inverse_max_matched_mag']**2)
        itr, iva = ti[mask[ti]], vi[mask[vi]]
        if not len(itr) or not len(iva):
            raise ValueError('No accepted inverse train/validation rows')
        weights = tensor(weight, device)
        loader = DataLoader(TensorDataset(context[itr], lengths[itr], after[itr],
                                          baseline[itr], weights[itr]),
                            batch_size=args.batch_size, shuffle=True, generator=rng)
        optimizer = torch.optim.AdamW(inverse.parameters(), lr=args.lr, weight_decay=1e-5)
        best, stale, best_inverse, best_epoch = float('inf'), 0, None, 0
        for epoch in range(1, args.epochs + 1):
            inverse.train()
            total = 0.
            for x, y, target, initial, w in loader:
                supervision, choices, probabilities = objectives(inverse, x, y, target, initial, config)
                k = choices.shape[1]
                response = forward(x[:, None, :].expand(-1, k, -1).reshape(-1, 2), choices.reshape(-1, 2))
                power = (response.square().sum(-1).reshape(-1, k) * probabilities).sum(-1)
                loss = weighted(supervision + args.response_weight * power, w)
                update(loss, optimizer, inverse)
                total += float(loss.detach()) * len(x)
            inverse.eval()
            with torch.no_grad():
                # Same supervised objective for checkpoint selection; excludes response regularizer.
                per_row, _, _ = objectives(inverse, context[iva], lengths[iva], after[iva], baseline[iva], config)
                val = float(weighted(per_row, weights[iva]))
            history['inverse'].append({'epoch': epoch, 'train_loss': total/len(itr), 'val_supervised_score': val})
            print(f'inverse epoch={epoch} loss={total/len(itr):.6f} val={val:.6f}', flush=True)
            if val < best:
                best, stale, best_inverse, best_epoch = val, 0, state_cpu(inverse), epoch
            else:
                stale += 1
            if stale >= args.patience:
                break
        checkpoint = {
            'schema': SCHEMA, 'model_name': model_name, 'config': config, 'state': best_inverse,
            'forward_config': {'width': args.surrogate_width, 'blocks': 3}, 'forward_state': best_forward,
            'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std), 'bounds': torch.from_numpy(bounds),
            'metadata': metadata, 'data_sha256': fingerprint(path), 'training_args': vars(args),
            'best_epoch': best_epoch, 'inverse_accepted_train_rows': len(itr), 'candidates': args.candidates,
            'validation_surrogate_complex_mse': min(h['val_complex_mse'] for h in history['surrogate']),
            'support_x': context[ti].cpu(), 'support_y': lengths[ti].cpu(),
            'provenance': 'newly_trained_replacement_inspired_by_legacy_pkl; no_legacy_weights',
        }
        torch.save(checkpoint, out / 'best.pt')
        save_json(out / 'history.json', history)
        save_json(out / 'training_summary.json', {
            'schema': SCHEMA, 'model': model_name, 'data_sha256': checkpoint['data_sha256'],
            'best_epoch': best_epoch, 'length_unit': cfg['length_unit'], 'metadata': metadata,
            'config': config, 'parameters': sum(p.numel() for p in inverse.parameters()),
            'provenance': checkpoint['provenance'],
            'baseline_source': 'learned_response_grid_search' if model_name == 'response_residual_aux' else None,
        })
        print(f'Saved measured checkpoint: {out / "best.pt"}', flush=True)

    class Predictor(reference.Predictor):
        @torch.inference_mode()
        def candidates(self, raw, count=32, seed=42):
            context = (raw - self.mean) / self.std
            generator = torch.Generator(device=self.device).manual_seed(seed)
            if model_name == 'mdn_high_reflection':
                choices = self.inverse.sample(context, count, generator)
            else:
                baseline = response_baseline(self.forward, context, self.ck['config']['baseline_grid'])
                members, _ = self.inverse(context, baseline)
                choices = torch.cat([members, members.mean(1, keepdim=True), baseline[:, None, :]], 1)
            k = choices.shape[1]
            gamma = self.forward(context[:, None, :].expand(-1, k, -1).reshape(-1, 2),
                                 choices.reshape(-1, 2)).reshape(-1, k, 2)
            best = gamma.square().sum(-1).argmin(-1)
            rows = torch.arange(len(raw), device=self.device)
            selected = choices[rows, best]
            return (selected * self.span + self.low, gamma[rows, best], choices * self.span + self.low,
                    best, context, selected)

    return train, Predictor


def update(loss, optimizer, model):
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()


def objectives(inverse, context, target, matched, baseline, config):
    if inverse.is_distribution:
        loss = -inverse.log_prob(context, target)
        choices, probabilities = inverse.regularization_choices(context)
    else:
        choices, auxiliary = inverse(context, baseline)
        length_error = (choices - target[:, None, :]).square().mean((1, 2))
        aux_error = (auxiliary - matched[:, None, :]).square().mean((1, 2))
        loss = length_error + config['aux_weight'] * aux_error
        probabilities = torch.full(choices.shape[:2], 1 / choices.shape[1], device=context.device)
    return loss, choices, probabilities
