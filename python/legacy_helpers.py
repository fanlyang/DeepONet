#!/usr/bin/env python3
"""Train a shared CNN-branch patch smoother on the 4096-DoF torus.

Use the verified 32x32 DoF order. Each patch supplies exactly 1024 entries
from the global fine-space residual r = A e_F. Two zero-padded convolutions
use only those patch entries. The trunk evaluates the same analytic Fourier
functions on each patch's absolute or normalized patch-local torus angles.

Training uses the global projected fine A-energy objective. The CLI is for
4096 DoFs; the CNN itself can accept other square input grids with matching
coordinate features. Run with --help for the input paths and training options.

Use --init-checkpoint to start from saved model weights with a fresh optimizer.
In that mode --epochs counts additional epochs.
"""
import argparse
import hashlib
import csv
import json
import sys
from pathlib import Path
from math import isqrt

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def np_array(v):
    return v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)


def patch_fourier_features(xi, eta, modes):
    """Fixed feature ordering, evaluated at the supplied torus angles."""
    features = [np.ones_like(xi)]
    for a in range(-modes, modes + 1):
        for b in range(-modes, modes + 1):
            if a > 0 or (a == 0 and b > 0):
                phase = a * xi + b * eta
                features.extend((np.cos(phase), np.sin(phase)))
    return np.column_stack(features)


class CNNPatchSmoother(nn.Module):
    """Map (batch, n*n) residuals and (n*n, K) features to nodal updates."""

    def __init__(self, feature_count, channels, residual_scale, input_channels=1):
        super().__init__()
        self.register_buffer('residual_scale', torch.tensor(residual_scale, dtype=torch.float64))
        self.branch = nn.Sequential(
            nn.Conv2d(input_channels, channels, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, feature_count, 1, bias=False),
        )
        # A fresh smoother starts at the no-update baseline.
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, residual, trunk, metric=None):
        nodes = residual.shape[1]
        side = isqrt(nodes)
        if side * side != nodes or trunk.shape != (nodes, self.branch[-1].out_channels):
            raise ValueError('Expected a square residual grid and matching trunk features')
        grid = (residual / self.residual_scale).reshape(-1, 1, side, side)
        if self.branch[0].in_channels == 3:
            if metric is None or metric.shape != (2, side, side):
                raise ValueError('Expected two normalized metric planes')
            grid = torch.cat((grid, metric.unsqueeze(0).expand(len(grid), -1, -1, -1)), dim=1)
        # Enforce B(0,g)=0 for the geometry-conditioned model.
        branch = self.branch(grid)
        if self.branch[0].in_channels == 3:
            zero_grid = torch.cat((torch.zeros_like(grid[:, :1]), grid[:, 1:]), dim=1)
            branch = branch - self.branch(zero_grid)
        branch = branch.flatten(start_dim=2).transpose(1, 2)
        correction = (branch * trunk.unsqueeze(0)).sum(dim=-1)
        return self.residual_scale * correction


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_verified_config(path, matrix_path, coords_path, n):
    """Use ONLY the audited mapping. Never repartition or reorder during training."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Run verify_four_patch_geometry.py first: {path}')
    with np.load(path, allow_pickle=False) as z:
        parts = z['original_patch_indices'].astype(np.int64)
        aligned = z['aligned_patch_indices'].astype(np.int64)
        perm = z['permutation'].astype(np.int64)
        inv = z['inverse_permutation'].astype(np.int64)
        matrix_hash = str(z['matrix_sha256'].item())
        coords_hash = str(z['coords_sha256'].item())
        radius = float(z['major_radius'].item())
    if matrix_hash != sha256_file(matrix_path):
        raise ValueError('Matrix file changed since verification; rerun verification')
    if coords_hash != sha256_file(coords_path):
        raise ValueError('Coordinate file changed since verification; rerun verification')
    if parts.shape != (4, 1024) or aligned.shape != (4, 1024):
        raise ValueError('Verified patch shapes must be (4,1024)')
    if not np.array_equal(np.sort(parts.ravel()), np.arange(n)):
        raise ValueError('Verified original patch indices are not a partition')
    if not np.array_equal(np.sort(aligned.ravel()), np.arange(n)):
        raise ValueError('Verified aligned patch indices are not a partition')
    if not np.array_equal(perm, aligned.ravel()) or not np.array_equal(perm[inv], np.arange(n)):
        raise ValueError('Verified permutation/inverse mismatch')
    if any(set(parts[i]) != set(aligned[i]) for i in range(4)):
        raise ValueError('Canonical mapping changes patch membership')
    return parts, aligned, radius


def energy(A, E):
    return np.einsum('bi,bi->b', E, (A @ E.T).T)


def sparse_torch(A, dtype, device):
    coo = A.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
    vals = torch.tensor(coo.data, dtype=dtype, device=device)
    return torch.sparse_coo_tensor(idx, vals, A.shape, device=device).coalesce()


def make_data(core, count, role, cfg, A, n, xi, eta, distribution, seed):
    if distribution == 'original':
        def energy_columns(V):
            return np.sum(V * (A @ V), axis=0)
        R, E, _ = core.make_dataset(count, role, cfg, A, n, xi, eta, energy_columns)
        E = np.asarray(E, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
    else:
        rng = np.random.default_rng(seed + 1009 * role)
        E = rng.normal(size=(count, n))
        R = (A @ E.T).T
    if E.shape != (count, n) or R.shape != (count, n):
        raise ValueError(f'Unexpected dataset shapes: E={E.shape}, R={R.shape}')
    if not (np.isfinite(E).all() and np.isfinite(R).all()):
        raise ValueError('Dataset contains NaN/inf')
    rel = np.linalg.norm(R - (A @ E.T).T) / max(np.linalg.norm(R), 1e-30)
    if rel > 2e-5:
        raise ValueError(f'Original dataset residual does not match A@e: {rel:.3g}')
    return R, E



class CoarseProjector:
    """A-orthogonal complement, using A and P, NOT an assembled coarse A_H."""
    def __init__(self, A, P):
        self.P = P.tocsr().astype(np.float64)
        self.AP = (A @ self.P).toarray()  # (4096, 1024), only ~32 MiB
        Ac = (self.P.T @ (A @ self.P)).toarray()
        Ac = (Ac + Ac.T) * 0.5
        self.chol = la.cho_factor(Ac, lower=True, check_finite=True)
        self.Ac = Ac

    def project(self, V):
        """V shape (batch,4096), return Pi_F V, preserving row order."""
        rhs = V @ self.AP
        coeff = la.cho_solve(self.chol, rhs.T, check_finite=False).T
        return V - (self.P @ coeff.T).T

    def fine_energy(self, A, V):
        """Energy of Pi_F V via Schur-complement identity (no dense Pi_F)."""
        av = energy(A, V)
        rhs = V @ self.AP
        coeff = la.cho_solve(self.chol, rhs.T, check_finite=False).T
        return av - np.sum(rhs * coeff, axis=1)


def project_dataset(A, projector, E, normalization, min_relative_energy):
    """Reject near-zero projected errors; do not delete tiny vector entries."""
    raw_energy = energy(A, E)
    if not np.all(np.isfinite(raw_energy)) or np.any(raw_energy <= 0):
        raise ValueError('Raw error energy must be finite and positive')
    F = projector.project(E)
    fine_en = energy(A, F)
    valid = np.isfinite(fine_en) & (fine_en > min_relative_energy * raw_energy)
    if not np.all(valid):
        print(f'Filtered {np.count_nonzero(~valid)} degenerate projected samples')
    F = F[valid]
    fine_en = fine_en[valid]
    if len(F) == 0:
        raise ValueError('No valid projected errors remain; change sample distribution')
    if normalization == 'energy':
        F = F / np.sqrt(fine_en)[:, None]
    R = (A @ F.T).T
    defect = np.linalg.norm(R @ projector.P.toarray()) / max(np.linalg.norm(R), 1e-30)
    print(f'Projected samples: {len(F)}; relative ||P.T r||/||r|| = {defect:.3e}')
    if defect > 1e-6:
        raise ValueError('Projection orthogonality check failed')
    return R, F

def summarize(values):
    v = np.asarray(values, dtype=np.float64)
    return dict(mean=float(v.mean()), median=float(np.median(v)),
                p95=float(np.percentile(v, 95)),
                worse_than_no_update_pct=float(100 * np.mean(v > 1)))


class TorchFineEnergy:
    """Differentiable A-energy of the fine projection for a batch of row vectors."""

    def __init__(self, A, projector, dtype, device):
        self.A = sparse_torch(A, dtype, device)
        self.AP = torch.as_tensor(projector.AP, dtype=dtype, device=device)
        coarse_matrix = torch.as_tensor(projector.Ac, dtype=dtype, device=device)
        self.coarse_cholesky = torch.linalg.cholesky(coarse_matrix)

    def __call__(self, vectors):
        Av = torch.sparse.mm(self.A, vectors.T).T
        total_energy = (vectors * Av).sum(dim=1)
        coarse_rhs = vectors @ self.AP
        coarse_coeff = torch.cholesky_solve(coarse_rhs.T, self.coarse_cholesky).T
        coarse_energy = (coarse_rhs * coarse_coeff).sum(dim=1)
        return (total_energy - coarse_energy).clamp_min(0)


def assemble_patch_correction(model, residual, patch_indices, trunks, active_patches, metrics):
    """Gather from one global residual and scatter simultaneous patch updates."""
    correction = torch.zeros_like(residual)
    for patch_id in active_patches:
        indices = patch_indices[patch_id]
        local_residual = residual.index_select(1, indices)
        local_correction = model(local_residual, trunks[patch_id], metrics[patch_id])
        correction = correction.index_copy(1, indices, local_correction)
    return correction


def projected_fine_energy_loss(fine_energy, error, residual, correction):
    """Batch mean of squared remaining fine-energy norm ratios.

    The input error is already in the fine space and residual = A @ error.
    Project only the remaining error before measuring its energy.
    """
    remaining_energy = fine_energy(error - correction)
    initial_energy = (error * residual).sum(dim=1).clamp_min(1e-24)
    return (remaining_energy / initial_energy).mean()


def make_loader(dataset, batch_size, dtype, shuffle):
    residual, error = dataset
    tensors = TensorDataset(torch.as_tensor(residual, dtype=dtype),
                            torch.as_tensor(error, dtype=dtype))
    return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--input-channels', type=int, choices=[1,3], default=3)
    ap.add_argument('--matrix', default='leveldata/A4096.npz')
    ap.add_argument('--coords', default='leveldata/X4096.npy')
    ap.add_argument('--prolongation', default='leveldata/prolongation1.npz')
    ap.add_argument('--normalization', choices=['energy', 'residual-only'], default='residual-only',
                    help='energy: unit A-energy targets (Stage I); residual-only: keep target amplitudes')
    ap.add_argument('--min-relative-energy', type=float, default=1e-12,
                    help='Discard projected samples with fine energy <= this fraction of raw energy')
    ap.add_argument('--core-dir', default='..')
    ap.add_argument('--verified-config', required=True,
                    help='verified_config.npz produced by verify_four_patch_geometry.py')
    ap.add_argument('--train-patches', default='1,2',
                    help='1-based patch IDs used in the joint loss; other patches are spatial holdouts')
    ap.add_argument('--distribution', choices=['original', 'gaussian'], default='original')
    ap.add_argument('--train', type=int, default=4000)
    ap.add_argument('--val', type=int, default=500)
    ap.add_argument('--test', type=int, default=500)
    ap.add_argument('--channels', type=int, default=32)
    ap.add_argument('--fourier-modes', type=int, default=16,
                    help='Maximum frequency per torus angle; 16 gives 1089 features')
    ap.add_argument('--trunk-coordinates', choices=['absolute', 'patch-local'],
                    default='patch-local',
                    help='Patch-local: center, wrap and scale each torus angle before Fourier features')
    ap.add_argument('--init-checkpoint', type=Path,
                    help='Load best_shared_cnn_patch.pt and start a fresh optimizer')
    ap.add_argument('--epochs', type=int, default=200,
                    help='Maximum epochs for this run (additional epochs with --init-checkpoint)')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=35)
    ap.add_argument('--seed', type=int, default=20261106)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--dtype', choices=['float32', 'float64'], default='float32')
    ap.add_argument('--output-dir', default='shared_cnn_patch_results')
    ap.add_argument('--show', action='store_true')
    args = ap.parse_args()
    if args.init_checkpoint: ap.error("Use fresh training for controlled channel comparison")
    if min(args.train, args.val, args.test, args.epochs, args.channels, args.batch_size, args.patience) < 1:
        ap.error('All sample counts, epochs, channels, batch size and patience must be positive')
    if not (0 < args.min_relative_energy < 1):
        ap.error('--min-relative-energy must be between 0 and 1')
    if args.fourier_modes < 0:
        ap.error('--fourier-modes must be nonnegative')
    if args.lr <= 0:
        ap.error('Learning rate must be positive')
    try:
        train_ids = [int(s.strip()) - 1 for s in args.train_patches.split(',')]
    except ValueError:
        ap.error('--train-patches must be comma-separated integers')
    if not train_ids or len(set(train_ids)) != len(train_ids) or any(i not in range(4) for i in train_ids):
        ap.error('--train-patches must be distinct integers from 1 to 4')
    holdout = [i for i in range(4) if i not in train_ids]
    if args.init_checkpoint and args.init_checkpoint.resolve().parent == Path(args.output_dir).resolve():
        ap.error('--output-dir must differ from the input checkpoint directory')
    return args, train_ids, holdout


def load_problem(args):
    A = sp.load_npz(args.matrix).tocsr().astype(np.float64)
    X = np.load(args.coords)
    P = sp.load_npz(args.prolongation).tocsr().astype(np.float64)
    if P.shape != (4096, 1024):
        raise ValueError(f'Expected P=(4096,1024), got {P.shape}')
    n = A.shape[0]
    if A.shape != (4096, 4096) or X.shape != (4096, 3):
        raise ValueError(f'Expected A=(4096,4096), X=(4096,3); got {A.shape}, {X.shape}')
    asymmetry = A - A.T
    if asymmetry.nnz and np.max(np.abs(asymmetry.data)) > 1e-8:
        raise ValueError('A is not symmetric')
    if np.any(A.diagonal() <= 0):
        raise ValueError('A has nonpositive diagonal entries')
    parts, aligned, radius = load_verified_config(args.verified_config, args.matrix, args.coords, n)
    print('Verified configuration loaded and file SHA-256 fingerprints matched.')
    return A, P, X, parts, aligned, radius


def normalize_patch_angle(angle):
    center = np.angle(np.mean(np.exp(1j * angle)))
    offset = np.angle(np.exp(1j * (angle - center)))
    half_span = np.max(np.abs(offset))
    if not np.isfinite(half_span) or half_span <= 0:
        raise ValueError('Cannot normalize a degenerate patch angle')
    # Use the same reference angular scale in every patch, with no endpoint aliasing.
    return (np.pi / 2) * offset / half_span


def build_patch_trunks(xi, eta, aligned, fourier_modes, coordinate_mode='absolute'):
    if coordinate_mode not in ('absolute', 'patch-local'):
        raise ValueError(f'Unknown trunk coordinate mode: {coordinate_mode}')
    trunks = []
    local_grids = []
    for ids in aligned:
        # The CNN assumes the verified order is eta rows and xi columns.
        xi_grid = xi[ids].reshape(32, 32)
        eta_grid = eta[ids].reshape(32, 32)
        xi_difference = np.angle(np.exp(1j * (xi_grid - xi_grid[:1, :])))
        eta_difference = np.angle(np.exp(1j * (eta_grid - eta_grid[:, :1])))
        if max(np.max(np.abs(xi_difference)), np.max(np.abs(eta_difference))) > 2e-6:
            raise ValueError('Verified patch is not a tensor grid in eta-row, xi-column order')
        patch_xi, patch_eta = xi[ids], eta[ids]
        if coordinate_mode == 'patch-local':
            patch_xi = normalize_patch_angle(patch_xi)
            patch_eta = normalize_patch_angle(patch_eta)
            xi_axis = patch_xi.reshape(32, 32)[0]
            eta_axis = patch_eta.reshape(32, 32)[:, 0]
            if np.any(np.diff(xi_axis) <= 0) or np.any(np.diff(eta_axis) <= 0):
                raise ValueError('Patch-local coordinates require increasing eta rows and xi columns')
            local_grids.append(np.column_stack((patch_xi, patch_eta)))
        trunks.append(patch_fourier_features(patch_xi, patch_eta, fourier_modes))

    if local_grids:
        print('Patch-local alignment: maximum same-slot angular differences (radians)')
        for left, right in ((0, 2), (0, 3), (1, 2), (1, 3)):
            gap = np.max(np.abs(local_grids[left] - local_grids[right]))
            print(f'  Patch {left + 1} vs {right + 1}: {gap:.6g}')
    return np.stack(trunks)


def prepare_datasets(args, A, projector, xi, eta):
    n = A.shape[0]
    core = None
    if args.distribution == 'original':
        sys.path.insert(0, str(Path(args.core_dir).resolve()))
        import stage2_core as core
    cfg = core.DEFAULT_CONFIG.copy() if core is not None else {}
    cfg.update(dtype=args.dtype, seed=args.seed, train_samples=args.train,
               val_samples=args.val, test_samples=args.test, batch_size=args.batch_size)
    normalization = 'energy' if args.normalization == 'energy' else 'none'
    raw_sets = [make_data(core, count, role, cfg, A, n, xi, eta, args.distribution, args.seed)
                for role, count in enumerate((args.train, args.val, args.test))]
    sets = [project_dataset(A, projector, E, normalization, args.min_relative_energy)
            for _, E in raw_sets]
    return sets, cfg


def load_initial_weights(args, model, aligned, train_ids, scale):
    """Verify the saved CNN and experiment settings before loading its weights."""
    checkpoint = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
    saved = checkpoint['config']
    expected = {
        'channels': args.channels,
        'trunk_fourier_modes': args.fourier_modes,
        'trunk_coordinates': args.trunk_coordinates,
        'output_scaling': 'training_residual_rms',
        'dtype': args.dtype,
        'seed': args.seed,
        'train_samples': args.train,
        'val_samples': args.val,
        'test_samples': args.test,
        'batch_size': args.batch_size,
    }
    saved = {'trunk_coordinates': 'absolute', **saved}
    for key, value in expected.items():
        if saved.get(key) != value:
            raise ValueError(f'Checkpoint {key} is {saved.get(key)!r}; this run requests {value!r}')
    if checkpoint['trained_patch_ids'] != train_ids:
        raise ValueError('Training patches or their order differ from the checkpoint')
    if checkpoint['normalization'] != args.normalization:
        raise ValueError('Normalization differs from the checkpoint')
    if not np.array_equal(checkpoint['patch_indices'].numpy(), aligned):
        raise ValueError('Patch DoF order differs from the checkpoint')
    for key, path in (('matrix', args.matrix), ('coords', args.coords),
                      ('prolongation', args.prolongation)):
        if checkpoint[f'{key}_sha256'] != sha256_file(path):
            raise ValueError(f'{key} differs from the checkpoint input')
    summary_path = args.init_checkpoint.with_name('summary.json')
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if summary.get('distribution', args.distribution) != args.distribution:
            raise ValueError('Sample distribution differs from the previous run')
    if not np.isclose(checkpoint['residual_scale'], scale, rtol=1e-6, atol=0):
        raise ValueError('Training residual RMS differs from the checkpoint')
    model.load_state_dict(checkpoint['state'])
    print('Loaded initial weights from:', args.init_checkpoint)
    print('Starting fresh Adam optimizer and learning-rate scheduler.')


def validation_loss(model, batch_loss, loader, device):
    model.eval()
    with torch.no_grad():
        total = 0.0
        for residual, error in loader:
            loss = batch_loss(residual.to(device), error.to(device))
            total += float(loss.cpu()) * len(residual)
    return total / len(loader.dataset)


def fit_model(args, model, batch_loss, train_dl, val_dl, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=12)
    best = float('inf')
    best_state = None
    stale = 0
    history = []
    if args.init_checkpoint:
        best = validation_loss(model, batch_loss, val_dl, device)
        if not np.isfinite(best):
            raise RuntimeError('Initial checkpoint validation loss is nonfinite')
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append([0, float('nan'), best, args.lr])
        scheduler.step(best)
        print(f'Initial checkpoint validation loss: {best:.6f}', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for r, e in train_dl:
            r, e = r.to(device), e.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(r, e)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            running += float(loss.detach().cpu()) * len(r)
        train_loss = running / len(train_dl.dataset)
        val_loss = validation_loss(model, batch_loss, val_dl, device)
        if not np.isfinite(val_loss):
            raise RuntimeError('Nonfinite validation loss')
        scheduler.step(val_loss)
        history.append([epoch, train_loss, val_loss, optimizer.param_groups[0]['lr']])
        if val_loss < best:
            best = val_loss
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f'epoch {epoch:4d} | train {train_loss:.6f} | val {val_loss:.6f} | best {best:.6f}', flush=True)
        if stale >= args.patience:
            print('Early stopping at epoch', epoch)
            break
    model.load_state_dict(best_state)
    model.eval()
    return best_state, best, history


def save_checkpoint(out, args, cfg, parts, aligned, scale, train_ids, holdout,
                    best_state, best, history):
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'state': best_state, 'config': cfg, 'patch_indices': torch.as_tensor(aligned),
                'original_patch_indices': torch.as_tensor(parts), 'residual_scale': scale,
                'trunk_kind': 'analytic_fourier_on_patch_torus_angles',
                'trunk_coordinates': args.trunk_coordinates, 'trained_patch_ids': train_ids,
                'heldout_patch_ids': holdout, 'best_validation_loss': best,
                'alignment': 'audited canonical local slot order',
                'verified_config_path': str(Path(args.verified_config).resolve()),
                'matrix_sha256': sha256_file(args.matrix),
                'coords_sha256': sha256_file(args.coords),
                'prolongation_sha256': sha256_file(args.prolongation),
                'normalization': args.normalization, 'loss': 'global projected fine A-energy'},
               out / 'best_shared_cnn_patch.pt')
    np.save(out / 'aligned_patch_indices.npy', aligned)
    np.savetxt(out / 'training_history.csv', history, delimiter=',',
               header='epoch,train_loss,val_loss,lr', comments='')


def evaluate_model(args, model, A, projector, aligned, trunks, holdout, test_data,
                   dtype, device, metrics):
    Rte, Ete = test_data
    # Evaluate every patch on EXACTLY the same held-out global error samples.
    def predict_local(i, residual):
        pred = []
        with torch.no_grad():
            for s in range(0, len(residual), args.batch_size):
                r = torch.as_tensor(residual[s:s + args.batch_size, aligned[i]], dtype=dtype, device=device)
                pred.append(model(r, trunks[i], metrics[i]).cpu().numpy())
        return np.concatenate(pred, axis=0)

    base_energy = energy(A, Ete)

    def ratio_for_update(ids, local_delta):
        D = np.zeros_like(Ete)
        D[:, ids] = local_delta
        return np.sqrt(np.maximum(projector.fine_energy(A, Ete - D), 0) / base_energy)

    def global_ratio(D):
        return np.sqrt(np.maximum(energy(A, Ete - D), 0) / base_energy)

    result = {}
    learned_global = np.zeros_like(Ete)
    diag = A.diagonal()
    for i in range(4):
        ids = aligned[i]
        learned = predict_local(i, Rte)
        learned_global[:, ids] = learned
        jacobi = (2 / 3) * Rte[:, ids] / diag[ids]
        result[f'P{i+1}_shared'] = ratio_for_update(ids, learned)
        result[f'P{i+1}_jacobi'] = ratio_for_update(ids, jacobi)
        print(f'Patch {i+1}: shared mean {result[f"P{i+1}_shared"].mean():.6f}, '
              f'Jacobi mean {result[f"P{i+1}_jacobi"].mean():.6f}'
              + (' [UNSEEN]' if i in holdout else ' [TRAINED]')
              + f' | same shared checkpoint, patch {i+1} residual and trunk')

    # Joint correction of all patches: full-domain smoother, single shared model.
    result['all4_shared'] = np.sqrt(
        np.maximum(projector.fine_energy(A, Ete - learned_global), 0) / base_energy
    )
    result['all4_shared_global'] = global_ratio(learned_global)
    J = (2 / 3) * Rte / diag[None, :]
    result['all4_jacobi'] = np.sqrt(np.maximum(projector.fine_energy(A, Ete - J), 0) / base_energy)
    result['all4_jacobi_global'] = global_ratio(J)
    return result


def write_evaluation(out, args, result, train_ids, holdout, datasets, scale, best, history):
    summary = {k: summarize(v) for k, v in result.items()}
    partition_source = str(Path(args.verified_config).resolve())
    (Rtr, _), (Rva, _), (Rte, _) = datasets
    metadata = {'train_patches_1based': [i+1 for i in train_ids],
                'holdout_patches_1based': [i+1 for i in holdout],
                'partition_source': partition_source, 'alignment': 'audited canonical local slot order',
                'trunk': f'analytic Fourier on {args.trunk_coordinates} torus angles',
                'trunk_coordinates': args.trunk_coordinates, 'distribution': args.distribution,
                'loss': 'global projected fine A-energy ratio, simultaneous trained-patch updates',
                'normalization': args.normalization,
                'prolongation_sha256': sha256_file(args.prolongation),
                'projected_samples_retained': {'train': len(Rtr), 'val': len(Rva), 'test': len(Rte)},
                'residual_scale': scale, 'best_val_loss': best,
                'samples': {'train': args.train, 'val': args.val, 'test': args.test},
                'results': summary}
    (out / 'summary.json').write_text(json.dumps(metadata, indent=2))
    with (out / 'test_samples.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample', *result.keys()])
        for k in range(len(Rte)):
            writer.writerow([k, *(float(v[k]) for v in result.values())])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(4)
    means_model = [summary[f'P{i+1}_shared']['mean'] for i in range(4)]
    means_jacobi = [summary[f'P{i+1}_jacobi']['mean'] for i in range(4)]
    axes[0].bar(x - .18, means_model, .36, label='Shared CNN branch + Fourier trunk')
    axes[0].bar(x + .18, means_jacobi, .36, label='Damped Jacobi')
    axes[0].set_xticks(x, [f'P{i+1}' + (' (held out)' if i in holdout else '') for i in range(4)])
    axes[0].axhline(1, color='gray', linestyle='--', linewidth=1)
    axes[0].set_ylabel('Fine-space A-energy norm ratio (lower is better)')
    axes[0].set_title('Single-patch updates, same global test samples')
    axes[0].legend()
    axes[1].plot([h[0] for h in history], [h[1] for h in history], label='Training')
    axes[1].plot([h[0] for h in history], [h[2] for h in history], label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Projected fine squared A-energy ratio')
    axes[1].set_title('Shared-model training (held-out patch excluded)')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / 'comparison.png', dpi=180)
    fig.savefig(out / 'comparison.pdf')
    if args.show:
        plt.show()
    else:
        plt.close(fig)
    print(json.dumps(summary, indent=2))
    print('Saved to:', out.resolve())
    print('NOTE: projected fine-energy ratios and global ratios reported; no V-cycle timings.')


def metric_planes(eta, aligned, dtype, device):
    g2 = 2.0 + np.cos(eta[aligned])
    g1 = 1.0 / g2
    return torch.as_tensor(np.stack((3*g1-2, g2-2), axis=1).reshape(-1,2,32,32), dtype=dtype, device=device)


def main():
    args, train_ids, holdout = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device_name = args.device
    if device_name == 'auto':
        device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_name)
    dtype = getattr(torch, args.dtype)

    A, P, X, parts, aligned, radius = load_problem(args)
    projector = CoarseProjector(A, P)
    xi = np.arctan2(X[:, 2], X[:, 0])
    eta = np.arctan2(X[:, 1], np.hypot(X[:, 0], X[:, 2]) - radius)
    if not np.isclose(radius, 2.0) or not np.allclose(np.hypot(np.hypot(X[:,0],X[:,2])-radius,X[:,1]),1.0,atol=1e-8):
        raise ValueError('Metric normalization requires R=2, minor radius=1')
    metrics = metric_planes(eta, aligned, dtype, device)
    trunks = torch.as_tensor(
        build_patch_trunks(xi, eta, aligned, args.fourier_modes, args.trunk_coordinates),
        dtype=dtype, device=device,
    )
    print('Trunk coordinate mode:', args.trunk_coordinates)
    patch_indices = torch.as_tensor(aligned, dtype=torch.long, device=device)
    print('Patch trunk shape:', tuple(trunks.shape), '(patches, nodes, Fourier features)')
    print('Train patches:', [i + 1 for i in train_ids], '| held out:', [i + 1 for i in holdout])
    print('Device:', device, '| CNN residual input: 1024 entries per patch')

    datasets, cfg = prepare_datasets(args, A, projector, xi, eta)
    train_data, val_data, test_data = datasets
    print('Train / val / test retained:', *(len(residual) for residual, _ in datasets))
    training_residual = train_data[0]
    training_entries = np.concatenate([training_residual[:, aligned[i]].ravel() for i in train_ids])
    scale = float(np.sqrt(np.mean(training_entries ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid training residual scale')
    print('Shared residual scale:', scale)
    model = CNNPatchSmoother(trunks.shape[-1], args.channels, scale, args.input_channels).to(device=device, dtype=dtype)
    cfg.update(input_channels=args.input_channels, metric_normalization='3*g1-2,g2-2', zero_residual_centering=True, branch_kind='cnn', channels=args.channels, trunk_fourier_modes=args.fourier_modes,
               output_scaling='training_residual_rms', trunk_coordinates=args.trunk_coordinates)

    if args.init_checkpoint:
        load_initial_weights(args, model, aligned, train_ids, scale)
        cfg['initialized_from'] = str(args.init_checkpoint.resolve())
    fine_energy = TorchFineEnergy(A, projector, dtype, device)

    def batch_loss(residual, error):
        correction = assemble_patch_correction(model, residual, patch_indices, trunks, train_ids, metrics)
        return projected_fine_energy_loss(fine_energy, error, residual, correction)

    torch.manual_seed(args.seed + 71)
    train_loader = make_loader(train_data, args.batch_size, dtype, shuffle=True)
    val_loader = make_loader(val_data, args.batch_size, dtype, shuffle=False)
    best_state, best, history = fit_model(args, model, batch_loss, train_loader, val_loader, device)

    out = Path(args.output_dir)
    save_checkpoint(out, args, cfg, parts, aligned, scale, train_ids, holdout, best_state, best, history)
    result = evaluate_model(args, model, A, projector, aligned, trunks, holdout, test_data, dtype, device, metrics)
    write_evaluation(out, args, result, train_ids, holdout, datasets, scale, best, history)


if __name__ == '__main__':
    main()
