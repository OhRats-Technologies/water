"""Error feedback between the 128-column blocks of a weight matrix.

A layer turns the weight error `e` of one output into the loss `e H e'`, where `H` is the second moment of its inputs.
Inputs are correlated, so `H` is far from diagonal. Written as `H = M D M'` with `M` unit upper block triangular,

    e H e' = sum over blocks k of  r_k D_k r_k',   r_k = e_k + sum over j < k of e_j M_jk.

Coding block k with the target `x_k + sum_j e_j M_jk` instead of `x_k` makes its coding error equal to `r_k`: what the
earlier blocks got wrong no longer adds to the loss, it moves the next targets. The stored format does not change.
"""

from __future__ import annotations

from typing import Callable, Tuple

import torch

BLOCK = 128  # columns of a tile, whose lanes the encoder codes together


@torch.no_grad()
def block_factor(second_moment: torch.Tensor, ridge: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(M, D)` of `H + ridge * mean(diag H) * I`, with `D` as its diagonal blocks `(n / 128, 128, 128)`."""
    n = second_moment.shape[0]
    h = second_moment.double()
    h = h + torch.eye(n, dtype=h.dtype, device=h.device) * (ridge * h.diagonal().mean())
    # The Cholesky factor of the matrix in reverse order is, reversed back, an upper factor: H = U U'.
    upper = torch.linalg.cholesky(h.flip(0, 1)).flip(0, 1)
    blocks = n // BLOCK
    pivots = torch.stack([upper[k * BLOCK : (k + 1) * BLOCK, k * BLOCK : (k + 1) * BLOCK] for k in range(blocks)])
    mix = torch.empty_like(upper)
    for k in range(blocks):
        cols = slice(k * BLOCK, (k + 1) * BLOCK)
        mix[:, cols] = torch.linalg.solve_triangular(pivots[k], upper[:, cols], upper=True, left=False)
    return mix.float(), (pivots @ pivots.transpose(1, 2)).float()


@torch.no_grad()
def encode_blocks(x: torch.Tensor, mix: torch.Tensor, encode: Callable[[torch.Tensor, int], torch.Tensor]) -> torch.Tensor:
    """Code `x` (rows, n) block by block. `encode(target, k)` stores block k and returns what it decodes to."""
    decoded, error = torch.empty_like(x), torch.zeros_like(x)
    for k in range(x.shape[1] // BLOCK):
        cols, before = slice(k * BLOCK, (k + 1) * BLOCK), k * BLOCK
        target = x[:, cols] + error[:, :before] @ mix[:before, cols]
        decoded[:, cols] = encode(target, k)
        error[:, cols] = x[:, cols] - decoded[:, cols]
    return decoded


@torch.no_grad()
def lane_pair_order(n_cols: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Column permutation grouping each 128-col tile into its 4 independent 32-col MMA warp lanes,
    ordered by exact Viterbi step `s_pair = 0..15`. Returns `(perm, inv_perm)`."""
    assert n_cols % BLOCK == 0, f"Expected multiple of {BLOCK}, got {n_cols}"
    col_order = []
    for blk in range(n_cols // BLOCK):
        for tid_g in range(4):
            for sub in range(8):
                for off in (tid_g, tid_g + 4):
                    pair = blk * 64 + sub * 8 + off
                    col_order.extend([2 * pair, 2 * pair + 1])
    perm = torch.tensor(col_order, dtype=torch.long, device=device)
    return perm, torch.argsort(perm)


@torch.no_grad()
def pair_factor(second_moment: torch.Tensor, ridge: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """2x2 block upper-triangular factor `(M, D)` of `H + ridge * mean(diag H) * I`.

    `M` has shape `(n, n)` with `I_2` on the 2x2 diagonal blocks; `D` has shape `(n // 2, 2, 2)`.
    """
    n = second_moment.shape[0]
    assert n % 2 == 0
    h = second_moment.double().clone()
    h.diagonal().add_(ridge * h.diagonal().mean())
    upper = torch.linalg.cholesky(h.flip(0, 1)).flip(0, 1)
    del h
    nb = n // 2
    idx = torch.arange(nb, device=upper.device)
    a = upper[2 * idx, 2 * idx]
    b = upper[2 * idx, 2 * idx + 1]
    c = upper[2 * idx + 1, 2 * idx + 1]
    # Exact 2x2 pivot products P P^T where P = [[a, b], [0, c]]:
    d00 = a * a + b * b
    d01 = b * c
    d11 = c * c
    D = torch.stack([torch.stack([d00, d01], dim=-1), torch.stack([d01, d11], dim=-1)], dim=-2).float()
    # Solve X @ P = upper in-place across all nb 2-column blocks (zero Python loop, zero extra 3.2 GB buffer):
    upper[:, 0::2].div_(a[None, :])
    upper[:, 1::2].sub_(upper[:, 0::2] * b[None, :]).div_(c[None, :])
    mix = upper.float()
    del upper
    return mix, D


@torch.no_grad()
def best_row_scale(x: torch.Tensor, decoded: torch.Tensor, second_moment: torch.Tensor) -> torch.Tensor:
    """Factor of each decoded row that makes its loss smallest."""
    seen = decoded @ second_moment
    return (seen * x).sum(1) / (seen * decoded).sum(1).clamp_min(torch.finfo(torch.float32).tiny)
