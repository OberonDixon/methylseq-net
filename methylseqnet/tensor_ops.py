import torch
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np

FEATURE_MODULATION_OPS = {
    'multiply': lambda features, modulator: torch.mul(features, modulator),
    'add': lambda features, modulator: torch.add(features, modulator), 
    'keep_modulator': lambda features, modulator: modulator,
    'keep_features': lambda features, modulator: features,
    'film': lambda features, modulator: (
        modulator[:, :features.shape[1],:] * features + modulator[:, features.shape[1]:,:]
    ),
}

def gather_across_ranks(obj) -> list:
    """
    Gather `obj` from every DDP rank via all_gather_object, returning a list with one entry per rank (or a
    single-element list containing just `obj` when not running distributed). Used to pool per-rank epoch state
    (such as the running sums of a metric) so the statistic is computed once over the combined data of all ranks,
    rather than averaging each rank's own result, which is not the same statistic when ranks see unequal amounts
    of data. This is a collective: every rank must call it the same number of times, in the same order.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, obj)
    return gathered

def gather_to_rank0(data, world_size=None, rank=None):
    """
    Gather data from all ranks to rank 0.
    
    Args:
        data: torch.Tensor, np.ndarray, list, or other object to gather
        world_size: Number of processes (auto-detected if None)
        rank: Current process rank (auto-detected if None)
    
    Returns:
        Gathered data on rank 0, None on other ranks
    """
    if world_size is None:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
    if rank is None:
        rank = dist.get_rank() if dist.is_initialized() else 0
    
    if world_size == 1:
        return data
    
    if isinstance(data, torch.Tensor):
        if rank == 0:
            gathered = [torch.zeros_like(data) for _ in range(world_size)]
            dist.gather(data, gathered, dst=0)
            return torch.cat(gathered, dim=0)
        else:
            dist.gather(data, dst=0)
            return None
    else:
        # For non-tensors (strings, lists, numpy arrays, etc.)
        if rank == 0:
            gathered = [None] * world_size
            dist.gather_object(data, gathered, dst=0)
            if isinstance(data, np.ndarray):
                return np.concatenate(gathered)
            elif isinstance(data, list):
                return [item for sublist in gathered for item in sublist]
            else:
                return gathered
        else:
            dist.gather_object(data, dst=0)
            return None

def interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor, dim: int=-1, extrapolate: str='constant') -> torch.Tensor:
    """One-dimensional linear interpolation between monotonically increasing sample
    points, with extrapolation beyond sample points.

    Adapted from https://github.com/pytorch/pytorch/issues/50334 by GitHub user https://github.com/MoritzLange. No licensing provided.
    
    Returns the one-dimensional piecewise linear interpolant to a function with
    given discrete data points :math:`(xp, fp)`, evaluated at :math:`x`.

    Args:
        x: The :math:`x`-coordinates at which to evaluate the interpolated
            values.
        xp: The :math:`x`-coordinates of the data points, must be increasing.
        fp: The :math:`y`-coordinates of the data points, same shape as `xp`.
        dim: Dimension across which to interpolate.
        extrapolate: How to handle values outside the range of `xp`. Options are:
            - 'linear': Extrapolate linearly beyond range of xp values.
            - 'constant': Use the boundary value of `fp` for `x` values outside `xp`.

    Returns:
        The interpolated values, same size as `x`.
    """
    # Gracefully handle empty input tensor
    if x.numel() == 0 or xp.numel() == 0 or fp.numel() == 0:
        return torch.zeros_like(x)
    elif xp.shape[-1] == 1:
        return fp[..., 0].expand_as(x)
    # Move the interpolation dimension to the last axis
    x = x.movedim(dim, -1)
    xp = xp.movedim(dim, -1)
    fp = fp.movedim(dim, -1)
    
    m = torch.diff(fp) / torch.diff(xp) # slope
    b = fp[..., :-1] - m * xp[..., :-1] # offset
    indices = torch.searchsorted(xp, x, right=False)
    
    if extrapolate == 'constant':
        # Pad m and b to get constant values outside of xp range
        m = torch.cat([torch.zeros_like(m)[..., :1], m, torch.zeros_like(m)[..., :1]], dim=-1)
        b = torch.cat([fp[..., :1], b, fp[..., -1:]], dim=-1)
    else: # extrapolate == 'linear'
        indices = torch.clamp(indices - 1, 0, m.shape[-1] - 1)
    
    values = m.gather(-1, indices) * x + b.gather(-1, indices)
    
    return values.movedim(-1, dim)

def interpolate_stranded_methylation(x: torch.Tensor) -> torch.Tensor:
    """
    Linearly interpolate methylation values across CpG sites on both strands,
    using only valid C or G sites (with CpG context) as anchors.
    
    x: [B, C, L] tensor with:
        - channel 1: C one-hot
        - channel 2: G one-hot
        - channel 4: forward strand methylation
        - channel 5: reverse strand methylation
        - channel 6: CpG site indicator

    Returns:
        x: same shape, with channels 4 and 5 replaced by interpolated values
    """
    B, C, L = x.shape
    all_idx = torch.arange(L, device=x.device).expand(B, L)

    # Build masks for valid C and G sites
    is_valid_c = (x[:, 1, :] > 0) & (x[:, 6, :] > 0)
    is_valid_g = (x[:, 2, :] > 0) & (x[:, 6, :] > 0)

    # Get counts per batch to pad correctly
    max_c = is_valid_c.sum(dim=1).max().item()
    max_g = is_valid_g.sum(dim=1).max().item()

    # Initialize padded xp/fp for both strands
    xp_c = torch.full((B, max_c), -1.0, device=x.device)
    fp_c = torch.zeros((B, max_c), device=x.device)

    xp_g = torch.full((B, max_g), -1.0, device=x.device)
    fp_g = torch.zeros((B, max_g), device=x.device)

    for b in range(B):
        idx_c = is_valid_c[b].nonzero(as_tuple=True)[0]
        idx_g = is_valid_g[b].nonzero(as_tuple=True)[0]

        xp_c[b, :len(idx_c)] = idx_c.float()
        fp_c[b, :len(idx_c)] = x[b, 4, idx_c]

        xp_g[b, :len(idx_g)] = idx_g.float()
        fp_g[b, :len(idx_g)] = x[b, 5, idx_g]

    # Interpolate both strands
    output_two_strands = torch.zeros((B,2,L))
    output_two_strands[:, 0, :] = interp(all_idx.float(), xp_c, fp_c, dim=-1, extrapolate='constant')
    output_two_strands[:, 1, :] = interp(all_idx.float(), xp_g, fp_g, dim=-1, extrapolate='constant')

    return output_two_strands

def interpolate_collapsed_methylation(x: torch.Tensor) -> torch.Tensor:
    """
    Collapse stranded methylation (channels 4 & 5) into a single signal.
    Sum both strands at CpG positions (channel 6 > 0), and interpolate across sequence.

    Args:
        x: Tensor of shape [B, C, L], where:
            - Channel 4: forward methylation
            - Channel 5: reverse methylation
            - Channel 6: CpG mask

    Returns:
        Tensor of shape [B, 1, L] with interpolated, combined methylation
    """
    B, C, L = x.shape
    all_idx = torch.arange(L, device=x.device).expand(B, L)

    methyl_mask = x[:, 6, :] > 0
    methyl_sum = (x[:, 4, :] + x[:, 5, :]) * methyl_mask

    max_points = methyl_mask.sum(dim=1).max().item()
    xp = torch.full((B, max_points), -1.0, device=x.device)
    fp = torch.zeros((B, max_points), device=x.device)

    for b in range(B):
        idx = methyl_mask[b].nonzero(as_tuple=True)[0]
        xp[b, :len(idx)] = idx.float()
        fp[b, :len(idx)] = methyl_sum[b, idx]

    interpolated = interp(all_idx.float(), xp, fp, dim=-1, extrapolate='constant')

    output_one_strand = torch.zeros((B,1,L), device=x.device)
    output_one_strand[:, 0, :] = interpolated

    return output_one_strand

def interpolate_methyl_with_mask(methyl_sum: torch.Tensor, methyl_mask: torch.Tensor) -> torch.Tensor:
    if methyl_sum.shape != methyl_mask.shape:
        raise ValueError("methyl_sum and methyl_mask must have the same shape")
    elif methyl_sum.ndim > 2 or methyl_sum.ndim == 0:
        raise ValueError("methyl_sum and methyl_mask must be 1D or 2D tensors")
    elif methyl_sum.ndim == 1:
        methyl_sum = methyl_sum.unsqueeze(0)  # Ensure shape is [B, L]
        methyl_mask = methyl_mask.unsqueeze(0)  # Ensure shape is [B, L]
    B, L = methyl_sum.shape
    all_idx = torch.arange(L, device=methyl_sum.device).expand(B, L)

    max_points = int(methyl_mask.sum(dim=1).max().item())
    xp = torch.full((B, max_points), -1.0, device=methyl_sum.device)
    fp = torch.zeros((B, max_points), device=methyl_sum.device)

    for b in range(B):
        idx = methyl_mask[b].nonzero(as_tuple=True)[0]
        xp[b, :len(idx)] = idx.float()
        fp[b, :len(idx)] = methyl_sum[b, idx]

    interpolated = interp(all_idx.float(), xp, fp, dim=-1, extrapolate='constant')
    return interpolated

def tensor_rolling_average(input: torch.Tensor, window_size: int) -> torch.Tensor:
    kernel = torch.ones(1, 1, window_size, device=input.device)
    padded = F.pad(input.unsqueeze(1), (window_size//2, window_size//2), mode='constant', value=0)
    density = F.conv1d(padded.float(), kernel) / window_size
    return density.squeeze(1)

def mask_normalized_rolling_average(input: torch.Tensor, mask: torch.Tensor, window_size: int) -> torch.Tensor:
    padding = (window_size - 1) // 2
    kernel = torch.ones(1, 1, window_size, device=input.device)  # Create a kernel with ones
    smoothed = F.conv1d(input.unsqueeze(1), kernel, padding=padding).squeeze(1)  # Apply convolution
    mask_sum = F.conv1d(mask.unsqueeze(1).float(), kernel, padding=padding).squeeze(1)
    smoothed = torch.nan_to_num((smoothed / mask_sum),nan=1,posinf=1)
    return smoothed
    
def cpg_density(sequence: torch.Tensor, bin_size: int) -> torch.Tensor:
    """
    CpG density per bin: the fraction of the positions of each bin that start a CpG dinucleotide.

    Args:
        sequence: one-hot DNA of shape (N, 4, L), with the channels in the order A, C, G, T. A CpG is a C
            followed by a G.
        bin_size: positions per bin. Positions after the last full bin are dropped.

    Returns:
        (N, L // bin_size) densities between 0 and 1.
    """
    cpgs = (sequence[:, 1, :-1].bool() & sequence[:, 2, 1:].bool()).float()
    cpgs = F.pad(cpgs, (0, 1), value=0)
    num_bins = sequence.shape[2] // bin_size
    cpgs_binned = cpgs[:, :num_bins * bin_size].reshape(cpgs.shape[0], num_bins, bin_size)
    return cpgs_binned.sum(dim=2) / bin_size
