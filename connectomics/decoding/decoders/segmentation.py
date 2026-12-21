"""
Segmentation decoding functions for mitochondria and other organelles.

Post-processing functions for mitochondria instance segmentation model outputs
as described in "MitoEM Dataset: Large-scale 3D Mitochondria Instance Segmentation
from EM Images" (MICCAI 2020, https://donglaiw.github.io/page/mitoEM/index.html).

Functions:
    - decode_instance_binary_contour_distance: Binary + contour + distance → instances via watershed
    - decode_distance_watershed: SDT → instances via watershed with recomputed EDT
    - decode_affinity_cc: Affinity predictions → instances via fast connected
      components (Numba-accelerated)
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Optional

import cc3d
import fastremap
import mahotas
import numpy as np
from skimage.segmentation import watershed

from connectomics.data.processing.edt import edt_semantic as seg_to_semantic_edt

from ..utils import cast2dtype
from .segmentation_kernels import (
    CUPY_AVAILABLE,
    NUMBA_AVAILABLE,
    connected_components_affinity_graph,
)
from .segmentation_kernels import compute_edt as _compute_edt
from .segmentation_kernels import (
    connected_components_affinity_3d_cupy as _connected_components_affinity_3d_cupy,
)
from .segmentation_kernels import (
    connected_components_affinity_3d_numba as _connected_components_affinity_3d_numba,
)
from .segmentation_kernels import (
    connected_components_affinity_3d_numba_parallel as _cc_affinity_3d_numba_parallel,
)

__all__ = [
    "decode_instance_binary_contour_distance",
    "decode_affinity_cc",
    "decode_distance_watershed",
]


def _reduce_selected_channels(
    predictions: np.ndarray,
    channels: Sequence[int],
    *,
    reduction: str,
    context: str,
) -> np.ndarray:
    channel_list = [int(ch) for ch in channels]
    if len(channel_list) == 1:
        return predictions[channel_list[0]]
    selected = predictions[channel_list]

    reduction_name = reduction.lower()
    if reduction_name == "mean":
        return selected.mean(axis=0)
    if reduction_name == "min":
        return selected.min(axis=0)
    if reduction_name == "max":
        return selected.max(axis=0)
    raise ValueError(
        f"{context} reduction must be one of ['mean', 'min', 'max'], got {reduction!r}."
    )


def decode_instance_binary_contour_distance(
    predictions: np.ndarray,
    mode: str = "watershed",  # "watershed" or "cc"
    binary_channels: Optional[Sequence[int]] = (0,),
    contour_channels: Optional[Sequence[int]] = (1,),
    distance_channels: Optional[Sequence[int]] = (2,),
    binary_channel_reduction: str = "mean",
    binary_threshold: tuple[float, float] = (0.9, 0.85),
    contour_threshold: Optional[tuple[float, float]] = (0.8, 1.1),
    distance_threshold: tuple[float, float] = (0.5, 0),
    precomputed_seed: Optional[np.ndarray] = None,
    min_seed_size: int = 32,
    min_instance_size: int = 0,
    return_seed: bool = False,
    **kwargs,
):
    r"""Convert binary foreground probability maps, instance contours and signed distance
    transform to instance masks via watershed or connected components.

    This unified function supports both watershed and connected components approaches for
    instance segmentation from multi-channel predictions (binary, contour, distance).

    Note:
        When using watershed mode, this function uses `mahotas.cwatershed` which converts
        the input into ``np.float64`` data type for processing. Please ensure enough memory
        is allocated when handling large arrays.

    Args:
        predictions (numpy.ndarray): Multi-channel prediction map of shape :math:`(C, Z, Y, X)`.
            Typically contains binary foreground, instance contours, and signed distance transform.
        mode (str): Decoding algorithm to use. Options:
            - 'watershed': Use watershed segmentation with distance transform (more accurate)
            - 'cc': Use connected components (faster, simpler)
            Default: 'watershed'
        binary_channels (list of int, optional): Channel indices for binary foreground mask.
            If multiple channels provided, they are reduced by ``binary_channel_reduction``.
            Default: [0]
        contour_channels (list of int, optional): Channel indices for instance contours.
            If multiple channels provided, they are averaged. Set to None to disable contour
            constraints (for BANIS-style binary+distance only). Default: [1]
        distance_channels (list of int, optional): Channel indices for signed distance transform.
            If multiple channels provided, they are averaged. Default: [2]
        binary_channel_reduction (str): Reduction for multiple binary channels. Options are
            "mean", "min", and "max". Default: "mean".
        binary_threshold (tuple): Tuple of two floats (seed_threshold,
            foreground_threshold) for binary mask. The first value is used for
            seed generation, the second for foreground mask. Default: (0.9, 0.85)
        contour_threshold (tuple or None): Tuple of two floats (seed_threshold,
            foreground_threshold) for instance contours. The first value is used
            for seed generation, the second for foreground mask. Set to None to
            disable contour constraints. Default: (0.8, 1.1)
        distance_threshold (tuple): Tuple of two floats (seed_threshold,
            foreground_threshold) for signed distance. The first value is used
            for seed generation, the second for foreground mask. Default: (0.5, 0)
        precomputed_seed (numpy.ndarray, optional): Precomputed seed map to use instead of
            computing seeds from thresholds. Default: None
        min_seed_size (int): Minimum size of seed objects in pixels. Seeds smaller than this
            are removed before watershed. Only used in watershed mode. Default: 32
        min_instance_size (int): Minimum size of final instance objects in voxels. Instances
            smaller than this are removed after watershed/cc segmentation. Set to 0 to disable.
            Default: 0
        return_seed (bool): Whether to return the seed map along with the segmentation.
            If True, returns (segmentation, seed). Only applicable in watershed mode. Default: False
        **kwargs: Additional parameters for compatibility with YAML configs.
            Unused parameters are silently ignored.

    Returns:
        numpy.ndarray or tuple: Instance segmentation mask of shape :math:`(Z, Y, X)`.
            If return_seed=True (watershed mode only), returns tuple (segmentation, seed).

    Examples:
        >>> # Standard 3-channel watershed (binary, contour, distance)
        >>> seg = decode_instance_binary_contour_distance(predictions, mode='watershed')

        >>> # BANIS-style 2-channel (binary, distance) - no contour
        >>> seg = decode_instance_binary_contour_distance(
        ...     predictions,  # shape (2, Z, Y, X)
        ...     mode='watershed',
        ...     binary_threshold=(0.5, 0.5),
        ...     contour_channels=None,  # Disable contour
        ...     contour_threshold=None,
        ...     distance_threshold=(0.0, -1.0),
        ... )

        >>> # Fast connected components mode
        >>> seg = decode_instance_binary_contour_distance(
        ...     predictions,
        ...     mode='cc',
        ...     binary_threshold=(0.9, 0.85),
        ...     contour_threshold=(0.8, 1.1),
        ... )

        >>> # Explicit channel selection with averaging
        >>> seg = decode_instance_binary_contour_distance(
        ...     predictions,  # shape (3, Z, Y, X) with channels [aff_x, aff_y, SDT]
        ...     binary_channels=[0, 1],  # Average channels 0 and 1 for binary
        ...     contour_channels=None,   # No contour
        ...     distance_channels=[2],   # Channel 2 for distance
        ...     contour_threshold=None,
        ... )

        >>> # Return seed map for debugging
        >>> seg, seed = decode_instance_binary_contour_distance(
        ...     predictions, mode='watershed', return_seed=True
        ... )
    """

    if contour_threshold is None:
        contour_channels = None

    binary, contour, distance = None, None, None
    if binary_channels is not None:
        binary = _reduce_selected_channels(
            predictions,
            binary_channels,
            reduction=binary_channel_reduction,
            context="binary_channel_reduction",
        )

    if contour_channels is not None:
        if len(contour_channels) > 1:
            contour = predictions[contour_channels].mean(axis=0)
        else:
            contour = predictions[contour_channels[0]]

    if distance_channels is not None:
        if len(distance_channels) > 1:
            distance = predictions[distance_channels].mean(axis=0)
        else:
            distance = predictions[distance_channels[0]]

    # step 1: compute the foreground mask
    foreground = None
    if binary is not None:
        foreground = binary > binary_threshold[1]
    if contour is not None and contour_threshold is not None:
        foreground = (
            foreground * (contour < contour_threshold[1])
            if foreground is not None
            else (contour < contour_threshold[1])
        )
    if distance is not None:
        foreground = (
            foreground * (distance > distance_threshold[1])
            if foreground is not None
            else (distance > distance_threshold[1])
        )
    if foreground is None:
        raise ValueError(
            "At least one of binary_channels, contour_channels, or distance_channels must be set."
        )

    seed = None
    if mode == "cc":
        segmentation = cc3d.connected_components(foreground)
    elif mode == "watershed":
        # Watershed mode requires distance channel
        if distance is None:
            distance = seg_to_semantic_edt(foreground, mode="3d")
        # step 2: compute the instance seeds
        if precomputed_seed is not None:
            seed = precomputed_seed
        else:  # compute the instance seeds
            seed_map = None
            if binary is not None:
                seed_map = binary > binary_threshold[0]
            if contour is not None and contour_threshold is not None:
                seed_map = (
                    seed_map * (contour < contour_threshold[0])
                    if seed_map is not None
                    else (contour < contour_threshold[0])
                )
            if distance is not None:
                seed_map = (
                    seed_map * (distance > distance_threshold[0])
                    if seed_map is not None
                    else (distance > distance_threshold[0])
                )
            if seed_map is None:
                raise ValueError(
                    "At least one seed source must be available for watershed decoding."
                )
            seed = cc3d.connected_components(seed_map)
            if min_seed_size > 0:
                seed = cc3d.dust(seed, threshold=min_seed_size, in_place=True)

        # step 3: compute the segmentation mask (avoid mutating caller's predictions array)
        distance_nonneg = np.maximum(distance, 0)
        segmentation = mahotas.cwatershed(-distance_nonneg.astype(np.float64), seed)
        segmentation[~foreground] = (
            0  # Apply mask manually (mahotas 1.4.18 doesn't support mask parameter)
        )
    else:
        raise ValueError(f"Invalid mode: {mode}")

    segmentation = fastremap.refit(segmentation)

    # Remove small instances if min_instance_size is specified
    if min_instance_size > 0:
        from ..utils import remove_small_instances

        segmentation = remove_small_instances(
            segmentation, thres_small=min_instance_size, mode="background"
        )

    if return_seed:
        return segmentation, seed
    else:
        return segmentation


# ==============================================================================
# SDT-based Watershed with Recomputed EDT
# ==============================================================================


def decode_distance_watershed(
    predictions: np.ndarray,
    distance_channels: Optional[Sequence[int]] = (0,),
    distance_threshold: tuple[float, float] = (0.5, 0),
    min_seed_size: int = 50,
    min_instance_size: int = 0,
    use_fast_edt: bool = True,
    edt_parallel: int = 4,
    edt_anisotropy: Optional[tuple[float, ...]] = None,
    edt_downsample_factor: int = 1,
    return_seed: bool = False,
    **kwargs,  # Accept but ignore unused parameters for compatibility
):
    """
    Convert signed distance transform (SDT) predictions to instance segmentation
    via watershed with recomputed Euclidean Distance Transform (EDT).

    This function implements the SDT-only approach where:
    1. Predicted SDT determines foreground mask (SDT > 0)
    2. Precise EDT is recomputed on the foreground mask
    3. Watershed uses the recomputed EDT (not predicted SDT)

    Key Difference from decode_instance_binary_contour_distance:
    - This function RECOMPUTES precise geometric EDT from foreground mask
    - decode_instance_binary_contour_distance uses predicted distance directly
    - Generally more accurate but slower due to EDT computation

    The recomputed EDT provides ground-truth Euclidean distances within the
    foreground mask, which can be more reliable for watershed flooding compared
    to using the network's predicted distance values directly.

    Args:
        predictions (np.ndarray): Predictions of shape :math:`(C, Z, Y, X)`.
            Typically contains SDT predictions in one or more channels.
        distance_channels (list of int, optional): Channel indices for SDT.
            If multiple channels provided, they are averaged. Default: [0]
        distance_threshold (tuple): Tuple of two floats (seed_threshold, foreground_threshold).
            - threshold[0]: SDT threshold for seeds (instance centers). Default: 0.5
            - threshold[1]: SDT threshold for foreground (instance regions). Default: 0
        min_seed_size (int): Minimum seed size in pixels. Seeds smaller than this
            are removed before watershed. Default: 50
        min_instance_size (int): Minimum size of final instance objects in voxels.
            Instances smaller than this are removed after watershed. Set to 0 to disable.
            Default: 0
        use_fast_edt (bool): Use fast edt library if available for acceleration.
            Falls back to scipy if library not installed. Default: True
        edt_parallel (int): Number of parallel threads for fast edt library.
            Only used if use_fast_edt=True and edt library is available. Default: 4
        edt_anisotropy (tuple or None): Anisotropy values for EDT computation
            (e.g., (3.75, 1.0, 1.0) for anisotropic EM data with 30nm z vs 8nm xy).
            If None, assumes isotropic (all 1.0). Default: None
        edt_downsample_factor (int): Downsample factor for EDT computation to save
            memory/time. If > 1, foreground mask is downsampled, EDT computed, then
            upsampled and scaled. Default: 1 (no downsampling)
        return_seed (bool): Whether to return the seed map along with the segmentation.
            If True, returns (segmentation, seed). Default: False
        **kwargs: Additional parameters for compatibility with YAML configs.
            Unused parameters (binary_channels, contour_channels, binary_threshold,
            contour_threshold, mode, etc.) are silently ignored.

    Returns:
        np.ndarray or tuple: Instance segmentation mask of shape :math:`(Z, Y, X)`.
            If return_seed=True, returns tuple (segmentation, seed).

    Examples:
        >>> # Basic usage with default parameters
        >>> seg = decode_distance_watershed(predictions, distance_channels=[0])

        >>> # With custom thresholds and seed size
        >>> seg = decode_distance_watershed(
        ...     predictions,
        ...     distance_threshold=(0.3, 0),
        ...     min_seed_size=100,
        ...     min_instance_size=500
        ... )

        >>> # With anisotropic data (30nm z, 8nm xy)
        >>> seg = decode_distance_watershed(
        ...     predictions,
        ...     distance_channels=[0],
        ...     edt_anisotropy=(3.75, 1.0, 1.0),
        ...     use_fast_edt=True,
        ...     edt_parallel=8
        ... )

        >>> # With downsampling for large volumes
        >>> seg = decode_distance_watershed(
        ...     predictions,
        ...     edt_downsample_factor=2,  # 2x downsampling
        ...     use_fast_edt=True
        ... )

        >>> # Return seed map for debugging
        >>> seg, seed = decode_distance_watershed(
        ...     predictions,
        ...     distance_channels=[0],
        ...     return_seed=True
        ... )

    Note:
        - This function uses 26-connectivity for seed generation (vs 6-connectivity default)
        - EDT recomputation can be slow for large volumes; use edt_downsample_factor
          or enable use_fast_edt for acceleration
        - The fast edt library (pip install edt) provides significant speedup (10-50x)
    """

    # Stage 1: Extract SDT channel
    if distance_channels is None or len(distance_channels) == 0:
        raise ValueError("distance_channels must be specified and non-empty")

    if len(distance_channels) > 1:
        # Average multiple channels
        distance = predictions[distance_channels].mean(axis=0)
    else:
        # Use single channel
        distance = predictions[distance_channels[0]]

    # Stage 2: Generate foreground mask
    # Use distance_threshold[1] (default: 0) - SDT > 0 indicates foreground
    foreground_mask = distance > distance_threshold[1]

    if not foreground_mask.any():
        warnings.warn(
            f"No foreground voxels found with threshold {distance_threshold[1]}. "
            "Returning empty segmentation.",
            UserWarning,
            stacklevel=2,
        )
        empty_seg = np.zeros(distance.shape, dtype=np.uint32)
        if return_seed:
            return empty_seg, empty_seg
        return empty_seg

    # Stage 3: Generate seeds
    # Use distance_threshold[0] (default: 0.5) - high SDT indicates instance centers
    seed_mask = distance > distance_threshold[0]

    if not seed_mask.any():
        warnings.warn(
            f"No seed voxels found with threshold {distance_threshold[0]}. "
            "Returning empty segmentation.",
            UserWarning,
            stacklevel=2,
        )
        empty_seg = np.zeros(distance.shape, dtype=np.uint32)
        if return_seed:
            return empty_seg, empty_seg
        return empty_seg

    # Connected components with 26-connectivity (captures diagonal connections)
    seed = cc3d.connected_components(seed_mask.astype(np.uint8), connectivity=26)

    # Remove small seeds
    if min_seed_size > 0:
        seed = cc3d.dust(seed, threshold=min_seed_size, in_place=True)

    if seed.max() == 0:
        warnings.warn(
            f"No seeds remain after removing small objects (min_size={min_seed_size}). "
            "Returning empty segmentation.",
            UserWarning,
            stacklevel=2,
        )
        empty_seg = np.zeros(distance.shape, dtype=np.uint32)
        if return_seed:
            return empty_seg, empty_seg
        return empty_seg

    # Stage 4: Recompute precise EDT on foreground mask
    # KEY DIFFERENCE: We do NOT use predicted distance directly
    # Instead, we compute ground-truth Euclidean distance within foreground
    distance_fg = _compute_edt(
        foreground_mask,
        use_fast_edt=use_fast_edt,
        edt_parallel=edt_parallel,
        edt_anisotropy=edt_anisotropy,
        edt_downsample_factor=edt_downsample_factor,
    )

    # Stage 5: Watershed segmentation
    # Use skimage watershed (supports mask parameter directly)
    segmentation = watershed(
        -distance_fg,  # Invert: peaks (high distance) become valleys for watershed
        seed,
        mask=foreground_mask,
    )

    # Stage 6: Post-processing
    # Refit labels to be consecutive [0, 1, 2, ..., N]
    segmentation = fastremap.refit(segmentation)

    # Remove small instances if min_instance_size is specified
    if min_instance_size > 0:
        from ..utils import remove_small_instances

        segmentation = remove_small_instances(
            segmentation, thres_small=min_instance_size, mode="background"
        )

    # Return segmentation (and optionally seed map)
    if return_seed:
        return segmentation, seed
    else:
        return segmentation


# ==============================================================================
# Affinity-based Segmentation (BANIS-inspired)
# ==============================================================================


def decode_affinity_cc(
    affinities: np.ndarray,
    threshold: float = 0.5,
    backend: str = "cc3d",
    edge_offset: int = 0,
    orphan_fill: bool = False,
    affinity_channels: Optional[Sequence[int]] = None,
    num_workers: Optional[int] = None,
    parallel: str = "auto",
    buffer_dir: Optional[str] = None,
) -> np.ndarray:
    r"""Convert affinity predictions to instance segmentation via connected components.

    The algorithm uses only **short-range affinities** (first 3 channels, or the
    first 3 of ``affinity_channels`` if supplied) to build a connectivity graph,
    then performs flood-fill to identify connected components. Each component
    receives a unique instance ID.

    Args:
        affinities (numpy.ndarray): Affinity predictions of shape :math:`(C, Z, Y, X)` where:

            - C >= 3 (or len(affinity_channels) >= 3)
            - Channel 0: x-direction (left-right) connections
            - Channel 1: y-direction (top-bottom) connections
            - Channel 2: z-direction (front-back) connections
            - Channels 3+: long-range affinities (ignored unless selected via affinity_channels)
        affinity_channels (list[int], optional): Explicit channel indices to use as the
            three short-range affinities. When provided, ``affinities[affinity_channels]``
            is used instead of ``affinities[:3]``. Useful when saving multi-scale
            predictions (e.g. 9-channel r3/r1@ero2/r10) and decoding on a specific
            3-channel subset. Auto-resolved by the pipeline from YAML-selector strings.
            Default: ``None`` (use the first 3 channels).

        threshold (float): Threshold for binarizing affinities. Affinities > threshold
            indicate connected voxels. Default: 0.5
        backend (str): Connected-components backend. Options:
            - ``"cc3d"`` (default): Fast, predictable startup; ignores directed affinity graph
              and runs connected components on foreground voxels.
            - ``"numba"``: Multi-threaded affinity-graph CC via parallel min-label sweeps
              (first call may incur JIT compile overhead). Same partition as
              ``"numba_serial"``; identical labels for ``edge_offset=0``.
            - ``"numba_serial"``: Original single-threaded DFS flood-fill kept as a reference
              fallback.
            - ``"slab"``: Slab graph CC, exactly equal to ``numba`` when its sweeps
              converge. Serial labels can differ for ``edge_offset=1`` because its
              seed order differs from first-voxel order. Opt-in parallelism.
            - ``"cupy"``: Single-GPU min-label sweeps via cupy. Same partition as
              ``"numba_serial"``; bit-exact for ``edge_offset=0``. Requires cupy and
              enough GPU memory for ~17×volume bytes.
            - ``"auto"``: Use Numba if available, else cc3d.
        edge_offset (int): Index of the edge ``v ↔ v+1`` along each axis, relative
            to source voxel ``v``. ``0`` = source-index (BANIS's ``comp_affinities``
            stores the edge at ``v``). ``1`` = destination-index
            (``affinity_mode=deepem``, zwatershed, abiss store the edge at ``v+1``).
            Used by the numba and slab backends. Default: ``0``.
        orphan_fill (bool): If True, recover voxels with positive but sub-threshold
            short-range affinities by running a second CC on the leftover foreground
            mask and assigning new labels. Default: ``False`` (BANIS reference
            behavior; avoids allocating the full ``(short > 0).any(axis=0)`` bool
            volume).

        num_workers (int, optional): Worker count for slab only; defaults to CPU affinity.
        parallel (str): Slab only: "auto", "processes", "fork", "forkserver", "threads".
            Auto uses processes when available with multiple effective workers,
            otherwise threads. Processes uses fork on Linux where available, otherwise
            forkserver with spawn fallback. Explicit fork requires Linux and a
            non-daemonic caller. On Linux the default process mode forks the calling
            process; forking a process whose other threads hold locks can deadlock
            children. Children only run precompiled nogil Numba kernels and cc3d for
            labeling. Use parallel="forkserver" or "threads" when that is a concern.
            Forkserver/spawn scripts need a main-module guard.
        buffer_dir (str, optional): Slab forkserver shared-buffer directory; defaults
            to writable /dev/shm, else the temporary directory. Hard affinities use
            3 bytes/voxel and labels initially use 4 bytes/voxel. Fork uses an ordinary
            hard array inherited by children and anonymous shared labels instead.
            All storage counts toward memory limits.

    Returns:
        numpy.ndarray: Instance segmentation mask of shape :math:`(Z, Y, X)` with
            dtype uint32. Each connected component has a unique ID >= 1, background is 0.

    Examples:
        >>> # Basic usage with affinity predictions
        >>> affinities = model(image)  # Shape: (6, 128, 128, 128)
        >>> segmentation = decode_affinity_cc(affinities, threshold=0.5)
        >>> print(segmentation.shape)  # (128, 128, 128)
        >>> print(segmentation.max())  # Number of instances

    Note:
        - ``backend="numba"`` may incur substantial one-time JIT compilation latency on first use.
        - **6-connectivity**: Uses face neighbors only (not edges/corners)
        - **Short-range only**: Only first 3 channels used, long-range ignored
        - **Memory efficient**: Processes in-place when possible

    Reference:
        BANIS baseline (https://github.com/kreshuklab/BANIS)
        Fast connected components for neuron instance segmentation.

    See Also:
        - :func:`decode_binary_cc`: Connected components on binary masks
        - :func:`decode_binary_contour_watershed`: Watershed on binary + contour predictions
    """
    if affinities.ndim != 4:
        raise ValueError(f"Expected affinities with shape (C, Z, Y, X), got {affinities.ndim}D")

    if affinity_channels is not None:
        if len(affinity_channels) != 3:
            raise ValueError(
                f"affinity_channels must select exactly 3 channels, got {len(affinity_channels)}"
            )
        affinities = affinities[list(affinity_channels)]

    if affinities.shape[0] < 3:
        raise ValueError(f"Expected >= 3 channels, got {affinities.shape[0]}")

    # Extract short-range affinities (first 3 channels) and binarize
    short_range_aff = affinities[:3]

    # Connected components
    backend_normalized = str(backend).lower()
    if backend_normalized == "auto":
        backend_normalized = "numba" if NUMBA_AVAILABLE else "cc3d"

    if backend_normalized != "slab" or not NUMBA_AVAILABLE:
        hard_aff = short_range_aff > threshold

    if backend_normalized == "slab" and NUMBA_AVAILABLE:
        from connectomics.utils.shared_buffer import SharedArray

        from .affinity_cc_slab import _connected_components_slab, _layout

        _, _, mode = _layout(short_range_aff.shape, int(edge_offset), num_workers, None, parallel)
        if mode == "forkserver" and short_range_aff.size:
            buf = SharedArray.create(short_range_aff.shape, np.bool_, buffer_dir)
            try:
                np.greater(short_range_aff, threshold, out=buf.array)
            except BaseException:
                buf.close()
                raise
            hard_input = buf
        else:
            hard_input = short_range_aff > threshold
        segmentation = _connected_components_slab(
            hard_input,
            edge_offset=int(edge_offset),
            num_workers=num_workers,
            parallel=parallel,
            finalize=not orphan_fill,
            buffer_dir=buffer_dir,
        )
        if not orphan_fill:
            return segmentation
    elif backend_normalized in ("numba", "numba_serial", "slab"):
        if not NUMBA_AVAILABLE:
            warnings.warn(
                "Numba backend requested but numba is unavailable, falling back to "
                "cc3d's affinity graph. Install pytorch-connectomics[fast] for JIT acceleration.",
                UserWarning,
                stacklevel=2,
            )
            segmentation = connected_components_affinity_graph(hard_aff, int(edge_offset))
        elif backend_normalized == "numba_serial":
            segmentation = _connected_components_affinity_3d_numba(
                hard_aff, edge_offset=int(edge_offset)
            )
        else:
            segmentation = _cc_affinity_3d_numba_parallel(hard_aff, edge_offset=int(edge_offset))
    elif backend_normalized == "cupy":
        if not CUPY_AVAILABLE:
            raise ImportError(
                "cupy backend requested but cupy is not available. "
                "Install a CUDA-matching wheel, e.g. `pip install cupy-cuda12x`."
            )
        segmentation = _connected_components_affinity_3d_cupy(
            hard_aff, edge_offset=int(edge_offset)
        )
    elif backend_normalized == "cc3d":
        # Fast fallback used historically when numba was unavailable.
        warnings.warn(
            "decode_affinity_cc(backend='cc3d') merges foreground via undirected "
            "hard_aff.any(axis=0), which can merge touching objects across zero-affinity "
            "boundaries. Use backend='numba', 'slab', or 'cupy' for directed affinity edges.",
            UserWarning,
            stacklevel=2,
        )
        segmentation = cc3d.connected_components(hard_aff.any(axis=0))
    else:
        raise ValueError(
            f"Unknown backend '{backend}'. Expected one of "
            "['cc3d', 'numba', 'numba_serial', 'slab', 'cupy', 'auto']."
        )

    # Recover foreground voxels with sub-threshold positive affinities
    if orphan_fill:
        unlabeled = segmentation == 0
        if unlabeled.any():
            missing_mask = unlabeled & (short_range_aff > 0).any(axis=0)
            if missing_mask.any():
                missing_labels = cc3d.connected_components(missing_mask)
                if segmentation.max() == 0:
                    segmentation = missing_labels
                else:
                    segmentation = segmentation.astype(np.int64, copy=False)
                    segmentation[missing_mask] = missing_labels[missing_mask] + segmentation.max()

    segmentation = fastremap.refit(segmentation)

    # Cast to compact integer dtype
    return cast2dtype(segmentation)
