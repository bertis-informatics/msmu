"""
Module for performing UMAP dimensionality reduction on MuData objects, based on umap-learn library.
"""

import inspect

import numpy as np
import pandas as pd
from mudata import MuData
from typing import Any

from .._utils._anndata import _drop_decoy_features
from .._utils._mudata import copy_mudata, get_anndata_mod
from .._core._blockdiag import to_dense_df
from .._core._provenance import log_provenance


@log_provenance
def umap(
    mdata: MuData,
    modality: str,
    *,
    layer: str | None = None,
    n_components: int = 2,
    n_neighbors: int | None = 15,
    metric: str = "euclidean",
    init: str = "random",
    min_dist: float = 0.1,
    random_state: int | None = 0,
    key_added: str = "X_umap",
    **kwargs: Any,
) -> MuData:
    """Calculate UMAP embedding for a given modality in `MuData` object.

    UMAP is described by <a href="#ref-mcinnes-2018">McInnes et al. (2018)</a>.

    - [Repository](https://github.com/lmcinnes/umap)
    - [Documentation](https://umap-learn.readthedocs.io/en/latest/)

    Parameters:
        mdata: `MuData` object containing the data.
        modality: The modality to perform UMAP on.
        n_components:
            The dimension of the space to embed into. This defaults to `2` to
            provide easy visualization, but can reasonably be set to any
            integer value in the range 2 to 100.
        n_neighbors:
            The size of local neighborhood (in terms of number of neighboring
            sample points) used for manifold approximation. Larger values
            result in more global views of the manifold, while smaller
            values result in more local data being preserved. In general
            values should be in the range 2 to 100.
        layer:
            Layer to use for quantification aggregation. If `None`, the default layer (`.X`) will be used. Defaults to `None`.
        metric:
            The metric to use to compute distances in high dimensional space.
            If a string is passed it must match a valid predefined metric. If
            a general metric is required a function that takes two 1d arrays and
            returns a `float` can be provided. For performance purposes it is
            required that this be a `numba` jit'd function. Valid string metrics
            include:

            * `euclidean`
            * `manhattan`
            * `chebyshev`
            * `minkowski`
            * `canberra`
            * `braycurtis`
            * `mahalanobis`
            * `wminkowski`
            * `seuclidean`
            * `cosine`
            * `correlation`
            * `haversine`
            * `hamming`
            * `jaccard`
            * `dice`
            * `russelrao`
            * `kulsinski`
            * `ll_dirichlet`
            * `hellinger`
            * `rogerstanimoto`
            * `sokalmichener`
            * `sokalsneath`
            * `yule`

            Metrics that take arguments (such as `minkowski`, `mahalanobis` etc.)
            can have arguments passed via the `metric_kwds` dictionary. At this
            time care must be taken and dictionary elements must be ordered
            appropriately; this will hopefully be fixed in the future.
        init:
            How to initialize the low dimensional embedding. Options are:

            * `'spectral'`: use a spectral embedding of the fuzzy 1-skeleton
            * `'random'`: assign initial embedding positions at random.
            * `'pca'`: use the first `n_components` from PCA applied to the
                input data.
            * `'tswspectral'`: use a spectral embedding of the fuzzy
                1-skeleton, using a truncated singular value decomposition to
                "warm" up the eigensolver. This is intended as an alternative
                to the `'spectral'` method, if that takes an  excessively long
                time to complete initialization (or fails to complete).
            * A `numpy` array of initial embedding positions.
        min_dist:
            The effective minimum distance between embedded points. Smaller values
            will result in a more clustered/clumped embedding where nearby points
            on the manifold are drawn closer together, while larger values will
            result on a more even dispersal of points. The value should be set
            relative to the ``spread`` value, which determines the scale at which
            embedded points will be spread out.
        random_state:
            Seed of the random number generator, so a call gives the same embedding each time
            (default: `0`, as `pca`). `None` draws a different embedding on every call, which a
            replayed history cannot verify.
        key_added:
            Base key used for UMAP outputs. Results are stored in:
            - `.obsm[key_added]` for embedding coordinates
            - `.uns[key_added]` for embedding metadata
            Defaults to `"X_umap"`.
        **kwargs:
            Additional keyword arguments passed to the `UMAP` constructor. With umap-learn 0.6 and
            later, `compatibility_layout` defaults to `True`, the layout of umap-learn 0.5.

    Returns:
        Updated `MuData` object with UMAP results.

    Notes:
        Decoy features (`.var["decoy"] == 1`) are always left out.

    References:
        <a id="ref-mcinnes-2018"></a>

        > McInnes, L., Healy, J., and Melville, J.
        > UMAP: uniform manifold approximation and projection for dimension reduction.
        > arXiv:1802.03426 (2018). [https://doi.org/10.48550/arXiv.1802.03426](https://doi.org/10.48550/arXiv.1802.03426).
    """
    mdata = copy_mudata(mdata)

    # Drop columns with NaN values
    adata = get_anndata_mod(mdata, modality)
    # to_dense_df restores absent cells as NaN for a sparse .X/layer (a plain DataFrame over
    # the raw sparse matrix crashes, and a densify would poison absent cells with 0).
    data = to_dense_df(_drop_decoy_features(adata), layer=layer)
    data = data.dropna(axis=1)

    # Set n_neighbors
    if n_neighbors is None:
        n_neighbors = data.shape[0] - 1

    # Imported on use: umap-learn takes ~3 s to import (numba compilation) and nothing else needs it.
    from umap import UMAP

    # umap-learn 0.6 warns that a later release changes its default layout; keep the layout msmu has
    # always used, so the same call gives the same embedding whatever umap-learn is installed.
    if "compatibility_layout" in inspect.signature(UMAP).parameters:
        kwargs.setdefault("compatibility_layout", True)
    # A seed makes umap-learn run single-threaded; say so instead of letting it warn.
    if random_state is not None:
        kwargs.setdefault("n_jobs", 1)

    umap = UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric=metric,
        init=init,
        min_dist=min_dist,
        random_state=random_state,
        **kwargs,
    )
    umap.fit(data)

    # Save UMAP results - dimensions
    dimensions = np.asarray(umap.transform(data))
    adata.obsm[key_added] = pd.DataFrame(
        dimensions,
        index=adata.obs_names,
        columns=pd.Index([f"UMAP_{i + 1}" for i in range(dimensions.shape[1])]),
    )

    # Save UMAP results - metadata
    adata.uns[key_added] = {
        "n_components": umap.n_components,
        "n_neighbors": n_neighbors,
        "metric": metric,
        "init": init,
        "min_dist": min_dist,
    }

    return mdata
