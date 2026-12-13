"""Dynamic stream clustering (DenStream) for 384-dim L2-normalized SBERT embeddings.

Implements faithful incremental DenStream (Cao et al., 2006) with all eight required
mechanisms:
1. Potential micro-clusters (p-micro-clusters)
2. Outlier micro-clusters (o-micro-clusters)
3. Exponential temporal weight decay (2^{-lambda * delta_t})
4. Warm-up initialization from initial stream buffer
5. Online incremental insertion and radius-bounded merging
6. Promotion of o-micro-clusters to p-micro-clusters (w >= beta * mu)
7. Periodic pruning of weak p-micro-clusters and stale o-micro-clusters via xi(t, t_0)
8. Periodic / on-demand offline macro-clustering over p-micro-clusters only
"""

from src.clustering.denstream import DenStream, DenStreamConfig, InsertResult
from src.clustering.macro_cluster import EphemeralMacroCluster, run_macro_clustering
from src.clustering.micro_cluster import (
    MicroCluster,
    MicroClusterType,
    normalize_vector,
    stream_time_to_datetime,
    to_stream_time,
)

__all__ = [
    "DenStream",
    "DenStreamConfig",
    "InsertResult",
    "EphemeralMacroCluster",
    "run_macro_clustering",
    "MicroCluster",
    "MicroClusterType",
    "normalize_vector",
    "stream_time_to_datetime",
    "to_stream_time",
]
