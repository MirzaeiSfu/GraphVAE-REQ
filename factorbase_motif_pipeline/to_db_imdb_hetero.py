#!/usr/bin/env python3
"""Create a FactorBase-ready MySQL database from the IMDB_HETERO ego graphs.

Uses the same schema as the MUTAG/PTC importer (``gin_dataset_to_db``):
``nodes(node_id, node_feature)`` and ``edges(source_node_id, target_node_id)``,
all graphs flattened into one disconnected union, both edge directions stored.
``node_feature`` is the node type + 1 (1 = Movie, 2 = Director, 3 = Actor),
matching the 1-based labels used for PTC.  The edge type is not stored: it is
fully determined by the two node types (Movie-Director or Movie-Actor).
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import gin_dataset_to_db as gin

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET = "IMDB_HETERO"


def default_pickle() -> Path:
    env = os.environ.get("IMDB_HETERO_PICKLE")
    if env:
        return Path(env)
    return REPO_ROOT / "data_raw" / DATASET / f"{DATASET}_graphs.pkl"


def load_dataset(_name: str = DATASET) -> list[gin.GINGraph]:
    path = default_pickle()
    with open(path, "rb") as handle:
        nx_graphs = pickle.load(handle)
    graphs = []
    for graph in nx_graphs:
        order = sorted(graph.nodes())
        index = {node: i for i, node in enumerate(order)}
        features = tuple(int(graph.nodes[node]["node_type"]) + 1 for node in order)
        edges = tuple((index[u], index[v]) for u, v in graph.edges() if u != v)
        graphs.append(gin.GINGraph(node_features=features, edges=edges, graph_label=0))
    print(f"Loaded {len(graphs)} graphs from {path}")
    return graphs


def main() -> None:
    gin.SUPPORTED_DATASETS = set(gin.SUPPORTED_DATASETS) | {DATASET}
    gin.load_dataset = load_dataset
    gin.main(DATASET)


if __name__ == "__main__":
    sys.exit(main())
