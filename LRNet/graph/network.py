import re
import numpy as np
import pandas as pd
import networkx as nx
import networkx_gdf as nx_gdf
import logging
from pathlib import Path
from networkx.algorithms.community import louvain_communities
from LRNet.LRNet import LRNet


def _sanitize_key(key: str) -> str:
    key = key.replace('-', '_')
    key = re.sub(r'[^0-9A-Za-z_]', '', key)
    if key and not key[0].isalpha():
        key = 'col_' + key
    return key


def _coerce_value(value, handle_nans_as: str, nan_replacement: float):
    """Cast a DataFrame cell to a plain Python scalar suitable for graph attribute storage."""
    if pd.isna(value):
        return "NaN" if handle_nans_as == "string" else nan_replacement
    if isinstance(value, (np.generic, np.bool_)):
        return value.item()
    return value


logger = logging.getLogger(__name__)


class Network:
    def __init__(self, lrnet: LRNet, handle_nans_as: str = "numeric", nan_replacement: float = -1):
        self.lrnet = lrnet
        self.data = lrnet.numeric_data
        self.graph = None
        self.communities = None
        self._has_class_column = self._detect_class_column()
        self._prepare_graph(handle_nans_as=handle_nans_as,
                            nan_replacement=nan_replacement)

    def _detect_class_column(self) -> bool:
        cols = self.lrnet.data_frame.columns
        return len(cols) >= 2 and cols[1] == "class"

    def node_class(self, node_id: int):
        """Returns the class label of a node, or None if no class column was detected."""
        if not self._has_class_column:
            return None
        return self.graph.nodes[node_id].get("class")

    def node_community(self, node_id: int):
        """Returns the community ID of a node, or None if communities have not been detected yet."""
        return self.graph.nodes[node_id].get("cluster")

    def _prepare_graph(self, handle_nans_as="numeric", nan_replacement=-1):
        """
        Prepares the graph structure with nodes, edges, and attributes.

        Node attribute order (controls column order in Gephi):
            1. cluster  — placeholder (-1); filled by detect_communities()
            2. class    — class label, only when a 'class' column is present
            3. <numeric columns>  — features used for LRNet, by their sanitized names
            4. tag_<col>          — all remaining DataFrame columns, prefixed with 'tag_'
            5. lrnet_*            — local significance, degree, representativeness

        Parameters:
            handle_nans_as: 'numeric' (replace NaN with nan_replacement) or 'string' ("NaN").
            nan_replacement: Replacement value used in numeric mode.
        """
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(self.data.shape[0]))
        self.graph.add_weighted_edges_from(self.lrnet.edges)

        df = self.lrnet.data_frame
        numeric_col_names = list(self.lrnet.data_column_names or [])
        numeric_col_set = set(numeric_col_names)
        class_col = "class" if self._has_class_column else None

        # tag_ bucket: every DataFrame column that is neither numeric nor class
        tag_cols = [col for col in df.columns
                    if col not in numeric_col_set and col != class_col]

        for node_id in self.graph.nodes():
            n = self.graph.nodes[node_id]

            # 1. cluster placeholder (overwritten by detect_communities)
            n["cluster"] = -1

            # 2. class label
            if class_col is not None:
                n["class"] = _coerce_value(df.iloc[node_id][class_col], handle_nans_as, nan_replacement)

            # 3. numeric columns used for LRNet
            for col in numeric_col_names:
                if col in df.columns:
                    n[_sanitize_key(col)] = _coerce_value(df.iloc[node_id][col], handle_nans_as, nan_replacement)

            # 4. remaining columns with tag_ prefix
            for col in tag_cols:
                n["tag_" + _sanitize_key(col)] = _coerce_value(df.iloc[node_id][col], handle_nans_as, nan_replacement)

            # 5. LRNet metrics
            n["lrnet_local_significance"] = float(self.lrnet.local_significance[node_id])
            n["lrnet_local_degree"] = int(self.lrnet.local_degree[node_id])
            n["lrnet_local_representativeness"] = float(self.lrnet.local_representativeness[node_id])


    def detect_communities(self):
        self.communities = louvain_communities(self.graph)
        partition = {}
        for i, community in enumerate(self.communities):
            for node in community:
                partition[node] = i

        nx.set_node_attributes(self.graph, partition, name="cluster")

    def export_graph(self, path: Path | None = None, overwrite_file=True):
        if path is None:
            path = self.lrnet.datafile_path
        path = Path(path)

        if self.graph is None:
            raise RuntimeError("Network.export_graph: To export a graph, you first need to construct it")

        if path.exists():
            if not overwrite_file:
                raise FileExistsError(
                    f"Network.export_graph: File {path} already exists and overwrite_file is set to False."
                )

            logger.info(f"Network.export_graph: Overwriting file at {path}.")

        path.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(self.graph, path.with_suffix(".graphml"))
        nx_gdf.write_gdf(self.graph, str(path.with_suffix(".gdf")))
        print(f"Graph files were exported:\n"
              f"\t{path.with_suffix(".gdf")}\n"
              f"\t{path.with_suffix(".graphml")}")