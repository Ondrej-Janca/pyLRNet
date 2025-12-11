import numpy as np
import pandas as pd
import networkx as nx
import logging
from pathlib import Path
from networkx.algorithms.community import louvain_communities

from LRNet.LRNet import LRNet

logger = logging.getLogger(__name__)


class Network:
    def __init__(self, lrnet: LRNet, handle_nans_as: str = "numeric", nan_replacement: float = -1):
        self.lrnet = lrnet
        self.data = lrnet.numeric_data
        self.graph = None
        self.communities = None
        self._prepare_graph(handle_nans_as=handle_nans_as,
                            nan_replacement=nan_replacement)

    def _prepare_graph(self, handle_nans_as="numeric", nan_replacement=-1):
        """
        Prepares the graph structure with nodes, edges, and attributes.

        Parameters:
            handle_nans_as (str): How to handle missing values in original data. Options:
                - "numeric": replace with numeric dummy value
                - "string": replace with string "NaN"
            nan_replacement (float): Value to use when replacing NaNs in "numeric" mode
        """
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(self.data.shape[0]))  # initialize empty nodes
        self.graph.add_weighted_edges_from(self.lrnet.edges)  # add edges

        # add node attributes
        df = self.lrnet.data_frame

        for node_id in self.graph.nodes():
            # LRNet metrics
            self.graph.nodes[node_id]["local_significance"] = float(self.lrnet.local_significance[node_id])
            self.graph.nodes[node_id]["local_degree"] = int(self.lrnet.local_degree[node_id])
            self.graph.nodes[node_id]["local_representativeness"] = float(self.lrnet.local_representativeness[node_id])

            # Original data columns
            for col in df.columns:
                value = df.iloc[node_id][col]

                if pd.isna(value):
                    if handle_nans_as == "string":
                        value = "NaN"
                    elif handle_nans_as == "numeric":
                        value = nan_replacement
                    else:
                        raise ValueError(f"Unknown NaN handling mode: {handle_nans_as}")

                # Optional cast to native Python types
                if isinstance(value, (np.generic, np.bool_)):
                    value = value.item()

                self.graph.nodes[node_id][col] = value


    def detect_communities(self):
        self.communities = louvain_communities(self.graph)
        partition = {}
        for i, community in enumerate(self.communities):
            for node in community:
                partition[node] = i

        nx.set_node_attributes(self.graph, partition, name="community")

    def export_graph(self, path, overwrite_file=True):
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
        nx.write_gml(self.graph, path)