import numpy as np
from LRNet.graph.network import Network


class FitnessEvaluation:
    """
    Fitness function Φ(G, L) = exp(-((x-1)² + (y-1)² + z²) / 2)

    where:
        x = mean embeddedness across communities   (ideal = 1)
        y = mean silhouette in similarity space     (ideal = 1)
        z = mean centroid dispersion                (ideal = 0)

    Requires communities to be detected before instantiation.
    """

    def __init__(self, network: Network):
        if network.communities is None:
            raise RuntimeError(
                "Communities must be detected first. Call network.detect_communities()."
            )
        self.network = network
        self.lrnet = network.lrnet
        self._community_map: dict[int, list[int]] = self._build_community_map()

        self.x: float | None = None
        self.y: float | None = None
        self.z: float | None = None
        self.fitness: float | None = None

    def _build_community_map(self) -> dict[int, list[int]]:
        comm_map: dict[int, list[int]] = {}
        for node in self.network.graph.nodes():
            c = self.network.node_community(node)
            if c is not None:
                comm_map.setdefault(c, []).append(node)
        return comm_map

    def _embeddedness(self) -> tuple[float, list[int]]:
        """
        Per-node embeddedness = k_in(v) / k(v), where k_in and k are sums of edge weights.
        Isolated nodes (k=0) contribute 0.
        Averaged within each community, then across communities.
        """
        graph = self.network.graph
        isolated_nodes: list[int] = []
        community_means: list[float] = []

        for comm_id, members in self._community_map.items():
            member_set = set(members)
            node_vals: list[float] = []

            for v in members:
                k_in = sum(
                    attrs.get("weight", 1.0)
                    for u, attrs in graph[v].items()
                    if u in member_set
                )
                k_total = sum(
                    attrs.get("weight", 1.0)
                    for u, attrs in graph[v].items()
                )
                if k_total == 0:
                    isolated_nodes.append(v)
                    node_vals.append(0.0)
                else:
                    node_vals.append(k_in / k_total)

            community_means.append(float(np.mean(node_vals)))

        mean_emb = float(np.mean(community_means)) if community_means else 0.0
        return mean_emb, isolated_nodes

    def _silhouette(self) -> tuple[float, list[int]]:
        """
        Silhouette in similarity space.
        a(v) = mean similarity to other nodes in own community.
        b(v) = highest mean similarity to nodes in any other community.
        s(v) = (a - b) / max(a, b).  Single-node communities: s = 0.
        Averaged within each community, then across communities.
        """
        sim = self.lrnet.similarity_matrix
        single_node_nodes: list[int] = []
        community_means: list[float] = []

        for comm_id, members in self._community_map.items():
            if len(members) == 1:
                single_node_nodes.extend(members)
                community_means.append(0.0)
                continue

            node_vals: list[float] = []
            for v in members:
                own_others = [u for u in members if u != v]
                a = float(np.mean(sim[v, own_others]))

                b = -np.inf
                for other_comm_id, other_members in self._community_map.items():
                    if other_comm_id == comm_id or len(other_members) == 0:
                        continue
                    mean_sim = float(np.mean(sim[v, other_members]))
                    if mean_sim > b:
                        b = mean_sim

                if b == -np.inf:
                    node_vals.append(0.0)
                else:
                    denom = max(a, b)
                    node_vals.append((a - b) / denom if denom != 0 else 0.0)

            community_means.append(float(np.mean(node_vals)))

        mean_sil = float(np.mean(community_means)) if community_means else 0.0
        return mean_sil, single_node_nodes

    def _centroid_dispersion(self) -> tuple[float, list[tuple]]:
        """
        Per-community: quadratic mean of per-feature RSDs (sample std / |mean|).
        Features where mean = 0 and std != 0 are skipped (RSD undefined).
        Features where mean = 0 and std = 0 contribute RSD = 0 (no dispersion).
        Averaged across communities.
        """
        numeric_data = self.lrnet.numeric_data
        col_names = self.lrnet.data_column_names
        skipped_features: list[tuple] = []
        community_dispersions: list[float] = []

        for comm_id, members in self._community_map.items():
            if not members:
                continue

            rows = numeric_data[members, :]
            rsds: list[float] = []

            for f_idx in range(rows.shape[1]):
                col = rows[:, f_idx]
                mean_val = float(np.mean(col))
                std_val = float(np.std(col, ddof=1)) if len(col) > 1 else 0.0

                if mean_val == 0.0:
                    if std_val == 0.0:
                        rsds.append(0.0)  # all values at minimum after scaling → no dispersion
                    else:
                        label = col_names[f_idx] if col_names else f_idx
                        skipped_features.append((comm_id, label))
                    continue

                rsds.append(std_val / abs(mean_val))

            if rsds:
                quadratic_mean = float(np.sqrt(np.mean(np.array(rsds) ** 2)))
            else:
                quadratic_mean = 0.0

            community_dispersions.append(quadratic_mean)

        mean_disp = float(np.mean(community_dispersions)) if community_dispersions else 0.0
        return mean_disp, skipped_features

    def evaluate(self) -> float:
        """
        Evaluates Φ(G, L) = exp(-((x-1)² + (y-1)² + z²) / 2).

        Prints console summaries for any edge cases encountered.
        Stores x, y, z, and fitness as instance attributes.
        Returns the fitness value F ∈ (0, 1].
        """
        self.x, isolated_nodes = self._embeddedness()
        if isolated_nodes:
            print(
                f"[FitnessEvaluation] Embeddedness: {len(isolated_nodes)} isolated node(s) "
                f"contributed 0: {isolated_nodes}"
            )

        self.y, single_node_nodes = self._silhouette()
        if single_node_nodes:
            print(
                f"[FitnessEvaluation] Silhouette: {len(single_node_nodes)} node(s) in "
                f"single-node communities contributed 0: {single_node_nodes}"
            )

        self.z, skipped_features = self._centroid_dispersion()
        if skipped_features:
            print(
                f"[FitnessEvaluation] Centroid dispersion: {len(skipped_features)} "
                f"feature(s) skipped (zero mean): {skipped_features}"
            )

        self.fitness = float(
            np.exp(-((self.x - 1) ** 2 + (self.y - 1) ** 2 + self.z ** 2) / 2)
        )
        return self.fitness
