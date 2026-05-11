import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from LRNet.graph.network import Network


class ConfusionMatrix:
    """Binary confusion matrix for one (community, class) pair."""
    def __init__(self, tp: int, fp: int, fn: int, tn: int):
        self.TP = tp
        self.FP = fp
        self.FN = fn
        self.TN = tn


class NetworkEvaluation:
    """
    Evaluates a network by comparing detected communities against ground-truth class labels.

    Produces three (n_communities × n_classes) matrices:
        - mcc_matrix    : Matthews Correlation Coefficient per (community, class) pair
        - rmcc_matrix   : relative MCC per (community, class) pair
        - purity_matrix : purity per (community, class) pair

    Requires:
        - network.detect_communities() must have been called
        - the dataset must contain a 'class' column (auto-detected at position 1)
    """

    def __init__(self, network: Network):
        if network.communities is None:
            raise RuntimeError(
                "Communities must be detected first. Call network.detect_communities()."
            )
        if not network._has_class_column:
            raise RuntimeError(
                "Network evaluation requires a 'class' column in the dataset."
            )

        self.network = network
        self.communities: list = sorted(
            {network.node_community(n) for n in network.graph.nodes()}
        )
        self.classes: list = sorted(
            {network.node_class(n)
             for n in network.graph.nodes()
             if network.node_class(n) is not None}
        )

        self._contingency = self._build_contingency()
        self._confusion_matrices = self._build_confusion_matrices()

    # ------------------------------------------------------------------
    # Internal builders
    # ------------------------------------------------------------------

    def _build_contingency(self) -> np.ndarray:
        """
        (n_communities × n_classes) int matrix.
        Cell [i, j] = number of nodes in community i that have class j.
        """
        comm_idx = {c: i for i, c in enumerate(self.communities)}
        cls_idx  = {c: i for i, c in enumerate(self.classes)}
        matrix = np.zeros((len(self.communities), len(self.classes)), dtype=int)
        for node_id in self.network.graph.nodes():
            comm = self.network.node_community(node_id)
            cls  = self.network.node_class(node_id)
            if comm is not None and cls is not None:
                matrix[comm_idx[comm], cls_idx[cls]] += 1
        return matrix

    def _build_confusion_matrices(self) -> list[list[ConfusionMatrix]]:
        """
        (n_communities × n_classes) grid of ConfusionMatrix objects.

        For each (community i, class j) pair, treats the problem as binary:
            TP = nodes in community i with class j
            FP = nodes in community i without class j
            FN = nodes not in community i with class j
            TN = everything else
        """
        n_total = self.network.graph.number_of_nodes()
        grid = []
        for i in range(len(self.communities)):
            row = []
            for j in range(len(self.classes)):
                tp = int(self._contingency[i, j])
                fp = int(self._contingency[i, :].sum()) - tp
                fn = int(self._contingency[:, j].sum()) - tp
                tn = n_total - tp - fp - fn
                row.append(ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn))
            grid.append(row)
        return grid

    # ------------------------------------------------------------------
    # Metric matrices
    # ------------------------------------------------------------------

    def _cm_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (TP, FP, FN, TN) as float arrays of shape (n_communities × n_classes)."""
        n_comm, n_cls = len(self.communities), len(self.classes)
        tp = np.array([[self._confusion_matrices[i][j].TP for j in range(n_cls)] for i in range(n_comm)], dtype=float)
        fp = np.array([[self._confusion_matrices[i][j].FP for j in range(n_cls)] for i in range(n_comm)], dtype=float)
        fn = np.array([[self._confusion_matrices[i][j].FN for j in range(n_cls)] for i in range(n_comm)], dtype=float)
        tn = np.array([[self._confusion_matrices[i][j].TN for j in range(n_cls)] for i in range(n_comm)], dtype=float)
        return tp, fp, fn, tn

    @staticmethod
    def _mcc(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> np.ndarray:
        numerator = tp * tn - fp * fn
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.where(denominator == 0, 0.0, numerator / denominator)

    @property
    def mcc_matrix(self) -> np.ndarray:
        """MCC for each (community, class) pair. Shape: (n_communities × n_classes).
        Returns 0 for any cell where the denominator is zero."""
        tp, fp, fn, tn = self._cm_arrays()
        return self._mcc(tp, fp, fn, tn)

    @property
    def rmcc_matrix(self) -> np.ndarray:
        """Relative MCC for each (community, class) pair. Shape: (n_communities × n_classes).

        For each (community i, class j):
            MCC_max: best-case assignment — as many community members as possible belong to class j.
            MCC_min: worst-case assignment — as many community members as possible belong to other classes.
            rMCC = MCC / MCC_max  if MCC > 0
                 = 0              if MCC = 0
                 = -(MCC / MCC_min) if MCC < 0
        """
        N = float(self.network.graph.number_of_nodes())
        cluster_sizes = self._contingency.sum(axis=1, keepdims=True).astype(float)  # (n_comm, 1)
        class_sizes   = self._contingency.sum(axis=0, keepdims=True).astype(float)  # (1, n_cls)

        # MCC_max: best case — cluster and class overlap as much as possible
        tp_max = np.minimum(cluster_sizes, class_sizes)
        fp_max = cluster_sizes - tp_max
        fn_max = class_sizes   - tp_max
        tn_max = N - tp_max - fp_max - fn_max
        mcc_max = self._mcc(tp_max, fp_max, fn_max, tn_max)

        # MCC_min: worst case — cluster captures as many non-class objects as possible
        c2 = N - class_sizes                          # objects not in class j
        fp_min = np.minimum(cluster_sizes, c2)
        tp_min = cluster_sizes - fp_min
        tn_min = c2            - fp_min
        fn_min = N - tp_min - fp_min - tn_min
        mcc_min = self._mcc(tp_min, fp_min, fn_min, tn_min)

        mcc = self.mcc_matrix

        rmcc = np.where(
            mcc > 0, np.where(mcc_max != 0, mcc / mcc_max, 0.0),
            np.where(mcc < 0, np.where(mcc_min != 0, -(mcc / mcc_min), 0.0),
            0.0)
        )
        return rmcc

    @staticmethod
    def _cpurity_cell(community_nodes: set, c1_nodes: set, subgraph) -> float:
        """
        Computes cPurity for one (community, class) pair.
        C₂ is implicitly all community nodes not in C₁.

        subgraph must be pre-built as graph.subgraph(community_nodes) so edges
        are only traversed once per community across all class iterations.
        """
        c2_nodes = community_nodes - c1_nodes

        if len(c2_nodes) == 0:
            return 1.0
        if len(c1_nodes) == 0:
            return -1.0

        # Classify intra-cluster edges
        e1 = e2 = e12 = 0
        for u, v in subgraph.edges():
            u_in_c1 = u in c1_nodes
            v_in_c1 = v in c1_nodes
            if u_in_c1 and v_in_c1:
                e1 += 1
            elif not u_in_c1 and not v_in_c1:
                e2 += 1
            else:
                e12 += 1

        # Average weighted degree within cluster (all intra-cluster edges count)
        def avg_weighted_degree(nodes: set) -> float:
            total = sum(
                attr.get("weight", 1.0)
                for n in nodes
                for attr in subgraph[n].values()
            )
            return total / len(nodes)

        W1 = avg_weighted_degree(c1_nodes)
        W2 = avg_weighted_degree(c2_nodes)

        # Influence parameter q
        q_denom = e1 + 0.5 * e12
        q = (e2 + 0.5 * e12) / q_denom if q_denom != 0 else 0.0

        # cPurity
        cp_denom = W1 + q * W2
        return (W1 - q * W2) / cp_denom if cp_denom != 0 else 0.0

    @property
    def cpurity_matrix(self) -> np.ndarray:
        """cPurity (connection purity) for each (community, class) pair. Shape: (n_communities × n_classes)."""
        n_comm, n_cls = len(self.communities), len(self.classes)
        result = np.zeros((n_comm, n_cls))

        for i, comm_id in enumerate(self.communities):
            community_nodes = {
                n for n in self.network.graph.nodes()
                if self.network.node_community(n) == comm_id
            }
            subgraph = self.network.graph.subgraph(community_nodes)

            for j, class_label in enumerate(self.classes):
                c1_nodes = {
                    n for n in community_nodes
                    if self.network.node_class(n) == class_label
                }
                result[i, j] = self._cpurity_cell(community_nodes, c1_nodes, subgraph)

        return result

    # ------------------------------------------------------------------
    # Color resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_colors(labels: list, user_colors: dict | None) -> list[str]:
        """
        Returns a hex color string for each label.
        Uses user_colors where provided; fills remaining labels from a matplotlib colormap.

        Colormap selection: tab10 for ≤10 labels, tab20 for ≤20, evenly-sampled hsv beyond that.
        """
        n = len(labels)
        if n <= 10:
            cmap = plt.get_cmap("tab10")
            auto = [mcolors.to_hex(cmap(i)) for i in range(n)]
        elif n <= 20:
            cmap = plt.get_cmap("tab20")
            auto = [mcolors.to_hex(cmap(i)) for i in range(n)]
        else:
            cmap = plt.get_cmap("hsv")
            auto = [mcolors.to_hex(cmap(i / n)) for i in range(n)]

        user_colors = user_colors or {}
        return [user_colors.get(label, auto[i]) for i, label in enumerate(labels)]

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Contingency table report
    # ------------------------------------------------------------------

    def format_contingency_table(self) -> str:
        """Returns the communities × classes contingency table as a formatted string."""
        comm_names = [f"L{i + 1}" for i in range(len(self.communities))]
        class_names = [str(c) for c in self.classes]
        m = self._contingency
        row_totals = m.sum(axis=1)
        col_totals = m.sum(axis=0)
        grand_total = int(m.sum())

        lw = max(len("Community"), max((len(n) for n in comm_names), default=9))
        cws = [
            max(len(cn), len(str(int(col_totals[j]))),
                max((len(str(int(m[i, j]))) for i in range(len(self.communities))), default=0), 4)
            for j, cn in enumerate(class_names)
        ]
        tw = max(len("Total"), len(str(grand_total)))

        def _row(label, values, total):
            cols = "  ".join(f"{v:>{cws[j]}}" for j, v in enumerate(values))
            return f"  {label:<{lw}}  |  {cols}  |  {total:>{tw}}"

        sep = f"  {'-' * lw}  |  {'  '.join('-' * w for w in cws)}  |  {'-' * tw}"

        lines = [
            "\nContingency table (communities × classes):",
            _row("Community", class_names, "Total"),
            sep,
        ]
        for i, cn in enumerate(comm_names):
            lines.append(_row(cn, [int(m[i, j]) for j in range(len(self.classes))], int(row_totals[i])))
        lines.append(sep)
        lines.append(_row("Total", [int(col_totals[j]) for j in range(len(self.classes))], grand_total))
        return "\n".join(lines)

    def print_contingency_table(self) -> None:
        """Prints the communities × classes contingency table to console."""
        print(self.format_contingency_table())

    # ------------------------------------------------------------------
    # visualization connector
    # ------------------------------------------------------------------

    def plot_cluster_profiles(
        self,
        export_path: Path | str,
        class_colors: dict | None = None,
        community_colors: dict | None = None,
        exclude_absent_classes: bool = False,
        measure_threshold_medium: float = 0.4,
        measure_threshold_strong: float = 0.7,
        bar_width: float = 0.3,
        bar_gap: float = 0.03,
        bar_text: bool = False,
        scale_factor: float = 2,
        fig_height: float = 10,
        export_format: str = "svg",
    ) -> None:
        """
        Generates a cluster profile chart for every community in the network.

        Parameters:
            export_path: Folder where chart files will be saved.
            class_colors: Optional dict mapping class label → hex color string.
                          Any class not present falls back to a matplotlib colormap color.
            community_colors: Optional dict mapping community ID (int) → hex color string.
                              Any community not present falls back to a matplotlib colormap color.
            exclude_absent_classes: If True, classes with MCC = -1 are omitted from each chart.
            measure_threshold_medium: Threshold line for a moderate association (default 0.4).
            measure_threshold_strong: Threshold line for a strong association (default 0.7).
            bar_width, bar_gap, bar_text, scale_factor, fig_height, export_format:
                Passed through to the underlying plot function unchanged.
        """
        from LRNet.visualization.cluster_profile_charts import plot_dataset_cluster_profile_charts

        resolved_class_colors = self._resolve_colors(self.classes, class_colors)
        resolved_community_colors = self._resolve_colors(self.communities, community_colors)

        community_names = [f"L{i + 1}" for i in range(len(self.communities))]

        mcc     = self.mcc_matrix
        rmcc    = self.rmcc_matrix
        cpurity = self.cpurity_matrix

        mcc_dict     = {name: mcc[i].tolist()     for i, name in enumerate(community_names)}
        rmcc_dict    = {name: rmcc[i].tolist()    for i, name in enumerate(community_names)}
        cpurity_dict = {name: cpurity[i].tolist() for i, name in enumerate(community_names)}
        colors_dict  = {name: resolved_community_colors[i] for i, name in enumerate(community_names)}

        plot_dataset_cluster_profile_charts(
            class_names=[str(c) for c in self.classes],
            class_colors=resolved_class_colors,
            mcc_values=mcc_dict,
            r_mcc_values=rmcc_dict,
            c_purity_values=cpurity_dict,
            cluster_colors=colors_dict,
            export_path=export_path,
            exclude_absent_classes=exclude_absent_classes,
            measure_threshold_medium=measure_threshold_medium,
            measure_threshold_strong=measure_threshold_strong,
            bar_width=bar_width,
            bar_gap=bar_gap,
            bar_text=bar_text,
            scale_factor=scale_factor,
            fig_height=fig_height,
            export_format=export_format,
        )
