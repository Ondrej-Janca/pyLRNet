from pathlib import Path
from datetime import datetime
import numpy as np

from LRNet.LRNet import LRNet
from LRNet.graph.network import Network
from LRNet.graph.network_evaluation import NetworkEvaluation
from bi_LRNet.fitness_evaluation import FitnessEvaluation
from bi_LRNet.iterator import iterate_parameters
from bi_LRNet.bio_inspired import BioInspiredOptimizer
from bi_LRNet.parameter_run import RunResult
from loaders.CsLRNet_loader import CsLRNetLoader
from models.silhouette_data import SilhouetteData
from models.optimum_parameters_data import OptimumParametersData
from models.cluster_profiles_data import ClusterProfilesData
from visualization.SilhouettePlotter import SilhouettePlotter
from visualization.cluster_profiles_plotter import ClusterProfilesPlotter
from visualization.optimum_parameters_plotter import OptimumParametersPlotter
from utils.color_asign_to_gdf import process_gdf_in_folder


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _print_contingency_table(net: Network) -> None:
    if not net._has_class_column:
        print("    (No class column — contingency table not available)")
        return
    NetworkEvaluation(net).print_contingency_table()


def _resolve_export_path(base_path: Path) -> Path:
    """
    Returns base_path unchanged if it does not exist or is empty.
    Otherwise returns the next available sibling named 'base_path (x)'.
    """
    if not base_path.exists() or not any(base_path.iterdir()):
        return base_path
    i = 2
    while True:
        candidate = base_path.parent / f"{base_path.name} ({i})"
        if not candidate.exists() or not any(candidate.iterdir()):
            return candidate
        i += 1


def _write_run_log(
        export_path: Path,
        run_params: dict,
        evaluation: NetworkEvaluation | None,
        run_result: RunResult | None,
) -> None:
    """Writes run_log.txt with parameters, fitness metrics, and contingency table."""
    lines = [
        f"Run log — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "=== Parameters ===",
    ]
    for k, v in run_params.items():
        lines.append(f"  {k}: {v}")

    if run_result is not None:
        lines += [
            "",
            "=== Best parameters ===",
            f"  k_min:  {run_result.k_min}",
            f"  s_min:  {run_result.s_min:.6f}",
            f"  gamma:  {run_result.gamma}",
            "",
            "=== Fitness ===",
            f"  x (embeddedness):        {run_result.x:.6f}",
            f"  y (silhouette):          {run_result.y:.6f}",
            f"  z (centroid dispersion): {run_result.z:.6f}",
            f"  F (fitness):             {run_result.fitness:.6f}",
        ]

    if evaluation is not None:
        lines += ["", evaluation.format_contingency_table()]

    log_path = export_path / "run_log.txt"
    log_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Log written: {log_path}")


def _export_best_result(
        net: Network,
        run_result: RunResult | None,
        run_params: dict,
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
) -> Path:
    """
    Resolves the export path (creates a '(x)' sibling if the folder already has files),
    generates cluster profile charts when a class column is present, and writes run_log.txt.
    Returns the resolved export path.
    """
    resolved = _resolve_export_path(Path(export_path))
    if resolved != Path(export_path):
        print(f"Export folder occupied — writing to: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)

    evaluation: NetworkEvaluation | None = None
    if net._has_class_column:
        evaluation = NetworkEvaluation(net)
        evaluation.plot_cluster_profiles(
            export_path=resolved,
            class_colors=class_colors,
            community_colors=community_colors,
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
    else:
        print("    (No class column — cluster profile charts not generated)")

    net.export_graph(path=resolved / "network")
    _write_run_log(resolved, run_params, evaluation, run_result)
    return resolved


# ---------------------------------------------------------------------------
# Public test functions
# ---------------------------------------------------------------------------

def test_pipeline(
        csv_path: str | Path,
        export_path: str | Path | None = None,
        label_columns: list[str | int] | None = None,
        numeric_columns: list[str | int] | None = None,
        sheet_index: int | None = None,
        impute_missing: bool = True,
        imputation_strategy: str = "mean",
        scale_data: bool = False,
        normalize_data: bool = False,
        similarity_measure: str = "cosine",
        exclude_self_similarity: bool = True,
        similarity_kwargs: dict | None = None,
        s_min: float = 0,
        k_min: int = 2,
        gamma: float = 1.0,
        handle_nans_as: str = "numeric",
        nan_replacement: float = -1,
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
):
    """
    End-to-end test of the full pipeline:
        data loading → LRNet → network → evaluation → fitness → visualization/export

    Parameters:
        csv_path: Path to the input CSV file.
        export_path: Folder where results will be saved.  None → skip export.
        label_columns: Columns to treat as labels (mutually exclusive with numeric_columns).
        numeric_columns: Explicit list of columns to use for calculation.
        sheet_index: Sheet index for Excel files.
        impute_missing: Fill NaNs before processing.
        imputation_strategy: 'mean', 'median', or 'zero'.
        scale_data: Rescale each numeric feature to [0, 1].
        normalize_data: Divide each row vector by its maximum.
        similarity_measure: Similarity measure passed to LRNet.calculate_similarity().
        exclude_self_similarity: Set False to include self-similarity in the matrix diagonal.
        similarity_kwargs: Extra keyword arguments forwarded to calculate_similarity()
                           (e.g. {'sigma': 0.5} for the gaussian measure).
        s_min: Minimum similarity threshold.
        k_min: Minimum number of representative neighbours per node.
        gamma: Density scaling factor applied to the neighbour count.
        handle_nans_as: How to handle NaN values in node attributes ('numeric' or 'string').
        nan_replacement: Replacement value when handle_nans_as='numeric'.
        class_colors: Optional dict mapping class label → hex color string.
        community_colors: Optional dict mapping community ID (int) → hex color string.
        exclude_absent_classes: Omit classes with MCC = -1 from cluster profile charts.
        measure_threshold_medium: Threshold line for a moderate association (default 0.4).
        measure_threshold_strong: Threshold line for a strong association (default 0.7).
        bar_width, bar_gap, bar_text, scale_factor, fig_height, export_format:
            Passed through to the underlying plot function unchanged.
    """
    print("=== 1. Loading data ===")
    lrnet = LRNet()
    lrnet.load_data(
        file_path=csv_path,
        sheet_index=sheet_index,
        label_columns=label_columns,
        numeric_columns=numeric_columns,
        impute_missing=impute_missing,
        imputation_strategy=imputation_strategy,
        scale_data=scale_data,
        normalize_data=normalize_data,
    )
    print(f"    Loaded {lrnet.numeric_data.shape[0]} samples, "
          f"{lrnet.numeric_data.shape[1]} features.")
    print(f"    Numeric columns: {lrnet.data_column_names}")
    print(f"    Label columns:   {list(lrnet.label_data.columns)}")

    print(f"\n=== 2. Calculating similarity ({similarity_measure}) ===")
    lrnet.calculate_similarity(
        measure=similarity_measure,
        exclude_self_similarity=exclude_self_similarity,
        **(similarity_kwargs or {}),
    )
    sm = lrnet.similarity_matrix
    finite = sm[np.isfinite(sm)]
    print(f"    Similarity matrix: {sm.shape}")
    print(f"    Values — min: {finite.min():.6f}  max: {finite.max():.6f}  "
          f"mean: {finite.mean():.6f}  non-zero: {np.count_nonzero(finite)}/{finite.size}")

    print("\n=== 3. Running LRNet ===")
    lrnet.execute(s_min=s_min, k_min=k_min, gamma=gamma)
    print(f"    Edges found: {len(lrnet.edges)}")
    print(f"    Local degree  — min: {lrnet.local_degree.min()}  "
          f"max: {lrnet.local_degree.max()}  mean: {lrnet.local_degree.mean():.2f}")
    print(f"    Local repr.   — min: {lrnet.local_representativeness.min():.4f}  "
          f"max: {lrnet.local_representativeness.max():.4f}  "
          f"mean: {lrnet.local_representativeness.mean():.4f}")
    neighbor_counts = [len(n) for n in lrnet.representative_neighbors]
    print(f"    Rep. neighbors — nodes with 0: {neighbor_counts.count(0)}/{len(neighbor_counts)}")

    print("\n=== 4. Building network ===")
    net = Network(lrnet=lrnet, handle_nans_as=handle_nans_as, nan_replacement=nan_replacement)
    print(f"    Nodes: {net.graph.number_of_nodes()}, "
          f"Edges: {net.graph.number_of_edges()}")
    print(f"    Class column detected: {net._has_class_column}")

    print("\n=== 5. Detecting communities ===")
    net.detect_communities()
    print(f"    Communities found: {len(net.communities)}")

    print("\n=== 6. Evaluating network ===")
    if net._has_class_column:
        evaluation = NetworkEvaluation(net)
        print(f"    Communities: {evaluation.communities}")
        print(f"    Classes:     {evaluation.classes}")
        print(f"\n    MCC matrix:\n{evaluation.mcc_matrix}")
        print(f"\n    rMCC matrix:\n{evaluation.rmcc_matrix}")
        print(f"\n    cPurity matrix:\n{evaluation.cpurity_matrix}")
        evaluation.print_contingency_table()
    else:
        print("    (No class column — network evaluation skipped)")

    print("\n=== 7. Computing fitness ===")
    fe = FitnessEvaluation(net)
    F = fe.evaluate()
    print(f"    x (embeddedness):        {fe.x:.6f}")
    print(f"    y (silhouette):          {fe.y:.6f}")
    print(f"    z (centroid dispersion): {fe.z:.6f}")
    print(f"    F (fitness):             {F:.6f}")

    resolved_export = Path(export_path) if export_path is not None else Path(csv_path).parent / "results"
    print("\n=== 8. Exporting results ===")
    run_params = {
        "mode": "pipeline",
        "csv_path": str(csv_path),
        "numeric_columns": numeric_columns,
        "label_columns": label_columns,
        "sheet_index": sheet_index,
        "similarity_measure": similarity_measure,
        "similarity_kwargs": similarity_kwargs,
        "scale_data": scale_data,
        "normalize_data": normalize_data,
        "impute_missing": impute_missing,
        "imputation_strategy": imputation_strategy,
        "k_min": k_min,
        "s_min": s_min,
        "gamma": gamma,
        "handle_nans_as": handle_nans_as,
        "nan_replacement": nan_replacement,
    }
    run_result = RunResult(
        k_min=k_min, s_min=s_min, gamma=gamma,
        network=net, x=fe.x, y=fe.y, z=fe.z, fitness=F,
    )
    _export_best_result(
        net=net,
        run_result=run_result,
        run_params=run_params,
        export_path=resolved_export,
        class_colors=class_colors,
        community_colors=community_colors,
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
    print("Done.")


def test_fitness(
        csv_path: str | Path,
        label_columns: list[str | int] | None = None,
        numeric_columns: list[str | int] | None = None,
        sheet_index: int | None = None,
        impute_missing: bool = True,
        imputation_strategy: str = "mean",
        scale_data: bool = False,
        normalize_data: bool = False,
        similarity_measure: str = "cosine",
        exclude_self_similarity: bool = True,
        similarity_kwargs: dict | None = None,
        s_min: float = 0,
        k_min: int = 2,
        gamma: float = 1.0,
        handle_nans_as: str = "numeric",
        nan_replacement: float = -1,
):
    """
    Runs the pipeline up to community detection and evaluates the fitness function.
    No visualizations are generated.
    """
    print("=== 1. Loading data ===")
    lrnet = LRNet()
    lrnet.load_data(
        file_path=csv_path,
        sheet_index=sheet_index,
        label_columns=label_columns,
        numeric_columns=numeric_columns,
        impute_missing=impute_missing,
        imputation_strategy=imputation_strategy,
        scale_data=scale_data,
        normalize_data=normalize_data,
    )
    print(f"    Loaded {lrnet.numeric_data.shape[0]} samples, "
          f"{lrnet.numeric_data.shape[1]} features.")
    print(f"    Numeric columns: {lrnet.data_column_names}")
    print(f"    Label columns:   {list(lrnet.label_data.columns)}")

    print(f"\n=== 2. Calculating similarity ({similarity_measure}) ===")
    lrnet.calculate_similarity(
        measure=similarity_measure,
        exclude_self_similarity=exclude_self_similarity,
        **(similarity_kwargs or {}),
    )

    print("\n=== 3. Running LRNet ===")
    lrnet.execute(s_min=s_min, k_min=k_min, gamma=gamma)
    print(f"    Edges found: {len(lrnet.edges)}")

    print("\n=== 4. Building network ===")
    net = Network(lrnet=lrnet, handle_nans_as=handle_nans_as, nan_replacement=nan_replacement)
    print(f"    Nodes: {net.graph.number_of_nodes()}, Edges: {net.graph.number_of_edges()}")

    print("\n=== 5. Detecting communities ===")
    net.detect_communities()
    print(f"    Communities found: {len(net.communities)}")

    print("\n=== 6. Evaluating fitness ===")
    fe = FitnessEvaluation(net)
    F = fe.evaluate()
    print(f"    x (embeddedness):        {fe.x:.6f}")
    print(f"    y (silhouette):          {fe.y:.6f}")
    print(f"    z (centroid dispersion): {fe.z:.6f}")
    print(f"    F (fitness):             {F:.6f}")

    _print_contingency_table(net)


def test_iterator(
        csv_path: str | Path,
        export_path: str | Path | None = None,
        label_columns: list[str | int] | None = None,
        numeric_columns: list[str | int] | None = None,
        sheet_index: int | None = None,
        impute_missing: bool = True,
        imputation_strategy: str = "mean",
        scale_data: bool = False,
        normalize_data: bool = False,
        similarity_measure: str = "cosine",
        exclude_self_similarity: bool = True,
        similarity_kwargs: dict | None = None,
        gamma: float = 1.0,
        k_min_values: list[int] | None = None,
        s_min_values: list[float] | None = None,
        handle_nans_as: str = "numeric",
        nan_replacement: float = -1,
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
):
    """
    Loads data, computes the similarity matrix once, then runs a grid search
    over k_min × s_min parameter space and reports fitness for each combination.
    Exports results for the best candidate when export_path is provided.
    """
    print("=== 1. Loading data ===")
    lrnet = LRNet()
    lrnet.load_data(
        file_path=csv_path,
        sheet_index=sheet_index,
        label_columns=label_columns,
        numeric_columns=numeric_columns,
        impute_missing=impute_missing,
        imputation_strategy=imputation_strategy,
        scale_data=scale_data,
        normalize_data=normalize_data,
    )
    print(f"    Loaded {lrnet.numeric_data.shape[0]} samples, "
          f"{lrnet.numeric_data.shape[1]} features.")
    print(f"    Numeric columns: {lrnet.data_column_names}")
    print(f"    Label columns:   {list(lrnet.label_data.columns)}")

    print(f"\n=== 2. Calculating similarity ({similarity_measure}) ===")
    lrnet.calculate_similarity(
        measure=similarity_measure,
        exclude_self_similarity=exclude_self_similarity,
        **(similarity_kwargs or {}),
    )
    print("    Done.")

    print("\n=== 3. Running iterator ===")
    results = iterate_parameters(
        lrnet=lrnet,
        gamma=gamma,
        k_min_values=k_min_values,
        s_min_values=s_min_values,
        handle_nans_as=handle_nans_as,
        nan_replacement=nan_replacement,
    )

    if results:
        best = results[0]
        print("\n=== 4. Best network — contingency table ===")
        _print_contingency_table(best.network)

        resolved_export = Path(export_path) if export_path is not None else Path(csv_path).parent / "results"
        print("\n=== 5. Exporting best result ===")
        run_params = {
            "mode": "iterator",
            "csv_path": str(csv_path),
            "numeric_columns": numeric_columns,
            "label_columns": label_columns,
            "sheet_index": sheet_index,
            "similarity_measure": similarity_measure,
            "similarity_kwargs": similarity_kwargs,
            "scale_data": scale_data,
            "normalize_data": normalize_data,
            "impute_missing": impute_missing,
            "imputation_strategy": imputation_strategy,
            "gamma": gamma,
            "k_min_values": k_min_values,
            "s_min_values": s_min_values,
            "handle_nans_as": handle_nans_as,
            "nan_replacement": nan_replacement,
        }
        _export_best_result(
            net=best.network,
            run_result=best,
            run_params=run_params,
            export_path=resolved_export,
            class_colors=class_colors,
            community_colors=community_colors,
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
        print("    Done.")

    return results


def test_bio_inspired(
        csv_path: str | Path,
        export_path: str | Path | None = None,
        label_columns: list[str | int] | None = None,
        numeric_columns: list[str | int] | None = None,
        sheet_index: int | None = None,
        impute_missing: bool = True,
        imputation_strategy: str = "mean",
        scale_data: bool = False,
        normalize_data: bool = False,
        similarity_measure: str = "gaussian",
        exclude_self_similarity: bool = True,
        similarity_kwargs: dict | None = None,
        gamma: float = 1.0,
        handle_nans_as: str = "numeric",
        nan_replacement: float = -1,
        pop_size: int = 10,
        n_elites: int | None = None,
        min_generations: int = 3,
        max_generations: int = 20,
        elite_fitness_threshold: float = 0.0,
        improvement_threshold: float = 0.001,
        k_min_lower: int = 0,
        k_min_upper: int = 10,
        p_mutate_k_min: float = 0.6,
        p_mutate_tau: float = 0.6,
        sigma_tau: float = 0.05,
        annealing: bool = False,
        sigma_tau_min: float = 0.01,
        diversity_guard: bool = False,
        diversity_multiplier: int = 1,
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
):
    """
    Loads data, computes the similarity matrix once, then runs the bio-inspired
    genetic algorithm to find optimal k_min and τ parameters.
    Exports results for the best candidate when export_path is provided.
    """
    print("=== 1. Loading data ===")
    lrnet = LRNet()
    lrnet.load_data(
        file_path=csv_path,
        sheet_index=sheet_index,
        label_columns=label_columns,
        numeric_columns=numeric_columns,
        impute_missing=impute_missing,
        imputation_strategy=imputation_strategy,
        scale_data=scale_data,
        normalize_data=normalize_data,
    )
    print(f"    Loaded {lrnet.numeric_data.shape[0]} samples, "
          f"{lrnet.numeric_data.shape[1]} features.")
    print(f"    Numeric columns: {lrnet.data_column_names}")
    print(f"    Label columns:   {list(lrnet.label_data.columns)}")

    print(f"\n=== 2. Calculating similarity ({similarity_measure}) ===")
    lrnet.calculate_similarity(
        measure=similarity_measure,
        exclude_self_similarity=exclude_self_similarity,
        **(similarity_kwargs or {}),
    )
    print("    Done.")

    print("\n=== 3. Running bio-inspired optimizer ===")
    optimizer = BioInspiredOptimizer(
        lrnet=lrnet,
        gamma=gamma,
        handle_nans_as=handle_nans_as,
        nan_replacement=nan_replacement,
        pop_size=pop_size,
        n_elites=n_elites,
        min_generations=min_generations,
        max_generations=max_generations,
        elite_fitness_threshold=elite_fitness_threshold,
        improvement_threshold=improvement_threshold,
        k_min_lower=k_min_lower,
        k_min_upper=k_min_upper,
        p_mutate_k_min=p_mutate_k_min,
        p_mutate_tau=p_mutate_tau,
        sigma_tau=sigma_tau,
        annealing=annealing,
        sigma_tau_min=sigma_tau_min,
        diversity_guard=diversity_guard,
        diversity_multiplier=diversity_multiplier,
    )
    results = optimizer.run()

    if results:
        best = results[0]
        r = best.result
        print(f"\n=== 4. Best result ===")
        print(f"    k_min={r.k_min}  τ={r.s_min:.4f}  gamma={r.gamma}")
        print(f"    F={r.fitness:.6f}  x={r.x:.6f}  y={r.y:.6f}  z={r.z:.6f}")
        print(f"    Communities: {len(r.network.communities)}  "
              f"Edges: {r.network.graph.number_of_edges()}")
        print(f"\n=== 5. Best network — contingency table ===")
        _print_contingency_table(r.network)

        resolved_export = Path(export_path) if export_path is not None else Path(csv_path).parent / "results"
        print("\n=== 6. Exporting best result ===")
        run_params = {
            "mode": "bio_inspired",
            "csv_path": str(csv_path),
            "numeric_columns": numeric_columns,
            "label_columns": label_columns,
            "sheet_index": sheet_index,
            "similarity_measure": similarity_measure,
            "similarity_kwargs": similarity_kwargs,
            "scale_data": scale_data,
            "normalize_data": normalize_data,
            "impute_missing": impute_missing,
            "imputation_strategy": imputation_strategy,
            "gamma": gamma,
            "handle_nans_as": handle_nans_as,
            "nan_replacement": nan_replacement,
            "pop_size": pop_size,
            "n_elites": n_elites,
            "min_generations": min_generations,
            "max_generations": max_generations,
            "elite_fitness_threshold": elite_fitness_threshold,
            "improvement_threshold": improvement_threshold,
            "k_min_lower": k_min_lower,
            "k_min_upper": k_min_upper,
            "p_mutate_k_min": p_mutate_k_min,
            "p_mutate_tau": p_mutate_tau,
            "sigma_tau": sigma_tau,
            "annealing": annealing,
            "sigma_tau_min": sigma_tau_min,
            "diversity_guard": diversity_guard,
            "diversity_multiplier": diversity_multiplier,
        }
        _export_best_result(
            net=r.network,
            run_result=r,
            run_params=run_params,
            export_path=resolved_export,
            class_colors=class_colors,
            community_colors=community_colors,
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
        print("    Done.")

    return results


if __name__ == "__main__":
    test_pipeline(
        # ── Data ────────────────────────────────────────────────────────
        csv_path=r"C:\Users\janca\PycharmProjects\augPSN\testing\RA2023_data\RA2023_data.csv",
        numeric_columns=["_ln(1+CRP)", "_cholesterol", "_triglycerides", "_LDL", "_SJ_AToS"],
        label_columns=None,
        sheet_index=None,
        # ── Preprocessing ───────────────────────────────────────────────
        impute_missing=True,
        imputation_strategy="mean",
        scale_data=True,
        normalize_data=True,
        # ── Similarity ──────────────────────────────────────────────────
        similarity_measure="gaussian",
        exclude_self_similarity=True,
        similarity_kwargs=None,
        # ── LRNet ───────────────────────────────────────────────────────
        k_min=7,
        s_min=0.920386,
        gamma=1.5,
        handle_nans_as="numeric",
        nan_replacement=-1,
        # ── Export ──────────────────────────────────────────────────────
        export_path=r"C:\Users\janca\PycharmProjects\augPSN\testing\RA2023_data\output",
        export_format="svg",
        exclude_absent_classes=False,
        measure_threshold_medium=0.4,
        measure_threshold_strong=0.7,
        bar_width=0.3,
        bar_gap=0.03,
        bar_text=False,
        scale_factor=2,
        fig_height=10,
    )
