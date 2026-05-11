from LRNet.LRNet import LRNet
from bi_LRNet.parameter_run import RunResult, evaluate_run


def iterate_parameters(
        lrnet: LRNet,
        gamma: float = 1.0,
        k_min_values: list[int] | None = None,
        s_min_values: list[float] | None = None,
        handle_nans_as: str = "numeric",
        nan_replacement: float = -1,
) -> list[RunResult]:
    """
    Grid search over k_min × s_min parameter space.

    The lrnet instance must already have data loaded and similarity matrix computed.
    All parameter combinations are evaluated; results are returned sorted by fitness descending.

    Parameters:
        lrnet: LRNet instance with similarity matrix ready.
        gamma: Fixed density scaling factor applied to every run (not iterated).
        k_min_values: k_min values to test. Defaults to [0, 1, 2, 3, 4, 5].
        s_min_values: s_min values to test. Defaults to [0.0, 0.1, …, 1.0].
        handle_nans_as: Passed to evaluate_run for Network construction.
        nan_replacement: Passed to evaluate_run for Network construction.

    Returns:
        List of RunResult for every combination, sorted by fitness descending.
    """
    if k_min_values is None:
        k_min_values = list(range(0, 6))
    if s_min_values is None:
        s_min_values = [round(i / 10, 1) for i in range(11)]

    total = len(k_min_values) * len(s_min_values)
    width = len(str(total))
    print(
        f"[Iterator] Grid search: {len(k_min_values)} k_min × "
        f"{len(s_min_values)} s_min = {total} combinations  (gamma={gamma})"
    )

    results: list[RunResult] = []
    done = 0

    for k_min in k_min_values:
        for s_min in s_min_values:
            result = evaluate_run(
                lrnet=lrnet, k_min=k_min, s_min=s_min, gamma=gamma,
                handle_nans_as=handle_nans_as, nan_replacement=nan_replacement,
            )
            results.append(result)
            done += 1
            n_comm = len(result.network.communities)
            n_edges = result.network.graph.number_of_edges()
            print(
                f"  [{done:{width}}/{total}] k_min={k_min}  s_min={s_min:.1f}"
                f"  →  F={result.fitness:.4f}"
                f"  (x={result.x:.4f}  y={result.y:.4f}  z={result.z:.4f}"
                f"  comm={n_comm}  edges={n_edges})"
            )

    results.sort(key=lambda r: r.fitness, reverse=True)

    rank_w = len(str(len(results)))
    print(f"\n[Iterator] Results sorted by fitness:")
    header = (f"  {'#':>{rank_w}}  {'k_min':>5}  {'s_min':>5}  "
              f"{'Fitness':>8}  {'x':>7}  {'y':>7}  {'z':>7}  {'Comm':>4}  {'Edges':>5}")
    sep = "  " + "-" * (len(header) - 2)
    print(header)
    print(sep)
    for rank, r in enumerate(results, 1):
        n_comm = len(r.network.communities)
        n_edges = r.network.graph.number_of_edges()
        print(f"  {rank:>{rank_w}}  {r.k_min:>5}  {r.s_min:>5.2f}  "
              f"{r.fitness:>8.4f}  {r.x:>7.4f}  {r.y:>7.4f}  {r.z:>7.4f}  "
              f"{n_comm:>4}  {n_edges:>5}")

    return results
