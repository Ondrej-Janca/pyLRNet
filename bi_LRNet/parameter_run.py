from dataclasses import dataclass
from LRNet.LRNet import LRNet
from LRNet.graph.network import Network
from bi_LRNet.fitness_evaluation import FitnessEvaluation


@dataclass
class RunResult:
    """Holds parameters and evaluation results for one LRNet execution."""
    k_min: int
    s_min: float
    gamma: float
    network: Network
    x: float        # embeddedness
    y: float        # silhouette
    z: float        # centroid dispersion
    fitness: float  # Φ(G, L)


def evaluate_run(
    lrnet: LRNet,
    k_min: int,
    s_min: float,
    gamma: float,
    handle_nans_as: str = "numeric",
    nan_replacement: float = -1,
) -> RunResult:
    """
    Runs one complete parameter combination: execute → Network → communities → fitness.

    The lrnet instance must already have data loaded and similarity matrix computed.
    Calling this function modifies lrnet.execute() in-place, but Network captures all
    necessary graph state at construction time, so previously returned RunResults remain valid.

    Parameters:
        lrnet: LRNet instance with similarity matrix ready.
        k_min: Minimum number of representative neighbours.
        s_min: Similarity threshold; similarities at or below this are excluded.
        gamma: Density scaling factor for neighbour count.
        handle_nans_as: How to handle NaNs in original data when building the graph node
                        attributes ('numeric' or 'string').
        nan_replacement: Replacement value when handle_nans_as='numeric'.

    Returns:
        RunResult with all evaluation metrics and the constructed Network.
    """
    lrnet.execute(s_min=s_min, k_min=k_min, gamma=gamma)
    net = Network(lrnet=lrnet, handle_nans_as=handle_nans_as, nan_replacement=nan_replacement)
    net.detect_communities()

    n_nodes = net.graph.number_of_nodes()
    n_comm = len(net.communities)
    if n_comm == n_nodes:
        print(
            f"[ParameterRun] k_min={k_min}  s_min={s_min}  gamma={gamma}: "
            f"every node is its own community ({n_comm}/{n_nodes}), discarding."
        )
        return RunResult(
            k_min=k_min, s_min=s_min, gamma=gamma,
            network=net, x=0.0, y=0.0, z=0.0, fitness=0.0,
        )

    fe = FitnessEvaluation(net)
    F = fe.evaluate()
    return RunResult(
        k_min=k_min,
        s_min=s_min,
        gamma=gamma,
        network=net,
        x=fe.x,
        y=fe.y,
        z=fe.z,
        fitness=F,
    )
