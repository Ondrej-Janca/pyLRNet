import random
from dataclasses import dataclass

from LRNet.LRNet import LRNet
from bi_LRNet.parameter_run import RunResult, evaluate_run


@dataclass
class BioCandidate:
    """One candidate in the bio-inspired optimizer, including GA metadata."""
    result: RunResult
    candidate_type: str  # 'random' | 'elite' | 'mutant' | 'immigrant'
    generation: int       # generation in which this candidate was first created


class BioInspiredOptimizer:
    """
    Genetic algorithm optimizing k_min (int) and τ / s_min (float in [0, 1]).

    Requires an LRNet instance with data loaded and similarity matrix computed.
    gamma is fixed for the entire run and not optimized.
    """

    _N_IMMIGRANTS_BASE: int = 2   # fixed, not user-adjustable
    _MAX_RESEED_ATTEMPTS: int = 50

    def __init__(
        self,
        lrnet: LRNet,
        gamma: float = 1.0,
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
        handle_nans_as: str = "numeric",
        nan_replacement: float = -1,
    ):
        if not (0 < sigma_tau <= 0.3):
            raise ValueError(f"sigma_tau must be in (0, 0.3], got {sigma_tau}")
        if annealing and sigma_tau_min >= sigma_tau:
            raise ValueError(
                f"sigma_tau_min ({sigma_tau_min}) must be < sigma_tau ({sigma_tau}) when annealing is on"
            )
        if k_min_lower > k_min_upper:
            raise ValueError(f"k_min_lower ({k_min_lower}) must be <= k_min_upper ({k_min_upper})")

        self.lrnet = lrnet
        self.gamma = gamma
        self.handle_nans_as = handle_nans_as
        self.nan_replacement = nan_replacement
        self.pop_size = pop_size
        self.n_elites = n_elites if n_elites is not None else max(1, int(0.25 * pop_size + 0.5))
        self.n_mutants = pop_size - self.n_elites - self._N_IMMIGRANTS_BASE

        if self.n_mutants < 0:
            raise ValueError(
                f"pop_size ({pop_size}) too small for n_elites ({self.n_elites}) "
                f"and n_immigrants_base ({self._N_IMMIGRANTS_BASE}). Increase pop_size or reduce n_elites."
            )

        self.min_generations = min_generations
        self.max_generations = max_generations
        self.elite_fitness_threshold = elite_fitness_threshold
        self.improvement_threshold = improvement_threshold
        self.k_min_lower = k_min_lower
        self.k_min_upper = k_min_upper
        self.p_mutate_k_min = p_mutate_k_min
        self.p_mutate_tau = p_mutate_tau
        self.sigma_tau = sigma_tau
        self.annealing = annealing
        self.sigma_tau_min = sigma_tau_min
        self.diversity_guard = diversity_guard
        self.diversity_multiplier = diversity_multiplier

        # (k_min, tau, fitness) for every evaluated candidate
        self._history: list[tuple[int, float, float]] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sigma(self, generation: int) -> float:
        """τ mutation std dev for the given generation (with optional linear annealing)."""
        if not self.annealing:
            return self.sigma_tau
        progress = (generation - 1) / max(self.max_generations - 1, 1)
        return self.sigma_tau - (self.sigma_tau - self.sigma_tau_min) * progress

    def _is_too_close(self, k_min: int, tau: float, generation: int) -> bool:
        """
        True if (k_min, tau) is too close to any historical candidate.

        Without diversity guard: exact match (int equality + float near-equality).
        With diversity guard: proximity match — ALL dimensions within
            multiplier × step simultaneously (AND logic).
        """
        sigma = self._sigma(generation)
        for hk, ht, _ in self._history:
            if self.diversity_guard:
                k_close = abs(k_min - hk) < self.diversity_multiplier
                tau_close = abs(tau - ht) < self.diversity_multiplier * sigma
            else:
                k_close = k_min == hk
                tau_close = abs(tau - ht) < 1e-9
            if k_close and tau_close:
                return True
        return False

    def _random_params(self) -> tuple[int, float]:
        return random.randint(self.k_min_lower, self.k_min_upper), random.random()

    def _try_new_immigrant(self, generation: int) -> tuple[int, float] | None:
        """
        Sample random parameters not too close to any historical candidate.
        Returns None after _MAX_RESEED_ATTEMPTS consecutive failures.
        """
        for _ in range(self._MAX_RESEED_ATTEMPTS):
            k, tau = self._random_params()
            if not self._is_too_close(k, tau, generation):
                return k, tau
        return None

    def _mutate(self, k_min: int, tau: float, generation: int) -> tuple[int, float]:
        """Independently mutate each parameter with its configured probability."""
        sigma = self._sigma(generation)
        new_k = k_min
        if random.random() < self.p_mutate_k_min:
            new_k = max(self.k_min_lower,
                        min(self.k_min_upper, k_min + random.choice([-1, 1])))
        new_tau = tau
        if random.random() < self.p_mutate_tau:
            new_tau = max(0.0, min(1.0, tau + random.gauss(0, sigma)))
        return new_k, new_tau

    def _evaluate(self, k_min: int, tau: float) -> RunResult:
        result = evaluate_run(
            self.lrnet, k_min=k_min, s_min=tau, gamma=self.gamma,
            handle_nans_as=self.handle_nans_as, nan_replacement=self.nan_replacement,
        )
        self._history.append((k_min, tau, result.fitness))
        return result

    def _print_generation_table(self, generation: int, population: list[BioCandidate]) -> None:
        sorted_pop = sorted(population, key=lambda c: c.result.fitness, reverse=True)
        type_w = max(len("Type"), max(len(c.candidate_type) for c in sorted_pop))
        rank_w = len(str(len(sorted_pop)))

        print(f"\n--- Generation {generation} "
              f"(σ_τ={self._sigma(generation):.4f}) ---")
        header = (f"  {'#':>{rank_w}}  {'Type':<{type_w}}  {'Origin':>6}  "
                  f"{'k_min':>5}  {'τ':>6}  {'Fitness':>8}  {'Comm':>4}  {'Edges':>5}")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for rank, c in enumerate(sorted_pop, 1):
            r = c.result
            n_comm = len(r.network.communities) if r.network.communities else 0
            print(f"  {rank:>{rank_w}}  {c.candidate_type:<{type_w}}  "
                  f"{c.generation:>6}  {r.k_min:>5}  {r.s_min:>6.3f}  "
                  f"{r.fitness:>8.4f}  {n_comm:>4}  {r.network.graph.number_of_edges():>5}")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> list[BioCandidate]:
        """
        Run the genetic algorithm.

        Returns all evaluated candidates across all generations sorted by
        fitness descending. The best overall result is at index 0.
        """
        population: list[BioCandidate] = []
        all_evaluated: list[BioCandidate] = []
        best_per_gen: list[float] = []

        print(
            f"[BioInspired] Starting — pop={self.pop_size}  elites={self.n_elites}  "
            f"immigrants={self._N_IMMIGRANTS_BASE}  mutants={self.n_mutants}  "
            f"gamma={self.gamma}  "
            f"annealing={'on' if self.annealing else 'off'}  "
            f"diversity_guard={'on' if self.diversity_guard else 'off'}"
        )

        for gen in range(1, self.max_generations + 1):

            # ── Generation 1: seed entirely with random candidates ──────
            if gen == 1:
                new_candidates: list[BioCandidate] = []
                while len(new_candidates) < self.pop_size:
                    params = self._try_new_immigrant(gen)
                    if params is None:
                        print("[BioInspired] Parameter space exhausted during initial seeding. Stopping.")
                        break
                    result = self._evaluate(*params)
                    new_candidates.append(
                        BioCandidate(result=result, candidate_type="random", generation=gen)
                    )
                population = new_candidates
                all_evaluated.extend(population)

            # ── Subsequent generations ──────────────────────────────────
            else:
                sorted_prev = sorted(population, key=lambda c: c.result.fitness, reverse=True)

                # Elites
                surviving_elites: list[BioCandidate] = []
                n_replaced = 0
                for c in sorted_prev[:self.n_elites]:
                    if c.result.fitness >= self.elite_fitness_threshold:
                        surviving_elites.append(
                            BioCandidate(result=c.result, candidate_type="elite",
                                         generation=c.generation)
                        )
                    else:
                        n_replaced += 1

                # Immigrants (base + replacements for discarded elites)
                immigrants: list[BioCandidate] = []
                for _ in range(self._N_IMMIGRANTS_BASE + n_replaced):
                    params = self._try_new_immigrant(gen)
                    if params is None:
                        print(
                            f"[BioInspired] Parameter space exhausted at generation {gen}. "
                            "Returning best results so far."
                        )
                        self._print_generation_table(gen, surviving_elites + immigrants)
                        all_evaluated.extend(immigrants)
                        return sorted(all_evaluated, key=lambda c: c.result.fitness, reverse=True)
                    result = self._evaluate(*params)
                    candidate = BioCandidate(result=result, candidate_type="immigrant", generation=gen)
                    immigrants.append(candidate)
                    all_evaluated.append(candidate)

                # Mutants (derived from surviving elites; fall back to immigrants if none)
                mutants: list[BioCandidate] = []
                if surviving_elites:
                    for _ in range(self.n_mutants):
                        source = random.choice(surviving_elites)
                        k, tau = self._mutate(source.result.k_min, source.result.s_min, gen)
                        result = self._evaluate(k, tau)
                        candidate = BioCandidate(result=result, candidate_type="mutant", generation=gen)
                        mutants.append(candidate)
                        all_evaluated.append(candidate)
                else:
                    print(
                        f"[BioInspired] No elites survived fitness threshold at generation {gen}. "
                        "Filling mutant slots with immigrants."
                    )
                    for _ in range(self.n_mutants):
                        params = self._try_new_immigrant(gen)
                        if params is None:
                            print(f"[BioInspired] Parameter space exhausted at generation {gen}.")
                            break
                        result = self._evaluate(*params)
                        candidate = BioCandidate(result=result, candidate_type="immigrant", generation=gen)
                        mutants.append(candidate)
                        all_evaluated.append(candidate)

                population = surviving_elites + immigrants + mutants

            # ── Per-generation bookkeeping ──────────────────────────────
            self._print_generation_table(gen, population)

            gen_best = max(c.result.fitness for c in population)
            all_time_best = max(best_per_gen[-1], gen_best) if best_per_gen else gen_best
            best_per_gen.append(all_time_best)

            # ── Stopping check ──────────────────────────────────────────
            if gen >= self.min_generations and len(best_per_gen) >= 2:
                improvement = best_per_gen[-1] - best_per_gen[-2]
                if improvement < self.improvement_threshold:
                    print(
                        f"\n[BioInspired] Converged at generation {gen}  "
                        f"(Δbest={improvement:.6f} < {self.improvement_threshold})"
                    )
                    break

            if gen == self.max_generations:
                print(f"\n[BioInspired] Maximum generations ({self.max_generations}) reached.")

        return sorted(all_evaluated, key=lambda c: c.result.fitness, reverse=True)
