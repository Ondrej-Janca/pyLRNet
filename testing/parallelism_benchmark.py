import numpy as np
import time
from joblib import Parallel, delayed
from numba import njit, prange
from numba.typed import List
import pandas as pd

from lrnet_numpy_fast import (
    calculate_local_significance,
    calculate_local_representativeness,
    construct_edges,
    execute_lrnet as execute_lrnet_original
)

# --- Parallel Helpers ---
def find_neighbors_parallel(i, sim_row, local_degree, local_representativeness):
    k = int(round(local_representativeness[i] * local_degree[i]))
    if k <= 0:
        return []
    top_k_indices = np.argsort(sim_row)[-k:][::-1]
    return top_k_indices.tolist()

@njit(parallel=True)
def find_neighbors_numba(similarity_matrix, local_degree, local_representativeness):
    n = similarity_matrix.shape[0]
    result = List()
    for _ in range(n):
        result.append(List.empty_list(np.int64))

    for i in prange(n):
        k = int(round(local_representativeness[i] * local_degree[i]))
        if k <= 0:
            continue
        sim_row = similarity_matrix[i]
        top_k_indices = np.argsort(sim_row)[-k:][::-1]

        temp_list = List()
        for x in top_k_indices:
            temp_list.append(x)
        result[i] = temp_list

    return result

# --- Parallel Variants ---
def execute_lrnet_joblib(similarity_matrix, similarity_threshold=0):
    local_significance = calculate_local_significance(similarity_matrix)
    local_degree, local_representativeness = calculate_local_representativeness(
        similarity_matrix, local_significance, threshold=similarity_threshold
    )
    n = similarity_matrix.shape[0]
    representative_neighbors = Parallel(n_jobs=-1)(
        delayed(find_neighbors_parallel)(i, similarity_matrix[i], local_degree, local_representativeness)
        for i in range(n)
    )
    edges = construct_edges(representative_neighbors)
    return edges

def execute_lrnet_numba(similarity_matrix, similarity_threshold=0):
    local_significance = calculate_local_significance(similarity_matrix)
    local_degree, local_representativeness = calculate_local_representativeness(
        similarity_matrix, local_significance, threshold=similarity_threshold
    )
    representative_neighbors = find_neighbors_numba(similarity_matrix, local_degree, local_representativeness)
    edges = construct_edges(representative_neighbors)
    return edges

# --- Benchmark Setup ---
def generate_similarity_matrix(n, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.random((n, n))
    np.fill_diagonal(matrix, 1.0)
    return matrix

def benchmark_all(sizes):
    results = []
    for n in sizes:
        matrix = generate_similarity_matrix(n)

        start = time.perf_counter()
        _ = execute_lrnet_original(matrix)
        end = time.perf_counter()
        t_orig = end - start

        start = time.perf_counter()
        _ = execute_lrnet_joblib(matrix)
        end = time.perf_counter()
        t_joblib = end - start

        start = time.perf_counter()
        _ = execute_lrnet_numba(matrix)
        end = time.perf_counter()
        t_numba = end - start

        results.append((n, t_orig, t_joblib, t_numba))
        print(f"Done {n} nodes → Original: {t_orig:.4f}s, Joblib: {t_joblib:.4f}s, Numba: {t_numba:.4f}s")

    return pd.DataFrame(results, columns=["Num Nodes", "Original (s)", "Joblib (s)", "Numba (s)"])

# --- Run it
if __name__ == "__main__":
    sizes = [1, 10, 100, 200, 500, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000, 30000, 50000]
    df = benchmark_all(sizes)
    df.to_csv("lrnet_benchmark_results.csv", index=False)
    print(df)
