import numpy as np


def calculate_local_significance(similarity_matrix):
    n = similarity_matrix.shape[0]
    local_significance = np.zeros(n, dtype=int)
    max_similarities = np.max(similarity_matrix, axis=1)

    for i in range(n):
        nearest_indices = np.where(similarity_matrix[i] == max_similarities[i])[0]
        local_significance[nearest_indices] += 1

    return local_significance


def calculate_local_representativeness(similarity_matrix, local_significance, threshold=0):
    n = similarity_matrix.shape[0]
    local_degree = np.sum(similarity_matrix > threshold, axis=1)
    local_representativeness = np.zeros(n)

    nonzero = (local_degree > 0) & (local_significance > 0)
    x_base = np.ones(n)
    x_base[nonzero] = np.power(1 + local_degree[nonzero], 1 / local_significance[nonzero])
    local_representativeness[nonzero] = 1 / x_base[nonzero]

    return local_degree, local_representativeness


def find_representative_neighbors(similarity_matrix, local_degree, local_representativeness):
    n = similarity_matrix.shape[0]
    representative_neighbors = [[] for _ in range(n)]

    for i in range(n):
        k = int(round(local_representativeness[i] * local_degree[i]))
        if k <= 0:
            continue
        sim_row = similarity_matrix[i]
        top_k_indices = np.argsort(sim_row)[-k:][::-1]  # get k largest values
        representative_neighbors[i] = top_k_indices.tolist()

    return representative_neighbors


def construct_edges(representative_neighbors):
    edges = set()
    for i, neighbors in enumerate(representative_neighbors):
        for j in neighbors:
            if (j, i) not in edges:  # undirected edge
                edges.add((i, j))
    return edges


def execute_lrnet(similarity_matrix, similarity_threshold=0):
    local_significance = calculate_local_significance(similarity_matrix)
    local_degree, local_representativeness = calculate_local_representativeness(
        similarity_matrix, local_significance, threshold=similarity_threshold
    )
    representative_neighbors = find_representative_neighbors(
        similarity_matrix, local_degree, local_representativeness
    )
    edges = construct_edges(representative_neighbors)

    return {
        'local_significance': local_significance,
        'local_degree': local_degree,
        'local_representativeness': local_representativeness,
        'representative_neighbors': representative_neighbors,
        'edges': edges
    }
