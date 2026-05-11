import numpy as np
import inspect
import LRNet.similarity_measures as measures
from pathlib import Path
from typing import Optional
from numba import njit, prange
from numba.typed import List
from LRNet.io.data_loader import DataLoader

# parallel nearest neighbors search function (must be a function, not a method!)
@njit(parallel=True)
def find_neighbors_parallel(similarity_matrix, local_degree, local_representativeness,
                            minimum_nearest_neighbors=2, gamma=1.0):
    n = similarity_matrix.shape[0]
    result = List()
    for _ in range(n):
        result.append(List.empty_list(np.int64))

    for i in prange(n):
        # skip outliers (no similar neighbors or not significant to others)
        if local_degree[i] <= 0 or local_representativeness[i] <= 0:
            continue

        k = int(round(local_representativeness[i] * local_degree[i] * gamma))
        k = max(k, minimum_nearest_neighbors)
        k = min(k, int(local_degree[i]))

        sim_row = similarity_matrix[i]
        top_k_indices = np.argsort(sim_row)[-k:][::-1]

        temp_list = List()
        for x in top_k_indices:
            temp_list.append(x)
        result[i] = temp_list

    return result


class LRNet:
    """
        A network structure for managing data and computing similarity matrices
        using various similarity or distance measures. Self-similarity is excluded by default.

        Attributes:
            numeric_data (np.ndarray): The dataset as a 2D NumPy array of shape (n_samples, n_features).
            similarity_matrix (np.ndarray): The computed similarity matrix.

        Methods:
            calculate_similarity(measure: str, **kwargs) -> np.ndarray:
                Computes the similarity matrix based on the selected similarity measure.

                Parameters:
                    measure (str): The name of the similarity or distance measure to apply. Supported values:

                        - "gaussian" — Gaussian kernel similarity. Kwarg 'sigma' (float, default=1.0) controls the width of the Gaussian kernel
                        - "cosine" — Cosine similarity
                        - "improved_sqrt_cosine" — Improved sqrt of cosine similarity. Kwarg strict (bool, default=True): If True, mask division-by-zero cases. If False, uses epsilon for stability.
                        - "balanced" — Geometric mean of Euclidean and Cosine similarities
                        - "jaccard" — Jaccard similarity (intersection/union). Kwargs strict (bool, default=True): If True, mask zero-union cases. If False, adds epsilon for numerical safety.
                        - "tanimoto" — Tanimoto similarity (generalization of Jaccard for real vectors)
                        - "gower" — Gower similarity (normalized absolute differences)
                        - "pearson" — Pearson correlation
                        - "positive_pearson" — Absolute value of Pearson correlation
                        - "reverse_positive_pearson" — 1 - absolute Pearson correlation
                        - "spearman" — Spearman correlation (ranked Pearson)
                        - "positive_spearman" — Absolute Spearman correlation
                        - "reverse_positive_spearman" — 1 - absolute Spearman correlation

                Returns:
                    np.ndarray: A 2D similarity matrix of shape (n_samples, n_samples).

                Raises:
                    ValueError: If an unknown similarity measure name is provided.
        """
    def __init__(self):
        self.datafile_path: Optional[Path] = None
        self.data_frame = None
        self.label_data = None
        self.numeric_data = None
        self.data_column_names = None
        self.network = None
        self.similarity_matrix = None
        self.__local_significance = None
        self.__local_degree = None
        self.__local_representativeness = None
        self.__representative_neighbors = None
        self.__edges = None

    @property
    def local_significance(self):
        if self.__local_significance is None:
            raise RuntimeError("To access LRNet result values,"
                               " you must first execute the algorithm using LRNet.execute() ")
        else:
            return self.__local_significance

    @property
    def local_degree(self):
        if self.__local_degree is None:
            raise RuntimeError("To access LRNet result values,"
                               " you must first execute the algorithm using LRNet.execute() ")
        else:
            return self.__local_degree

    @property
    def local_representativeness(self):
        if self.__local_representativeness is None:
            raise RuntimeError("To access LRNet result values,"
                               " you must first execute the algorithm using LRNet.execute() ")
        else:
            return self.__local_representativeness

    @property
    def representative_neighbors(self):
        if self.__representative_neighbors is None:
            raise RuntimeError("To access LRNet result values,"
                               " you must first execute the algorithm using LRNet.execute() ")
        else:
            return self.__representative_neighbors

    @property
    def edges(self):
        if self.__edges is None:
            raise RuntimeError("To access LRNet result values,"
                               " you must first execute the algorithm using LRNet.execute() ")
        else:
            return self.__edges

    def load_data(self, file_path: str | Path,
                  sheet_index: int = None,
                  label_columns: list[str | int] | None = None,
                  numeric_columns: list[str | int] | None = None,
                  scale_data = False,
                  normalize_data = False,
                  impute_missing: bool = False,
                  imputation_strategy: str = "mean"):
        """
        Loads a dataset from a CSV or Excel file and stores:

        - self.data_frame: the full original DataFrame (all columns)
        - self.label_data: DataFrame of label columns only (empty if none declared)
        - self.numeric_data: NumPy ndarray with numeric-only values, optionally imputed
        - self.data_column_names: list of column names used in numeric_data

        Label columns must be declared explicitly via label_columns. All other columns are
        expected to be numeric; non-numeric, non-NaN values raise a ValueError with the
        offending row and column.

        Parameters:
            file_path: Path to the dataset file (.csv or .xlsx).
            sheet_index: Sheet index for Excel files.
            label_columns: Column names to treat as labels (excluded from numeric data).
            scale_data: Rescale each numeric feature to [0, 1].
            normalize_data: Divide each row vector by its maximum.
            impute_missing: If True, fill NaNs in numeric columns.
            imputation_strategy: 'mean', 'median', or 'zero'.
        """
        (self.data_frame,
         self.label_data,
         self.numeric_data,
         self.data_column_names,
         self.datafile_path) = DataLoader.load_data(
            file_path=file_path, sheet_index=sheet_index,
            label_columns=label_columns, numeric_columns=numeric_columns,
            scale_data=scale_data, normalize_data=normalize_data,
            impute_missing=impute_missing, imputation_strategy=imputation_strategy)

    def calculate_similarity(self, measure="gaussian", exclude_self_similarity=True, **kwargs):
        """
        Calculates a similarity matrix for the loaded data. Implemented similarity measures include:
            - "gaussian" (default) — Gaussian kernel similarity. Kwarg 'sigma' (float, default=1.0) controls the width of the Gaussian kernel
            - "cosine" — Cosine similarity
            - "improved_sqrt_cosine" — Improved sqrt of cosine similarity. Kwarg strict (bool, default=True): If True, mask division-by-zero cases. If False, uses epsilon for stability.
            - "balanced" — Geometric mean of Euclidean and Cosine similarities
            - "jaccard" — Jaccard similarity (intersection/union). Kwargs strict (bool, default=True): If True, mask zero-union cases. If False, adds epsilon for numerical safety.
            - "tanimoto" — Tanimoto similarity (generalization of Jaccard for real vectors)
            - "gower" — Gower similarity (normalized absolute differences)
            - "pearson" — Pearson correlation
            - "positive_pearson" — Absolute value of Pearson correlation
            - "reverse_positive_pearson" — 1 - absolute Pearson correlation
            - "spearman" — Spearman correlation (ranked Pearson)
            - "positive_spearman" — Absolute Spearman correlation
            - "reverse_positive_spearman" — 1 - absolute Spearman correlation

        :param measure: name of measure to use
        :param exclude_self_similarity: set False to include self-similarity of nodes.
        :param kwargs: sigma (gaussian), strict (improved_sqrt_cosine, jaccard).
        """
        fn_name = f"[{self.__class__.__name__}.{inspect.currentframe().f_code.co_name}] "

        if self.numeric_data is None:
            raise RuntimeError(f"{fn_name}To calculate similarity matrix, you must first load data.")

        match measure.lower():
            case "gaussian":
                self.similarity_matrix = measures.GaussianKernel.calculate(self.numeric_data, **kwargs)
            case "cosine":
                self.similarity_matrix = measures.CosineSimilarity.calculate(self.numeric_data)
            case "improved_sqrt_cosine":
                self.similarity_matrix = measures.ImprovedSqrtCosineSimilarity.calculate(self.numeric_data, **kwargs)
            case "balanced":
                self.similarity_matrix = measures.BalancedSimilarity.calculate(self.numeric_data)
            case "jaccard":
                self.similarity_matrix = measures.JaccardSimilarity.calculate(self.numeric_data, **kwargs)
            case "tanimoto":
                self.similarity_matrix = measures.TanimotoSimilarity.calculate(self.numeric_data)
            case "gower":
                self.similarity_matrix = measures.GowerSimilarity.calculate(self.numeric_data)
            case "pearson":
                self.similarity_matrix = measures.PearsonCorrelation.calculate(self.numeric_data)
            case "positive_pearson":
                self.similarity_matrix = measures.PositivePearsonCorrelation.calculate(self.numeric_data)
            case "reverse_positive_pearson":
                self.similarity_matrix = measures.ReversePositivePearsonCorrelation.calculate(self.numeric_data)
            case "spearman":
                self.similarity_matrix = measures.SpearmanCorrelation.calculate(self.numeric_data)
            case "positive_spearman":
                self.similarity_matrix = measures.PositiveSpearmanCorrelation.calculate(self.numeric_data)
            case "reverse_positive_spearman":
                self.similarity_matrix = measures.ReversePositiveSpearmanCorrelation.calculate(self.numeric_data)
            case _:
                raise ValueError(f"{fn_name}Unknown similarity measure: {measure}")

        if exclude_self_similarity:
            np.fill_diagonal(self.similarity_matrix, -np.inf)  # exclude self-similarity of nodes

    def _calculate_local_significance(self):
        n = self.similarity_matrix.shape[0]  # number of nodes

        # initialize an array of size n to store values for individual data points
        local_significance = np.zeros(n, dtype=int)

        # get an array of maximum similarities for individual nodes
        max_similarities = np.max(self.similarity_matrix, axis=1)

        # iterate over nodes and give +1 to their nearest neighbor(s)
        for i in range(n):
            nearest_neighbor_indices = np.where(self.similarity_matrix[i] == max_similarities[i])[0]
            local_significance[nearest_neighbor_indices] += 1

        return local_significance

    def _calculate_local_representativeness(self, local_significance, threshold=0):
        n = self.similarity_matrix.shape[0]  # number of nodes
        local_representativeness = np.zeros(n)  # initialize an array

        # array of nodes' local degrees (number of neighbors, that is number of similarities above threshold)
        local_degree = np.sum(self.similarity_matrix > threshold, axis=1)

        nonzero = (local_degree > 0) & (local_significance > 0)  # a 1D mask for the two conditions
        x_base = np.ones(n)
        x_base[nonzero] = np.power(1 + local_degree[nonzero], 1 / local_significance[nonzero])
        local_representativeness[nonzero] = 1 / x_base[nonzero]

        return local_degree, local_representativeness

    def _find_representative_neighbors(self, local_degree, local_representativeness,
                                       minimum_nearest_neighbors=2, gamma=1.0):
        n = self.similarity_matrix.shape[0]
        # decide if parallelism will be used (n >= 500)
        if n >= 500:
            typed_list_result = find_neighbors_parallel(
                similarity_matrix=self.similarity_matrix,
                local_degree=local_degree,
                local_representativeness=local_representativeness,
                minimum_nearest_neighbors=minimum_nearest_neighbors,
                gamma=gamma)
            return [list(inner) for inner in typed_list_result] # cast to python list[list[int]]

        representative_neighbors = [[] for _ in range(n)]

        for i in range(n):
            # skip outliers (no similar neighbors or not significant to others)
            if local_degree[i] <= 0 or local_representativeness[i] <= 0:
                continue

            k = int(round(local_representativeness[i] * local_degree[i] * gamma))
            k = max(k, minimum_nearest_neighbors)
            k = min(k, int(local_degree[i]))

            similarity_row = self.similarity_matrix[i]
            top_k_unsorted = np.argpartition(similarity_row, -k)[-k:]  # get only k largest elements (unsorted)
            top_k_indices = top_k_unsorted[np.argsort(similarity_row[top_k_unsorted])[::-1]] # get indices of k most similar nodes (sorted by descending similarity)
            representative_neighbors[i] = [int(idx) for idx in top_k_indices] # cast to python int

        return representative_neighbors

    def _construct_edges(self, representative_neighbors):
        """
        Create a dictionary of edges between data objects and their representative neighbors.
        Keys are tuples of indexes (a, b) (in ascending order), values are weights between objects at these indexes.
        :param representative_neighbors (List): list of lists of indexes of representative neighbors
        :return:
        """
        edges = {}
        for i, neighbors in enumerate(representative_neighbors):
            for j in neighbors:
                if i == j:
                    continue  # Skip self-loops
                a, b = min(i, j), max(i, j)  # Ensure undirected edge format
                if (a, b) not in edges:
                    weight = float(self.similarity_matrix[a, b])
                    edges[(a, b)] = weight
        return [(i, j, weight) for (i, j), weight in edges.items()]

    def execute(self, s_min: float = 0, k_min: int = 2, gamma: float = 1.0):
        self.__local_significance = self._calculate_local_significance()
        self.__local_degree, self.__local_representativeness = self._calculate_local_representativeness(
            self.__local_significance,
            threshold=s_min)
        self.__representative_neighbors = self._find_representative_neighbors(
            self.__local_degree,
            self.__local_representativeness,
            minimum_nearest_neighbors=k_min,
            gamma=gamma)
        self.__edges = self._construct_edges(self.__representative_neighbors)

    def run(self,
            datafile_path: str | Path,
            load_impute_missing=True,
            load_imputation_strategy="mean",
            similarity_measure='gaussian'
            ):
        datafile_path = Path(datafile_path)
        self.load_data(file_path=datafile_path,
                       impute_missing=load_impute_missing,
                       imputation_strategy=load_imputation_strategy)
        self.calculate_similarity(measure=similarity_measure)
        self.execute()