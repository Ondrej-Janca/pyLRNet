from abc import ABC, abstractmethod
import numpy as np
from scipy.stats import rankdata


class SimilarityMeasure(ABC):
    vectorized = False

    @staticmethod
    @abstractmethod
    def calculate(*args, **kwargs) -> float:
        pass


class EuclideanDistance(SimilarityMeasure):
    """Vectorized implementation of Euclidean distance matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes a Euclidean distance matrix for a dataset.
        Utilizes NumPy vectorized operations.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with cosine similarities.
        """

        squared_norms = np.sum(data ** 2, axis=1).reshape(-1, 1)

        # Using the identity: (A-B)^2 = A^2 + B^2 - 2AB
        distances_squared = squared_norms + squared_norms.T - 2 * np.dot(data, data.T)

        # Correct for negatives due to floating point rounding error
        distances_squared = np.maximum(distances_squared, 0.0)

        distance_matrix = np.sqrt(distances_squared)

        return distance_matrix


class GaussianKernel(SimilarityMeasure):
    """Vectorized implementation of Gaussian kernel similarity matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """
        Computes a Gaussian kernel similarity matrix for a dataset.
        Utilizes NumPy vectorized operations.

        :param data: A 2D array of shape (n_samples, n_features).
        :param sigma: The sigma (width) parameter for the Gaussian kernel.
        :return: A 2D similarity matrix of shape (n_samples, n_samples).
        """
        # Compute squared Euclidean distance matrix
        squared_norms = np.sum(data ** 2, axis=1, keepdims=True)
        distances_squared = squared_norms - 2 * np.dot(data, data.T) + squared_norms.T

        # Apply Gaussian kernel
        similarity_matrix = np.exp(-distances_squared / (2 * sigma ** 2))

        return similarity_matrix


class CosineSimilarity(SimilarityMeasure):
    """Vectorized implementation of cosine similarity matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes a cosine similarity matrix for a dataset.
        Utilizes NumPy vectorized operations.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with cosine similarities.
        """
        # Normalize each vector to unit length
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        normalized_data = data / norms  # shape: (n_samples, n_features)

        # Compute cosine similarity as dot product of normalized vectors
        similarity_matrix = np.dot(normalized_data, normalized_data.T)  # shape: (n_samples, n_samples)

        return similarity_matrix


class ImprovedSqrtCosineSimilarity(SimilarityMeasure):
    """Vectorized implementation of improved square root cosine similarity matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray, strict: bool = True) -> np.ndarray:
        """
        Computes the improved square root cosine similarity matrix for a dataset using vectorized operations.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :param strict: Switches between strict and fast mode. If True, handles division-by-zero explicitly
        by masking. If False, small number rounding error correction is done by adding 1e-10 to all values.
        :return: A 2D NumPy array with improved sqrt cosine similarities.
        """
        dot_products = np.dot(data, data.T)  # shape: (n_samples, n_samples)
        norms = np.linalg.norm(data, axis=1)  # L2 norms in shape: (n_samples,)
        norm_matrix = np.outer(norms, norms)  # shape: (n_samples, n_samples)

        if strict:
            similarity_matrix = np.zeros_like(dot_products)
            valid_mask = norm_matrix != 0
            similarity_matrix[valid_mask] = dot_products[valid_mask] / norm_matrix[valid_mask]
        else:
            similarity_matrix = dot_products / (norm_matrix + 1e-10)

        improved_sqrt_cos_sim = np.sqrt(similarity_matrix)
        return improved_sqrt_cos_sim


class BalancedSimilarity(SimilarityMeasure):
    """Vectorized implementation of balanced similarity."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes a balanced similarity matrix, combining Euclidean and Cosine similarities.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples).
        """

        # ----- Cosine similarity -----
        norms = np.linalg.norm(data, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)  # Avoid division by zero
        normalized_data = data / norms
        cosine_sim = np.dot(normalized_data, normalized_data.T)  # (n_samples, n_samples)

        # ----- Euclidean similarity (as exp(-distance)) -----
        sum_squared = np.sum(np.square(data), axis=1, keepdims=True)
        dists_squared = sum_squared - 2 * np.dot(data, data.T) + sum_squared.T
        dists_squared = np.maximum(dists_squared, 0.0)  # Numerical stability
        euclidean_sim = np.exp(-np.sqrt(dists_squared))  # Higher similarity for closer points

        # ----- Combine -----
        balanced_sim = np.sqrt(euclidean_sim * cosine_sim)

        return balanced_sim


class JaccardSimilarity(SimilarityMeasure):
    """Vectorized implementation of Jaccard similarity matrix calculation."""

    @staticmethod
    def calculate(data: np.ndarray, strict: bool = True) -> np.ndarray:
        """
        Computes a Jaccard similarity matrix for a dataset.

        :param data: 2D NumPy array of shape (n_samples, n_features).
        :param strict: Switches between strict and fast mode. If True, handles division-by-zero explicitly
        by masking. If False, small number rounding error correction is done by adding 1e-10 to all values.
        :return: 2D NumPy array of shape (n_samples, n_samples) with Jaccard similarities.
        """

        data_exp_1 = np.expand_dims(data, axis=1)  # shape: (n, 1, f)
        data_exp_2 = np.expand_dims(data, axis=0)  # shape: (1, n, f)

        intersections = np.sum(np.minimum(data_exp_1, data_exp_2), axis=2)
        unions = np.sum(np.maximum(data_exp_1, data_exp_2), axis=2)

        if strict:
            similarity_matrix = np.zeros_like(intersections)
            nonzero_union_mask = unions != 0
            similarity_matrix[nonzero_union_mask] = (
                intersections[nonzero_union_mask] / unions[nonzero_union_mask]
            )
        else:
            similarity_matrix = intersections / (unions + 1e-10)

        return similarity_matrix


class TanimotoSimilarity(SimilarityMeasure):
    """Vectorized implementation of Tanimoto similarity matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes the Tanimoto similarity matrix for a dataset.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with Tanimoto similarities.
        """
        squared_norms = np.sum(data ** 2, axis=1).reshape(-1, 1)
        dot_product = np.dot(data, data.T)
        similarity_matrix = dot_product / (squared_norms + squared_norms.T - dot_product)

        return similarity_matrix


class GowerSimilarity(SimilarityMeasure):
    """Vectorized implementation of Gower similarity matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes the Gower similarity matrix for a dataset.
        Utilizes NumPy vectorized operations.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with Gower similarities.
        """
        abs_diff = np.abs(data[:, np.newaxis] - data) # pairwise absolute differences between vectors
        sum_vec = data[:, np.newaxis] + data
        gower_sim_matrix = np.sum(abs_diff / np.maximum(sum_vec, 1e-10), axis=2)

        return gower_sim_matrix


class PearsonCorrelation(SimilarityMeasure):
    """Vectorized implementation of Pearson correlation matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes the Pearson correlation matrix for a dataset.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with Pearson correlations.
        """
        # Compute the Pearson correlation matrix
        correlation_matrix = np.corrcoef(data, rowvar=False)

        return correlation_matrix


class PositivePearsonCorrelation(SimilarityMeasure):
    """Vectorized implementation of Positive Pearson correlation matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes the Positive Pearson correlation matrix for a dataset.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with Pearson correlations.
        """
        correlation_matrix = np.corrcoef(data, rowvar=False)
        positive_correlation_matrix = np.abs(correlation_matrix)

        return positive_correlation_matrix


class ReversePositivePearsonCorrelation(SimilarityMeasure):
    """Vectorized implementation of reverse positive Pearson correlation matrix calculation."""
    vectorized = True

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        """
        Computes the reverse positive Pearson correlation matrix for a dataset.

        :param data: A 2D NumPy array of shape (n_samples, n_features).
        :return: A 2D NumPy array of shape (n_samples, n_samples) with reverse Pearson correlations.
        """
        correlation_matrix = np.corrcoef(data, rowvar=False)
        reverse_correlation_matrix = 1 - np.abs(correlation_matrix)

        return reverse_correlation_matrix


class SpearmanCorrelation(SimilarityMeasure):
    """Vectorized implementation of Spearman correlation matrix calculation."""
    vectorized = True

    @staticmethod
    def _postprocess_similarity(similarity_matrix: np.ndarray) -> np.ndarray:
        """A hook method to allow subclasses to modify the similarity matrix."""
        return similarity_matrix  # standard Spearman

    @staticmethod
    def calculate(data: np.ndarray) -> np.ndarray:
        # Step 1: Rank data
        ranked_data = np.apply_along_axis(rankdata, axis=1, arr=data)

        # Step 2: Center
        ranked_data -= np.mean(ranked_data, axis=1, keepdims=True)

        # Step 3: Normalize
        norms = np.linalg.norm(ranked_data, axis=1, keepdims=True)
        normalized_data = ranked_data / norms

        # Step 4: Cosine similarity = Spearman correlation
        similarity_matrix = np.dot(normalized_data, normalized_data.T)

        # Step 5: Apply variant transformation
        return SpearmanCorrelation._postprocess_similarity(similarity_matrix)


class PositiveSpearmanCorrelation(SpearmanCorrelation):
    """Vectorized implementation of Positive Spearman correlation matrix calculation."""
    @staticmethod
    def _postprocess_similarity(similarity_matrix: np.ndarray) -> np.ndarray:
        """A hook method to allow subclasses to modify the similarity matrix."""
        return np.abs(similarity_matrix)


class ReversePositiveSpearmanCorrelation(SpearmanCorrelation):
    """Vectorized implementation of Reverse positive Spearman correlation matrix calculation."""
    @staticmethod
    def _postprocess_similarity(similarity_matrix: np.ndarray) -> np.ndarray:
        return 1.0 - np.abs(similarity_matrix)



def coherent_similarity(vec1, vec2) -> float:
    """Not implemented."""
    raise NotImplementedError
    #cosine_sim = cosine_similarity(vec1, vec2)
    #pearson_sim = pearson_correlation(vec1, vec2)
    #result = (cosine_sim + pearson_sim) / 2
    #return float(result)


def harmonic_similarity(vec1, vec2) -> float:
    """Not implemented."""
    raise NotImplementedError
    #cosine_sim = cosine_similarity(vec1, vec2)
    #euclidean_sim = np.exp(-np.linalg.norm(vec1 - vec2))
    #result = 2 / ((1 / cosine_sim) + (1 / euclidean_sim))
    #return float(result)


def co_occurrence_similarity(vec1, vec2) -> float:
    """Not implemented."""
    raise NotImplementedError
    #result = np.sum(np.minimum(vec1, vec2))  # Just matches between non-zero elements
    #return float(result)

