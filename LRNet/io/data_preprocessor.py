import pandas as pd
import numpy as np


class DataPreprocessor:

    @staticmethod
    def _validate_numeric(df: pd.DataFrame) -> pd.DataFrame:
        """
        Validates that all values in the DataFrame are numeric.
        Reports non-numeric or missing values by row and column index with original values.
        Returns a cleaned DataFrame with all values converted to float.
        """
        numeric_df = df.apply(pd.to_numeric, errors='coerce')

        if numeric_df.isnull().values.any():
            error_report = {}

            for row_idx in numeric_df.index:
                row = numeric_df.loc[row_idx]
                for col_idx, value in enumerate(row):
                    if pd.isnull(value):
                        original_value = df.iloc[row_idx, col_idx]
                        if row_idx not in error_report:
                            error_report[row_idx] = []
                        error_report[row_idx].append(f"[{col_idx}] '{original_value}'")

            report_lines = [
                f"row {row_idx}: {', '.join(values)}"
                for row_idx, values in error_report.items()
            ]
            report_text = "\n".join(report_lines)
            raise ValueError(f"Dataset contains non-numeric or missing values:\n{report_text}")

        return numeric_df


    @staticmethod
    def to_numpy_array(df: pd.DataFrame) -> np.ndarray:
        """
        Converts a validated DataFrame into a NumPy array for numerical computation.
        """
        numeric_df = DataPreprocessor._validate_numeric(df)
        return numeric_df.to_numpy(dtype=np.float64)
