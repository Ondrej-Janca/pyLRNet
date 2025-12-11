import pandas as pd
import numpy as np
import re
import csv
import logging
import inspect
from os import path
from io import StringIO
from pathlib import Path

logger = logging.getLogger(__name__)

class DataLoader:

    @classmethod
    def load_data(cls, file_path: str | Path, sheet_index: int = None,
                  scale_data: bool = False, normalize_data: bool = False,
                  impute_missing: bool = False, imputation_strategy: str = "mean"
                  ) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
        """
        Loads a dataset and returns:
            - the full original DataFrame
            - a numeric-only NumPy ndarray (cleaned and optionally imputed)
            - a list of column names used in the numeric ndarray

        If the first column is named 'index', it is set as the DataFrame index.
        Optional features:
            - imputation of missing values (impute_missing=True and select an imputation strategy (mean, median or zero)
            - rescaling features in numerical data to [0, 1]
            - normalizing row vectors in numerical data to have a unit Euclidean norm of 1.

        Parameters:
            file_path: Path to CSV or XLSX file
            sheet_index: Sheet index for XLSX
            scale_data: Rescale numerical data features to [0, 1]
            normalize_data: Normalize numerical data row vectors to have a unit Euclidean norm of 1
            impute_missing: If True, replaces NaNs in numeric columns
            imputation_strategy: Imputation method: 'mean', 'median', or 'zero'
            verbose: If True, prints detailed information to the console

        Returns:
            (full_df, numeric_array, used_column_names)
        """
        fn_name = f"[{cls.__name__}.{inspect.currentframe().f_code.co_name}] "
        file_path = Path(file_path)

        if not path.exists(file_path):
            raise FileNotFoundError(f"{fn_name}The file {file_path} does not exist.")

        ext = path.splitext(file_path)[1].lower()
        match ext:
            case ".csv":
                df = DataLoader._load_from_csv(file_path)
            case ".xls" | ".xlsx":
                df = DataLoader._load_from_excel(file_path, sheet_index)
            case _:
                raise ValueError(f"{fn_name}Unsupported file extension: {ext}")

        if df.empty:
            raise ValueError(f"{fn_name}The input file contains no data.")

        numeric_df = df.select_dtypes(include=["number"])
        used_columns = list(numeric_df.columns)

        dropped = set(df.columns) - set(used_columns)
        if dropped:
            logger.info(f"{fn_name}Dropped non-numeric columns: {', '.join(sorted(dropped))}")

        if numeric_df.empty:
            raise ValueError(f"{fn_name}No numeric columns found in the input file.")

        if impute_missing:
            numeric_df = DataLoader._impute_missing_values(numeric_df, imputation_strategy)
        else:
            numeric_array = numeric_df.to_numpy()
            if not np.isfinite(numeric_array).all():
                logger.info(f"{fn_name}Detected missing or non-finite values in the following cells:")
                for row_idx, col_idx in zip(*np.where(~np.isfinite(numeric_array))):
                    row_label = numeric_df.index[row_idx]
                    col_name = numeric_df.columns[col_idx]
                    logger.info(f" - Row {row_label}, column '{col_name}': {numeric_array[row_idx, col_idx]}")
                raise ValueError(f"{fn_name}Missing or non-finite values found in numeric data. "
                                 "Use 'impute_missing=True' to clean them.")

        if scale_data:
            numeric_df = DataLoader._rescale_data(numeric_df)
            logger.info(f"{fn_name}Scaled numeric data to [0, 1] range.")

        if normalize_data:
            numeric_df = DataLoader._normalize_data(numeric_df)
            logger.info(f"{fn_name}Normalized rows to unit length.")

        numeric_array = numeric_df.to_numpy()
        return df, numeric_array, used_columns

    @staticmethod
    def _load_from_csv(file_path: str | Path) -> pd.DataFrame:
        with open(file_path, 'r') as csvfile:
            dialect = csv.Sniffer().sniff(csvfile.read())
            csv_delimiter = dialect.delimiter
            csv_decimal_separator = ',' if csv_delimiter == ';' else '.'

        df = pd.read_csv(
            filepath_or_buffer=file_path,
            delimiter=csv_delimiter,
            decimal=csv_decimal_separator,
            header=0
        )
        return DataLoader._handle_index_column(df)

    @staticmethod
    def _load_from_excel(file_path: str | Path, sheet_index: int = None) -> pd.DataFrame:
        df = pd.read_excel(
            io=file_path,
            sheet_name=sheet_index,
            header=0
        )
        return DataLoader._handle_index_column(df)

    @classmethod
    def _handle_index_column(cls, df: pd.DataFrame) -> pd.DataFrame:
        fn_name = f"[{cls.__name__}.{inspect.currentframe().f_code.co_name}] "

        if str(df.columns[0]).strip().lower() == 'index':
            df = df.set_index(df.columns[0])
            try:
                df.index = df.index.astype(int)
            except (ValueError, TypeError):
                raise ValueError(f"{fn_name}The 'index' column must contain int values.")
        return df

    @classmethod
    def _impute_missing_values(cls, df: pd.DataFrame, strategy: str) -> pd.DataFrame:
        fn_name = f"[{cls.__name__}.{inspect.currentframe().f_code.co_name}] "
        strategy = strategy.lower()
        logger.info(f"{fn_name}Imputing missing values using strategy: {strategy}")

        for col in df.columns:
            series = df[col]
            if series.isna().any():
                if strategy == "mean":
                    fill_value = series.mean()
                elif strategy == "median":
                    fill_value = series.median()
                elif strategy == "zero":
                    fill_value = 0.0
                else:
                    raise ValueError(f"{fn_name}Unsupported imputation strategy: {strategy}. "
                                     "Only 'mean', 'median' or 'zero' are supported.")
                df[col] = series.fillna(fill_value)

        logger.info(f"{fn_name}Missing values imputed.")
        return df

    @staticmethod
    def _rescale_data(df: pd.DataFrame) -> pd.DataFrame:
        return (df - df.min()) / (df.max() - df.min())

    @staticmethod
    def _normalize_data(df: pd.DataFrame) -> pd.DataFrame:
        return df / df.max()


