from typing import Any

import pandas as pd
import numpy as np
import re
import csv
import logging
import inspect
from os import path
from io import StringIO
from pathlib import Path

from numpy import ndarray
from pandas import DataFrame

logger = logging.getLogger(__name__)

_NAN_LIKE_STRINGS = frozenset({"", "na", "NA", "n/a", "N/A"})

class DataLoader:

    @classmethod
    def load_data(cls, file_path: str | Path, sheet_index: int = None,
                  label_columns: list[str | int] | None = None,
                  numeric_columns: list[str | int] | None = None,
                  scale_data: bool = False, normalize_data: bool = False,
                  impute_missing: bool = False, imputation_strategy: str = "mean"
                  ) -> tuple[DataFrame, DataFrame, ndarray, list[Any], Path]:
        """
        Loads a dataset and returns:
            - the full original DataFrame
            - a DataFrame of label columns only (empty DataFrame if none declared)
            - a numeric-only NumPy ndarray (cleaned and optionally imputed)
            - a list of column names used in the numeric ndarray
            - Path to the original data file

        If the first column is named 'index', it is set as the DataFrame index.
        Provide either label_columns or numeric_columns, not both.
            label_columns: explicitly marks columns as labels; everything else is numeric.
            numeric_columns: explicitly marks columns as numeric; everything else is a label.
        The 'class' column at position 1 is always treated as a label when using label_columns.

        NaN-like strings accepted as missing: '', 'na', 'NA', 'n/a', 'N/A'.

        Parameters:
            file_path: Path to CSV or XLSX file
            sheet_index: Sheet index for XLSX
            label_columns: Columns to treat as labels (mutually exclusive with numeric_columns)
            numeric_columns: Columns to use for calculation; all others become labels
                             (mutually exclusive with label_columns)
            scale_data: Rescale numerical data features to [0, 1]
            normalize_data: Normalize numerical data row vectors to have a unit Euclidean norm of 1
            impute_missing: If True, replaces NaNs in numeric columns
            imputation_strategy: Imputation method: 'mean', 'median', or 'zero'

        Returns:
            (full_df, label_df, numeric_array, numeric_column_names, file_path)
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

        if label_columns and numeric_columns:
            raise ValueError(
                f"{fn_name}label_columns and numeric_columns are mutually exclusive. Provide one or the other."
            )

        if numeric_columns is not None:
            num_cols = DataLoader._resolve_column_refs(list(numeric_columns), df.columns, fn_name, "Numeric")
            unknown = [c for c in num_cols if c not in df.columns]
            if unknown:
                raise ValueError(f"{fn_name}Numeric column(s) not found in file: {', '.join(str(c) for c in unknown)}")
            label_cols = [c for c in df.columns if c not in num_cols]
            non_label_cols = num_cols
        else:
            label_cols = DataLoader._resolve_column_refs(
                list(label_columns) if label_columns else [], df.columns, fn_name, "Label"
            )
            if len(df.columns) >= 2 and df.columns[1] == "class" and "class" not in label_cols:
                label_cols.append("class")
                logger.info(f"{fn_name}Column 'class' auto-detected at position 1 and added to label columns.")
            unknown = [c for c in label_cols if c not in df.columns]
            if unknown:
                raise ValueError(f"{fn_name}Label column(s) not found in file: {', '.join(str(c) for c in unknown)}")
            non_label_cols = [c for c in df.columns if c not in label_cols]

        label_df = df[label_cols].copy() if label_cols else pd.DataFrame(index=df.index)
        DataLoader._validate_non_label_columns(df[non_label_cols], fn_name)

        numeric_df = df[non_label_cols].select_dtypes(include=["number"])
        used_columns = list(numeric_df.columns)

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
        return df, label_df, numeric_array, used_columns, file_path

    @staticmethod
    def _resolve_column_refs(refs: list[str | int], columns: pd.Index,
                             fn_name: str = "", label: str = "") -> list[str]:
        """Resolves a mixed list of column names and integer indexes to a list of column names."""
        resolved = []
        for item in refs:
            if isinstance(item, int):
                if item < 0 or item >= len(columns):
                    raise ValueError(
                        f"{fn_name}{label} column index {item} is out of range "
                        f"(file has {len(columns)} columns)."
                    )
                resolved.append(columns[item])
            else:
                resolved.append(item)
        return resolved

    @staticmethod
    def _validate_non_label_columns(df: pd.DataFrame, fn_name: str = "") -> None:
        errors = []
        for col in df.columns:
            for row_label, val in df[col].items():
                if pd.isna(val):
                    continue
                if isinstance(val, str) and val.strip() in _NAN_LIKE_STRINGS:
                    continue
                try:
                    float(str(val))
                except (ValueError, TypeError):
                    errors.append((row_label, col, val))
        if errors:
            lines = [f"  Row {r}, column '{c}': '{v}'" for r, c, v in errors]
            raise ValueError(
                f"{fn_name}Non-numeric, non-NaN value(s) found in non-label columns:\n"
                + "\n".join(lines)
            )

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


