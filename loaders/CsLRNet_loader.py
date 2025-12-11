import re

from io import StringIO
from pandas import DataFrame, read_csv
from pathlib import Path


class CsLRNetLoader:
    @staticmethod
    def _validate_path(file_name: str, file_path: str | Path) -> Path:
        file_path = Path(file_path)

        if file_path.is_dir():
            file_path = file_path / file_name

        if file_path.name != file_name or not file_path.exists():
            raise FileNotFoundError(f"[CsLRNetLoader._validate_path] Provided path is not {file_name}"
                                    f"or does not lead to a directory containing the file: {file_path}")
        return file_path

    @staticmethod
    def read_PRscores_file(file_path: str | Path) -> dict[str, tuple[DataFrame, dict]]:
        file_path = CsLRNetLoader._validate_path(file_name='PRScores.csv', file_path=file_path)

        with open(file=file_path, mode='r') as f:
            content = f.read()

        sections = re.split(r'(?:\r?\n){3,}', content.strip())
        section2 = sections[1]
        raw_cluster_tables = re.split(r'\r?\n\r?\n', section2.strip())
        result = {}
        for raw_table in raw_cluster_tables:
            subsections = re.split(r'\n', raw_table, maxsplit=1)
            first_line_parts = re.split(r';', subsections[0])
            metadata = {
                'cluster_name': first_line_parts[0],
                'size': int(first_line_parts[1][5:]),
                'mcc': float(first_line_parts[3].replace(',', '.')),
                'pr_score': float(first_line_parts[5].replace(',', '.'))
            }

            df = read_csv(StringIO(subsections[1]), sep=';', decimal=',')
            result[metadata["cluster_name"]] = (df, metadata)

        return result


    @staticmethod
    def read_optimum_parameters_file(file_path: str | Path) -> tuple[Path, DataFrame]:
        file_path = CsLRNetLoader._validate_path(file_name='optimumParameters.csv', file_path=file_path)

        return file_path, read_csv(file_path, sep=';', decimal=',')


    @staticmethod
    def read_silhouette_file(file_path: str | Path) -> tuple[Path, DataFrame]:
        file_path = CsLRNetLoader._validate_path(file_name='patternDataTable.csv', file_path=file_path)

        return file_path, read_csv(file_path, sep=';', decimal=',')