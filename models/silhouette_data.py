from pandas import DataFrame
from pathlib import Path



class SilhouetteData:
    def __init__(self, input_file_path: Path, data: DataFrame):
        self.input_file_path = input_file_path

        data.sort_values(by=['pattern', 'silhouette'], ascending=[True, False], inplace=True)
        data['row'] = data.groupby('pattern').cumcount()
        self.df = data.pivot(index='row', columns='pattern', values='silhouette').fillna(0)
