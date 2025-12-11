from collections import namedtuple
from pandas import DataFrame
from pathlib import Path

from loaders.CsLRNet_loader import CsLRNetLoader

MaxValue = namedtuple('MaxValue', ['name', 'value', 'indices'])

class OptimumParametersData:
    def __init__(self, file_path: Path, data: DataFrame):
        self.file_path = file_path

        df_renamed = data.rename(columns={
            'RelativeSD': 'Relative SD',
            'AvgDegree': 'Avg Degree',
            'SILHOUETTE_SCORE': 'Silhouette score',
            'CLASSIFICATION_SCORE': 'Class. score',
            'OVERALL_SCORE': 'Overall score'
        })
        df_rounded = df_renamed.round(decimals=2)
        self.df = df_rounded

    def __get_max_value(self, column_name: str):
        maximum = self.df[column_name].max()
        indices = self.df[self.df[column_name] == maximum].index.to_list()
        return MaxValue(name=column_name, value=maximum, indices=indices)

    def get_best_overall_score(self) -> MaxValue:
        return self.__get_max_value('OVERALL_SCORE')

    def get_best_classification_score(self) -> MaxValue:
        return self.__get_max_value('CLASSIFICATION_SCORE')

    def get_best_silhouette_score(self) -> MaxValue:
        return self.__get_max_value('SILHOUETTE_SCORE')




