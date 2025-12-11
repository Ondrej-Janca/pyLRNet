from matplotlib import pyplot as plt
from pathlib import Path

from models.silhouette_data import SilhouetteData
from utils.path_validator import PathValidator


class SilhouettePlotter(PathValidator):
    def __init__(self, data: SilhouetteData):
        self.data = data

    def plot(self, export_path: str | Path | None = None, file_type: str = 'svg') -> None:
        export_path = self._validate_export_path(export_path=export_path, input_file_path=self.data.input_file_path)

        plt.figure(figsize=(8, 5))
        self.data.df.plot(kind='bar', stacked=True, width=1.0, colormap='tab10')
        plt.gca().get_xaxis().set_visible(False)  # remove x-axis
        plt.legend(title="Pattern", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.title("Silhouette")
        plt.tight_layout()

        plt.savefig(fname=export_path / f'silhouette.{file_type}', format=file_type)
        plt.close()