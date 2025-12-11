import pandas as pd
from typing import List,Optional
from pathlib import Path

from LRNet.LRNet import LRNet
from models.cluster_profiles_data import ClusterProfilesData
from models.silhouette_data import SilhouetteData
from models.optimum_parameters_data import OptimumParametersData
from models.PatternsData import PatternsData
from utils.path_validator import PathValidator


class LRNetAnalysisContext(PathValidator):
    def __init__(
        self,
        cluster_profiles: ClusterProfilesData,
        silhouette_data: SilhouetteData,
        optimum_parameters: OptimumParametersData,
        pattern_data: PatternsData,
        cs_lrnet_input_folder: str | Path,
        lrnet: Optional[LRNet] = None
    ):
        self.cluster_profiles = cluster_profiles
        self.silhouette_data = silhouette_data
        self.optimum_parameters = optimum_parameters
        self.pattern_data = pattern_data
        self.cs_lrnet_input_folder = cs_lrnet_input_folder
        self.lrnet = lrnet

        self.cluster_palette = self._generate_palette(self.get_cluster_ids(), DEFAULT_CLUSTER_COLORS)
        self.class_palette = self._generate_palette(self.get_class_names(), DEFAULT_CLASS_COLORS)

        default_cluster_palette = [
            "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c",
            "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
            "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f",
            "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"
        ]
        default_class_palette = [
            "#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3",
            "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd",
            "#ccebc5", "#ffed6f", "#bc8d6f", "#c4b5cd", "#ffb3b3",
            "#cab2d6", "#fcd7a1", "#e5c494", "#b3b3b3", "#fdbf6f"
        ]
        self.cluster_colors = None
        self.class_colors = None


    def assign_colors(self, ):
        def _assign(names: List[str],
                    palette: List[str],
                    allow_overflow: bool = True,
                    overflow_color: str = "#c0c0c0"
                    ) -> dict[str, str]:
            if len(names) > len(palette):
                # Extend palette with fallback color if not enough entries
                if allow_overflow:
                    palette = palette + [overflow_color] * (len(names) - len(palette))
                else:
                    raise IndexError(
                        f"Ran out of colors (only {len(palette)} supported, but {len(names)} items were passed).")
            return {name: palette[i] for i, name in enumerate(names)}
        # Assign cluster colors if not already set
        if self.cluster_colors is None:
            default_palette = [
                "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c",
                "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
                "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f",
                "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"
            ]
            self.cluster_colors = ClusterProfilesPlotter._assign_colors(
                names=data.cluster_names,
                palette=default_palette,
                allow_overflow=data.allow_color_overflow,
                overflow_color=data.overflow_color
            )

        # Assign class colors if not already set
        if self.class_colors is None:
            class_palette = [
                "#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3",
                "#fdb462", "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd",
                "#ccebc5", "#ffed6f", "#bc8d6f", "#c4b5cd", "#ffb3b3",
                "#cab2d6", "#fcd7a1", "#e5c494", "#b3b3b3", "#fdbf6f"
            ]
            data.class_colors = ClusterProfilesPlotter._assign_colors(
                names=data.class_names,
                palette=class_palette,
                allow_overflow=data.allow_color_overflow,
                overflow_color=data.overflow_color
            )





    def get_cluster_ids(self) -> list:
        return self.cluster_profiles.cluster_names

    def get_class_names(self) -> list:
        return self.cluster_profiles.class_names

    def _generate_palette(self, keys: list, base_palette: list[str]) -> dict:
        return {key: base_palette[i % len(base_palette)] for i, key in enumerate(sorted(set(keys)))}

    def get_cluster_color(self, cluster_id) -> str:
        return self.cluster_palette[cluster_id]

    def get_class_color(self, class_name) -> str:
        return self.class_palette[class_name]