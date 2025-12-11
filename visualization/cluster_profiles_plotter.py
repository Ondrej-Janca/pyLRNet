import logging
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from typing import List
from models.cluster_profiles_data import ClusterProfilesData


logger = logging.getLogger(__name__)


class ClusterProfilesPlotter:
    @staticmethod
    def plot_cluster_profile(
            class_names: List[str],
            class_colors: List[str],
            r_mcc_values: List[float],
            c_purity_values: List[float],
            cluster_color: str,
            export_path: str | Path,
            file_name: str,
            file_type='svg',
            exclude_absent_classes: bool = False,
            measure_threshold_medium: float = 0.4,
            measure_threshold_strong: float = 0.7
    ) -> None:
        """
        Creates Cluster Profile Charts for an Augmented Patient Similarity Network visualization.

        :param class_names: List of category names (groups).
        :param class_colors: List of class color-codes (as hex strings).
        :param r_mcc_values: List of float values of rescaled MCC (rMCC).
        :param c_purity_values: List of float values of Connection Purity (cPurity).
        :param cluster_color: A color of the horizontal line above the chart denoting cluster membership (as a hex string).
        :param export_path: Path of the desired export folder.
        :param file_name: Export file name.
        :param file_type: Export file type: png, pdf, ps, eps, svg (using matplotlib.pyplot.savefig()).
        :param exclude_absent_classes: (default False) Exclude classes with MCC = -1.
        :param measure_threshold_medium: (default 0.4) Threshold for the "good" relationship.
        :param measure_threshold_strong: (default 0.7) Threshold for the "very good" relationship.
        """
        export_path = Path(export_path)
        if not file_type in {'png', 'pdf', 'ps', 'eps', 'svg'}:
            raise ValueError(f"[ClusterProfilesPlotter.plot_cluster_profile] File type '{file_type}' is not supported"
                             f"by matplotlib.pyplot.savefig(), which is used to plot the chart. Valid file types: "
                             f"{'png', 'pdf', 'ps', 'eps', 'svg'}.")

        assert len(class_names) == len(r_mcc_values) == len(c_purity_values) == len(class_colors), \
            "Lists of class names, class colors, rMCC values, and cPurity values must be of the same length."

        if exclude_absent_classes:
            filtered_data = [(name, color, mcc, purity) for name, color, mcc, purity in
                             zip(class_names, class_colors, r_mcc_values, c_purity_values) if mcc > -1]

            if not filtered_data:
                print("No valid data to plot.")
                return

            class_names, class_colors, r_mcc_values, c_purity_values = zip(*filtered_data)

        # Settings for an automatic adjustment of figure width according to the number of classes
        scale_factor = 2  # Controls how much the width expands per class
        fig_width = len(class_names) * scale_factor
        fig_height = 10
        bar_width = 0.3

        plt.style.use('seaborn-v0_8-darkgrid')
        hatch_styles = [None, '//']

        series = ['rMCC', 'cPurity']
        values = np.array([r_mcc_values, c_purity_values]).T  # Convert to 2D array (rows: classes, columns: series)
        x = np.arange(len(class_names))

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        group_centers = []

        for i in range(len(class_names)):
            group_x_positions = []
            for j in range(len(series)):
                bar_x = x[i] + (j - len(series) / 2) * bar_width  # Adjust position
                bars = ax.bar(bar_x, values[i, j], bar_width,
                              color=class_colors[i],
                              edgecolor='black',
                              hatch=hatch_styles[j],
                              linewidth=1,
                              alpha=0.9,
                              zorder=3)
                group_x_positions.append(bar_x)

            group_center = np.mean(group_x_positions)
            group_centers.append(group_center)

        # Axis settings
        ax.set_ylim([-1, 1.15])
        ax.set_yticks([])
        if len(class_names) == 1:
            ax.set_xlim([-1, 0.75])
        ax.set_xticks([])

        # cluster identity indicator band
        ax.axhline(y=1.08, xmin=0, xmax=1, color=cluster_color, linewidth=50, clip_on=False, solid_capstyle='butt')

        # Threshold lines
        # 0 line
        line_width = 14
        ax.axhline(y=0, linewidth=line_width, color="black", alpha=0.8, zorder=4)
        # positive lines
        ax.axhline(y=measure_threshold_strong, linewidth=line_width, color="tab:green", alpha=0.8, zorder=2)
        ax.axhline(y=measure_threshold_medium, linewidth=line_width, color="tab:red", alpha=0.8, zorder=2)
        # negative lines
        ax.axhline(y=-measure_threshold_strong, linewidth=line_width, color="tab:green", alpha=0.8, zorder=2)
        ax.axhline(y=-measure_threshold_medium, linewidth=line_width, color="tab:red", alpha=0.8, zorder=2)

        # Make gridlines subtle
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

        # Export
        plt.subplots_adjust(top=0.99, bottom=0.01, left=0.01, right=0.99)
        suffix = f"_filtered.{file_type}" if exclude_absent_classes else f".{file_type}"
        fname = export_path / f"{file_name}{suffix}"
        plt.savefig(fname=fname)
        plt.close()
        print(f"Exported file: {fname}")

    @staticmethod
    def _assign_colors(names: List[str],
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

    @staticmethod
    def plot(data: ClusterProfilesData) -> None:
        """
        Unified replacement for visualize_LRNet_app_output and plot_dataset_cluster_profile_charts.
        Accepts a VisualizationData DTO and plots all cluster profile charts.
        """

        # Assign cluster colors if not already set
        if data.cluster_colors is None:
            default_palette = [
                "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c",
                "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
                "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f",
                "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"
            ]
            data.cluster_colors = ClusterProfilesPlotter._assign_colors(
                names=data.cluster_names,
                palette=default_palette,
                allow_overflow=data.allow_color_overflow,
                overflow_color=data.overflow_color
            )

        # Assign class colors if not already set
        if data.class_colors is None:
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

        # Export used colors list
        with open(data.export_path / "cluster color list.txt", mode='w', encoding='utf-8') as f:
            f.write("Used cluster colors:\n"
                    "--------------------\n")
            for name, color in data.cluster_colors.items():
                f.write(f"{name}\t{color}\n")

            f.write("\n\n"
                    "Used class colors:\n"
                    "------------------\n")
            for name, color in data.class_colors.items():
                f.write(f"{name}\t{color}\n")

        # Get list of colors
        class_colors_list = [data.class_colors[name] for name in data.class_names]

        # Generate charts per cluster
        for cluster in data.cluster_names:
            if cluster in data.outlier_clusters:
                continue

            ClusterProfilesPlotter.plot_cluster_profile(
                class_names=data.class_names,
                class_colors=class_colors_list,
                r_mcc_values=data.r_mcc_values[cluster],
                c_purity_values=data.c_purity_values[cluster],
                cluster_color=data.cluster_colors[cluster],
                export_path=data.export_path,
                file_name=cluster,
                file_type=data.export_file_type,
                exclude_absent_classes=data.exclude_absent_classes,
                measure_threshold_medium=data.medium_relationship_threshold,
                measure_threshold_strong=data.strong_relationship_threshold
            )
