from typing import List

class ColorAssigner:


    @staticmethod
    def _assign_colors(names: List[str],
                       palette: List[str],
                       allow_overflow: bool = True,
                       overflow_color: str = "#c0c0c0"
                       ) -> dict[str, str]:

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




        if len(names) > len(palette):
            # Extend palette with fallback color if not enough entries
            if allow_overflow:
                palette = palette + [overflow_color] * (len(names) - len(palette))
            else:
                raise IndexError(
                    f"Ran out of colors (only {len(palette)} supported, but {len(names)} items were passed).")
        return {name: palette[i] for i, name in enumerate(names)}