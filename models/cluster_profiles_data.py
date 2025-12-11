import logging
from pathlib import Path
from typing import Optional, Union

from loaders.CsLRNet_loader import CsLRNetLoader


logger = logging.getLogger(__name__)


class ClusterProfilesData:
    def __init__(self,
                 class_names: list[str],
                 cluster_names: list[str],
                 r_mcc_values: dict[str, list[float]],
                 c_purity_values: dict[str, list[float]],
                 export_path: Union[str, Path],
                 *,
                 export_file_type='svg',
                 cluster_colors: Optional[dict[str, str]] = None,
                 class_colors: Optional[dict[str, str]] = None,
                 outlier_clusters: Optional[set[str]] = None,
                 outlier_color: str = "#f5f5f5",
                 allow_color_overflow: bool = True,
                 overflow_color: str = "#c0c0c0",
                 exclude_absent_classes: bool = False,
                 medium_relationship_threshold: float = 0.4,
                 strong_relationship_threshold: float = 0.7):
        self.class_names = class_names
        self.cluster_names = cluster_names
        self.r_mcc_values = r_mcc_values
        self.c_purity_values = c_purity_values
        self.export_path = Path(export_path)
        self.export_file_type = export_file_type
        self.outlier_clusters = outlier_clusters or set()
        self.class_colors = class_colors
        self.cluster_colors = cluster_colors
        self.outlier_color = outlier_color
        self.allow_color_overflow = allow_color_overflow
        self.overflow_color = overflow_color
        self.exclude_absent_classes = exclude_absent_classes
        self.medium_relationship_threshold = medium_relationship_threshold
        self.strong_relationship_threshold = strong_relationship_threshold

    def __repr__(self):
        return (f"<VisualizationData "
                f"clusters={len(self.cluster_names)} "
                f"classes={len(self.class_names)} "
                f"outliers={len(self.outlier_clusters)}>")

    def summary(self) -> str:
        return (f"VisualizationData with {len(self.cluster_names)} clusters, "
                f"{len(self.class_names)} classes. "
                f"Outliers: {len(self.outlier_clusters)}. "
                f"Export path: {self.export_path}")

    @staticmethod
    def _infer_outlier_clusters(metadata_by_cluster: dict[str, dict], size_threshold=1) -> set[str]:
        """ Helper for automatic detection of outlier clusters (clusters of size 1)."""
        return {name for name, meta in metadata_by_cluster.items() if meta.get("size") == size_threshold}

    @classmethod
    def from_PRscores_file(cls,
                           file_path: str | Path,
                           export_path: str | Path | None = None,
                           export_file_type='svg',
                           class_colors: Optional[dict[str, str]] = None,
                           outlier_clusters: Optional[set[str]] = None,
                           outlier_color: str = "#f5f5f5",
                           overflow_color: str = "#c0c0c0",
                           allow_color_overflow: bool = True,
                           exclude_absent_classes: bool = False,
                           medium_threshold: float = 0.4,
                           strong_threshold: float = 0.7,
                           raise_error: bool = True) -> Optional["ClusterProfilesData"]:

        # Path normalization and export directory resolution
        # Validation of file_path is handled by LRNet.io.DataLoader later
        export_path = Path(export_path) if export_path else Path(file_path) / "cluster profile charts"
        export_path.mkdir(parents=True, exist_ok=True)

        try:
            cluster_data = CsLRNetLoader.read_PRscores_file(file_path)

            if not cluster_data:
                raise ValueError("Empty PRScores file.")

            class_names = [str(name) for name in next(iter(cluster_data.values()))[0]["Class"].tolist()]
            cluster_names = []
            r_mcc = {}
            c_purity = {}
            metadata_by_cluster = {}

            for cluster_name, (df, meta) in cluster_data.items():
                class_names_from_this_cluster = [str(name) for name in df["Class"].tolist()]
                if not class_names == class_names_from_this_cluster:
                    raise ValueError(f"Inconsistent class names between clusters:"
                                     f"Detected names: {class_names}\n"
                                     f"Cluster {cluster_name}: {class_names_from_this_cluster}")

                cluster_names.append(cluster_name)
                r_mcc[cluster_name] = df["MCCRescaled"].tolist()
                c_purity[cluster_name] = df["cPurity"].tolist()
                metadata_by_cluster[cluster_name] = meta


            # Resolve outlier clusters
            resolved_outliers = outlier_clusters or cls._infer_outlier_clusters(metadata_by_cluster)

            return cls(
                class_names=class_names,
                cluster_names=cluster_names,
                r_mcc_values=r_mcc,
                c_purity_values=c_purity,
                export_path=export_path,
                export_file_type=export_file_type,
                outlier_clusters=resolved_outliers,
                class_colors=class_colors,
                outlier_color=outlier_color,
                overflow_color=overflow_color,
                allow_color_overflow=allow_color_overflow,
                exclude_absent_classes=exclude_absent_classes,
                medium_relationship_threshold=medium_threshold,
                strong_relationship_threshold=strong_threshold
            )

        except Exception as e:
            msg = f"[VisualizationData.from_PRscore_file] Error: {e}"
            if raise_error:
                raise ValueError(msg) from e
            else:
                logger.error(msg)
                return None

    @classmethod
    def from_PyLRNet(cls, export_path: Path) -> "ClusterProfilesData":
        # Placeholder for integration with PyLRNet computation
        raise NotImplementedError(f"Connection to the PyLRNet is not implemented yet.")
