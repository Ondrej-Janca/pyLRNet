from pathlib import Path


class PathValidator:
    @staticmethod
    def _validate_input_path():
        ...

    @staticmethod
    def _validate_export_path(export_path: str | Path | None,
                              input_file_path: str | Path,
                              subdir="visualizations"):
        export_path = Path(export_path or input_file_path)
        if export_path.is_file():
            export_path = export_path.parent
        export_path /= subdir
        export_path.mkdir(parents=True, exist_ok=True)
        return export_path