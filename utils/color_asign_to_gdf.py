import csv
import logging

from pathlib import Path

logger = logging.getLogger(__name__)

# Define your default color palette
default_palette = [
    "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c",
    "#98df8a", "#d62728", "#ff9896", "#9467bd", "#c5b0d5",
    "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f",
    "#c7c7c7", "#bcbd22", "#dbdb8d", "#17becf", "#9edae5"
]


def process_gdf(input_path, outliers: set[int] | set [str] | None = None, outlier_color = '#c0c0c0'):
    input_path = Path(input_path)
    with open(input_path, newline='', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        lines = list(reader)

    # Find the nodedef> and edgedef> header lines
    node_header_index = next(i for i, row in enumerate(lines) if row[0].startswith("nodedef>"))
    edge_header_index = next(i for i, row in enumerate(lines) if row[0].startswith("edgedef>"))

    # Extract node and edge sections
    node_header = lines[node_header_index]
    node_data = lines[node_header_index + 1:edge_header_index]
    edge_header = lines[edge_header_index]
    edge_data = lines[edge_header_index + 1:]

    # Find the index of the 'patterns' column
    pattern_col_index = next(i for i, col in enumerate(node_header) if "patterns VARCHAR" in col)

    # Insert 'colors VARCHAR' in the header right after 'patterns VARCHAR'
    node_header.insert(pattern_col_index + 1, "color VARCHAR")

    # Cast outliers to int
    if outliers:
        outliers = {str(x).removeprefix("Cluster ") for x in outliers}
        outliers_as_ints = {int(x) for x in outliers}
    else:
        outliers_as_ints = None

    # Assign colors to each row
    for row in node_data:
        try:
            pattern = int(float(row[pattern_col_index]))
            if outliers_as_ints and pattern in outliers_as_ints:
                color = outlier_color
            else:
                color = default_palette[(pattern % len(default_palette)) - 1]
        except (ValueError, IndexError):
            color = "#c0c0c0"  # fallback color
        row.insert(pattern_col_index + 1, color)

    # Write new GDF
    output_path = input_path.with_name(f"{input_path.stem}_colored{input_path.suffix}")
    with open(output_path, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        writer.writerows(lines[:node_header_index])  # Any lines before nodedef>
        writer.writerow(node_header)
        writer.writerows(node_data)
        writer.writerow(edge_header)
        writer.writerows(edge_data)
    print(f"Assigned colors to: {output_path}")

def process_gdf_in_folder(input_path: str | Path, outliers: set[int] | None = None, outlier_color = '#c0c0c0'):
    input_path = Path(input_path)
    gdf_files = [input_path]
    if input_path.is_dir():
        gdf_files = list(input_path.rglob("*.gdf"))

    for file_path in gdf_files:
        if not "colored" in file_path.name:
            process_gdf(file_path, outliers, outlier_color)
