import matplotlib.cm as cm
import matplotlib.colors as colors
import matplotlib.pyplot as plt

from pathlib import Path
from typing import cast

from models.optimum_parameters_data import OptimumParametersData
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.formatting.rule import ColorScaleRule

class OptimumParametersPlotter:
    def __init__(self, data: OptimumParametersData):
        self.data = data
        self.columns_detailed = ['Reduction', 'Patterns', 'Relative SD', 'Modularity', 'Silhouette', 'Avg Degree',
                                'Silhouette score', 'Class. score', 'Overall score']
        self.columns_simple = ['Reduction', 'Patterns', 'Silhouette score', 'Class. score', 'Overall score']


    def plot(self,
             export_path: str | Path | None = None,
             file_type: str = 'svg',
             detailed: bool = False
             ) -> None:

        export_path = Path(export_path or self.data.file_path)
        if export_path.is_file():
            export_path = export_path.parent
        export_path /= "visualizations"
        export_path.mkdir(parents=True, exist_ok=True)

        if detailed:
            raise NotImplementedError(f"Detailed mode yet to be implemented, possibly in a standalone method.")
            #df = self.data.df[self.columns_detailed]
            #column_widths = [1, 1, 1, 1, 1, 1, 1, 1, 1]  # Proportions per column
        else:
            df = self.data.df[self.columns_simple]
            column_widths = [0.05, 0.045, 0.075, 0.06, 0.065]  # Proportions per column

        fig, ax = plt.subplots(figsize=(16, 9))  # width x height
        ax.axis('off')
        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            loc='center',
            cellLoc='center',
        )

        # Adjust cells properties
        for key, cell in table.get_celld().items():
            cell.set_height(0.03)
            cell.set_linewidth(1)
            cell.set_edgecolor('#cccccc')
            cell.PAD = 0.00
            cell.set_text_props(fontname='DejaVu Sans',
                                fontsize=20,
                                ha='center',
                                va='center')
            if key[0] == 0:
                cell.set_text_props(weight='bold')

        for i, width in enumerate(column_widths):
            for row in range(len(df) + 1):  # +1 for header
                table[row, i].set_width(width)

        # Apply colors
        # 1. Highlight row with reduction = 1
        for (row, col), cell in table.get_celld().items():
            if row - 1 in df[df['Reduction'] == 1].index.to_list():
                cell.set_facecolor('#f0f0f0')

        # 2. Apply colorscale to Overall score
        values = df['Overall score']
        norm = colors.Normalize(vmin=values.min(), vmax=values.max())
        cmap = cm.get_cmap('RdYlGn')
        score_col_index = df.columns.get_loc('Overall score')
        for row in range(1, len(df) + 1):  # +1 because row 0 is the header
            score = df.iloc[row - 1, score_col_index]
            rgba = cast(tuple[float, float, float, float], tuple(cmap(norm(score))))
            hex_color = colors.to_hex(rgba)
            table[row, score_col_index].set_facecolor(hex_color)

        # 3. Apply blue color to max values in important columns
        for col_name in df.columns:
            if col_name in {'Reduction', 'Patterns'}:
                continue
            for row in df[df[col_name] == df[col_name].max()].index.to_list():
                table[row + 1, df.columns.get_loc(col_name)].set_facecolor('#00c3ff')

        # Export
        table.scale(1.5, 1)  # optional scaling for readability
        plt.savefig(fname=export_path / f"optimum_parameters.{file_type}", format=file_type, bbox_inches='tight')
        plt.close(fig)

    def export_excel(self, export_path: str | Path | None = None ) -> None:
        export_path = Path(export_path) if export_path\
                                        else Path(self.data.file_path) / "visualizations/optimum_parameters.xlsx"
        export_path.mkdir(parents=True, exist_ok=True)

        wb = Workbook()
        ws = wb.active
        ws.title = "Optimum Parameters"

        # Write DataFrame rows (including header)
        for r_idx, row in enumerate(dataframe_to_rows(self.data.df, index=False, header=True), start=1):
            for c_idx, value in enumerate(row, start=1):
                cell = ws.cell(row=r_idx, column=c_idx, value=value)
                # Bold headers
                if r_idx == 1:
                    cell.font = Font(bold=True)

        highlight_fill = PatternFill(start_color="F0F0F0", end_color="F0F0F0", fill_type="solid")
        reduction_col = self.data.df.columns.get_loc("Reduction") + 1

        # Prepare borders
        thick_side = Side(border_style='thick', color='000000')
        top_bottom_border = Border(top=thick_side, bottom=thick_side)
        left_top_bottom = Border(left=thick_side, top=thick_side, bottom=thick_side)
        right_top_bottom = Border(right=thick_side, top=thick_side, bottom=thick_side)

        # +2 for header and 1-based indexing in Excel
        reduction_1_index = self.data.df[self.data.df['Reduction'] == 1].index[0] + 2
        for col in range(1, ws.max_column + 1):
            c = ws.cell(row=reduction_1_index, column=col)
            if col == 1:
                c.border = left_top_bottom
            elif col == ws.max_column + 1:
                c.border = right_top_bottom
            else:
                c.border = top_bottom_border

        # Add colorscale
        col_idx = self.data.df.columns.get_loc("Overall score") + 1
        ws.conditional_formatting.add(
            range_string=f"{ws.cell(row=2, column=col_idx).coordinate}:"
                         f"{ws.cell(row=ws.max_row, column=col_idx).coordinate}",
            cfRule=ColorScaleRule(
                start_type='min', start_color='FF0000',
                mid_type='percentile', mid_value=50, mid_color='FFFF00',
                end_type='max', end_color='00FF00')
        )

        blue_fill = PatternFill(start_color="00C3FF", end_color="00C3FF", fill_type="solid")
        for col_name in self.data.df.columns:
            if col_name in {"Reduction", "Patterns"}:
                continue
            col_idx = self.data.df.columns.get_loc(col_name) + 1
            max_val = self.data.df[col_name].max()
            for r in range(2, ws.max_row + 1):
                if ws.cell(row=r, column=col_idx).value == max_val:
                    ws.cell(row=r, column=col_idx).fill = blue_fill

        wb.save(export_path)