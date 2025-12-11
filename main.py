from pathlib import Path

from LRNet.LRNet import LRNet
from LRNet.Graph.Network import Network
from loaders.CsLRNet_loader import CsLRNetLoader
from models.silhouette_data import SilhouetteData
from models.optimum_parameters_data import OptimumParametersData
from models.cluster_profiles_data import ClusterProfilesData
from visualization.SilhouettePlotter import SilhouettePlotter
from visualization.cluster_profiles_plotter import ClusterProfilesPlotter
from visualization.optimum_parameters_plotter import OptimumParametersPlotter
from utils.color_asign_to_gdf import process_gdf_in_folder

def test_lrnet():
    print("--== pyLRNet v1.0 ==--")
    file_path = Path(r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\voice_recordings_small_dataset.csv")
    lrnet = LRNet()
    lrnet.load_data(file_path=file_path)
    lrnet.calculate_similarity(measure='cosine')
    lrnet.execute()
    net = Network(lrnet=lrnet)
    net.detect_communities()
    net.export_graph(file_path.parent)
    pass

def voice_mini_gaussian_and_cosine():
    gaussian_paths = [
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N1 N R T1 R0,90",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N1 N R T30 R0,45",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N1 N R T34 R1,30",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N1 N R T35 R1,30",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N1 N R T36 R1,50",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N2 N R T1 R1,00",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N2 N R T30 R0,45",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N2 N R T34 R0,75",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N2 N R T35 R1,00",
         r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\gaussian\voice_small N2 N R T36 R0,90"
    ]
    cosine_paths = [
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N1 n r T01 R1,35",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N1 n r T30 R0,60",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N1 n r T34 R1,50",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N1 n r T35 R1,15",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N1 n r T36 R1,35",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N2 n r T01 R1,10",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N2 n r T30 R1,50",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N2 n r T34 R0,90",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N2 n r T35 R1,25",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Cosine\voice small N2 n r T36 R1,10",
    ]
    class_colors = {
        "0": "#3FB17D",
        "1": "#EE7993"
    }

    for path in gaussian_paths + cosine_paths:
        vis_data = ClusterProfilesData.from_PRscores_file(path, class_colors=class_colors)
        ClusterProfilesPlotter.plot(vis_data)
        process_gdf_in_folder(path, outliers=vis_data.outlier_clusters, outlier_color=vis_data.outlier_color)


def test_aPSN_single(path: str):
    path = Path(path)
    """class_colors = {
        "0": "#3FB17D",
        "1": "#EE7993"
    }"""
    vis_data = ClusterProfilesData.from_PRscores_file(path)
    ClusterProfilesPlotter.plot(vis_data)
    process_gdf_in_folder(path, outliers=vis_data.outlier_clusters, outlier_color=vis_data.outlier_color)

def aPSN_multiplte(paths: list[str], class_colors: dict[str, str]):
    for path in paths:
        vis_data = ClusterProfilesData.from_PRscores_file(path, class_colors=class_colors)
        ClusterProfilesPlotter.plot(vis_data)
        process_gdf_in_folder(path, outliers=vis_data.outlier_clusters, outlier_color=vis_data.outlier_color)

def test_optimum_parameters():
    file_path, df = CsLRNetLoader.read_optimum_parameters_file(
        r'c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\test\voice_small N1 N R T1 R0,90')

    data = OptimumParametersData(file_path=file_path, data=df)
    plotter = OptimumParametersPlotter(data)
    plotter.plot()
    plotter.export_excel()

def test_silhouette():
    file_path, df = CsLRNetLoader.read_silhouette_file(
        r'c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\test\voice_small N1 N R T1 R0,90'
    )
    data = SilhouetteData(input_file_path=file_path, data=df)
    plotter = SilhouettePlotter(data)
    plotter.plot()


def voice_mini_groups():
    paths_group1 = [
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini group 1 cos N2 N R T01 R1,15",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini group 1 cos N2 N R T07 R1,05",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini group 1 cos N2 N R T09 R1,50",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini group 1 cos N2 N R T10 R1,05",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini grp1 gauss N2 N R T01 R1,15",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini grp1 gauss N2 N R T07 R1,10",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini grp1 gauss N2 N R T09 R1,50",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 1\voice mini grp1 gauss N2 N R T10 R1,40"
    ]
    paths_group2 = [
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 cos N2 N R T01 R1,40",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 cos N2 N R T07 R1,40",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 cos N2 N R T09 R1,10",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 cos N2 N R T10 R1,35",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 gauss N2 N R T01 R0,50",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 gauss N2 N R T07 R0,60",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 gauss N2 N R T09 R1,20",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 2\voice mini grp2 gauss N2 N R T10 R1,45"
    ]
    paths_group3 = [
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 cos N2 N R T01 R0,65",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 cos N2 N R T07 R1,20",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 cos N2 N R T09 R1,35",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 cos N2 N R T10 R0,65",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 gauss N2 N R T01 R0,90",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 gauss N2 N R T07 R1,30",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 gauss N2 N R T09 R1,10",
        r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Feature group 3\voice mini grp3 gauss N2 N R T10 R1,20"
    ]

    paths = paths_group1 + paths_group2 + paths_group3
    class_colors = {
        "0": "#3FB17D",
        "1": "#EE7993"
    }
    for path in paths:
        vis_data = ClusterProfilesData.from_PRscores_file(path, class_colors=class_colors)
        ClusterProfilesPlotter.plot(vis_data)
        process_gdf_in_folder(path, outliers=vis_data.outlier_clusters, outlier_color=vis_data.outlier_color)


if __name__ == "__main__":
    #test_silhouette()
    #voice_mini_groups()
    #voice_mini_gaussian_and_cosine()
    #test_aPSN_single(r"C:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\Gaussian\voice_small_formated_with_names_class_is_word 2025-06-01 15-39-01")
    aPSN_multiplte(
        paths = [
            r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\parkinson\stardard_lrnet\737_tags 2025-06-23 09-48-29",
            r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\parkinson\stardard_lrnet\747 TAGS 2025-06-23 09-50-15",
            r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\parkinson\stardard_lrnet\748 TAGS 2025-06-23 09-51-17",
            r"c:\Users\janca\Desktop\VŠB-TUO\Stáž\Výzkum\parkinson\stardard_lrnet\749 TAGS 2025-06-23 09-51-50"
        ],
        class_colors = {
                "0": "#3FB17D",
                "1": "#EE7993"
            }
    )