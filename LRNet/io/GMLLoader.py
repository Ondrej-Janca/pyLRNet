from typing import Optional

import networkx as nx\

class GMLLoader:

    @staticmethod
    def readGML(file_path: str, label: Optional[str] = None) -> nx.Graph:
        return nx.read_gml(path = file_path, label=label)