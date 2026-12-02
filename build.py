"""Cleaned grid -> processed data. Needs data/clean/clean_grid.parquet.

    python build.py          LightGBM tables for both target stations
    python build.py graph    graph model inputs (data/processed/graph/graph_inputs.npz)
"""

import argparse

from pipeline import graph, tables

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", default="tables", choices=["tables", "graph"])
    if parser.parse_args().what == "graph":
        graph.build_and_save()
    else:
        tables.build_all()
