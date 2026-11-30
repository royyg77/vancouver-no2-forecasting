"""Cleaned grid -> LightGBM tables for both target stations. Needs data/clean/clean_grid.parquet."""

from pipeline import tables

if __name__ == "__main__":
    tables.build_all()
