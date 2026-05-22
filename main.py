# main.py
# ENTRY POINT — Run this file in VSCode to execute the entire pipeline.
# Command: python main.py

from pipeline import DriftPipeline

if __name__ == "__main__":
    pipeline = DriftPipeline(
        raw_filepath     = "data/dataset_original.csv",
        cleaned_filepath = "data/dataset_cleaned.csv"
    )
    pipeline.run()