# pipeline.py
# MODULE 5: DriftPipeline Class (OOP Orchestrator)
# This class manages the entire workflow from ingestion to visualization.

from ingest import load_data
from clean import clean_pipeline
from analyze import run_statistics
from visualize import generate_all_plots


class DriftPipeline:
    """
    Object-Oriented pipeline for AIM-04: Sensor Drift Calibration.
    Manages the full data flow: Load → Clean → Analyze → Visualize.
    """

    def __init__(self, raw_filepath: str, cleaned_filepath: str):
        """
        Constructor — stores file paths and initializes state variables.
        raw_filepath    : path to dataset_original.csv
        cleaned_filepath: path where dataset_cleaned.csv will be saved
        """
        self.raw_filepath     = raw_filepath
        self.cleaned_filepath = cleaned_filepath
        self.raw_df           = None   # Will hold the raw loaded data
        self.clean_df         = None   # Will hold the cleaned/filtered data
        self.statistics       = None   # Will hold the computed statistics dict

    def ingest(self):
        """Step 1: Load raw data using the ingest module."""
        print("\n" + "="*60)
        print("STEP 1: DATA INGESTION")
        print("="*60)
        self.raw_df = load_data(self.raw_filepath)

    def clean(self):
        """Step 2: Clean, filter, and compute drift column."""
        print("\n" + "="*60)
        print("STEP 2: DATA CLEANING & FILTERING")
        print("="*60)
        if self.raw_df is None:
            raise RuntimeError("Must call ingest() before clean().")
        self.clean_df = clean_pipeline(self.raw_df, save_path=self.cleaned_filepath)

    def analyze(self):
        """Step 3: Run NumPy statistical analysis."""
        print("\n" + "="*60)
        print("STEP 3: STATISTICAL ANALYSIS (NumPy Engine)")
        print("="*60)
        if self.clean_df is None:
            raise RuntimeError("Must call clean() before analyze().")
        self.statistics = run_statistics(self.clean_df)

    def visualize(self):
        """Step 4: Generate all static and animated visualizations."""
        print("\n" + "="*60)
        print("STEP 4: VISUALIZATION SUITE")
        print("="*60)
        if self.clean_df is None:
            raise RuntimeError("Must call clean() before visualize().")
        generate_all_plots(self.clean_df)

    def run(self):
        """
        Master method — runs all 4 steps in order.
        Call this from main.py to execute the full pipeline.
        """
        print("\n" + "="*60)
        print("  AIM-04: SENSOR DRIFT CALIBRATION PIPELINE")
        print("  Pillar 6: AI & Predictive Maintenance")
        print("="*60)
        self.ingest()
        self.clean()
        self.analyze()
        self.visualize()
        print("\n" + "="*60)
        print("  PIPELINE COMPLETE. Check outputs/ folder for charts.")
        print("="*60)