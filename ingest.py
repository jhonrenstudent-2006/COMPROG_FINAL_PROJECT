# ingest.py
# MODULE 1: Data Ingestion
# Loads the raw CSV file into a pandas DataFrame with error handling.

import pandas as pd

def load_data(filepath: str) -> pd.DataFrame:
    """
    Loads a CSV file from the given filepath.
    Returns a pandas DataFrame, or raises an error with a clear message.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"[INGEST] SUCCESS: Loaded {len(df):,} rows and {len(df.columns)} columns.")
        print(f"[INGEST] Columns found: {list(df.columns)}")
        return df

    except FileNotFoundError:
        print(f"[INGEST] ERROR: File not found at path: {filepath}")
        print("[INGEST] Make sure dataset_original.csv is inside the data/ folder.")
        raise

    except pd.errors.EmptyDataError:
        print("[INGEST] ERROR: The CSV file is empty.")
        raise

    except Exception as e:
        print(f"[INGEST] ERROR: Unexpected problem while loading file: {e}")
        raise