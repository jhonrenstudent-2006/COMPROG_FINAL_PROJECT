# clean.py
# MODULE 2: Data Cleaning Pipeline
# Removes nulls, duplicates, fixes data types, and applies the unique filter.

import pandas as pd

def clean_pipeline(df: pd.DataFrame, save_path: str = "data/dataset_cleaned.csv") -> pd.DataFrame:
    """
    Cleans the raw DataFrame:
    1. Converts columns to correct data types (coercing errors to NaN)
    2. Removes rows with null/NaN values
    3. Removes duplicate rows
    4. Applies unique filter: keeps only Reactor_Run_ID <= 15
    5. Saves the cleaned file to disk
    """
    print("\n[CLEAN] Starting cleaning pipeline...")
    original_count = len(df)

    # Step 1: Force correct data types
    # Any value that can't be converted to a number becomes NaN
    numeric_columns = [
        'Reactor_Temp_C',
        'Jacket_Flow_Rate_L_min',
        'Pressure_atm',
        'Reactant_A_Conc_mol_L',
        'Product_B_Conc_mol_L',
        'Reactor_Run_ID',
        'Timestamp_min'
    ]
    for col in numeric_columns:
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except KeyError:
            print(f"[CLEAN] WARNING: Column '{col}' not found, skipping.")

    # Step 2: Remove rows with any null values
    df = df.dropna()
    print(f"[CLEAN] After removing nulls: {len(df):,} rows (removed {original_count - len(df)})")

    # Step 3: Remove duplicate rows
    before_dedup = len(df)
    df = df.drop_duplicates()
    print(f"[CLEAN] After removing duplicates: {len(df):,} rows (removed {before_dedup - len(df)})")

    # Step 4: Apply UNIQUE FILTER — keeps only Reactor_Run_ID 1 through 15
    # This is your mathematically unique data slice
    before_filter = len(df)
    df = df[df['Reactor_Run_ID'] <= 15].copy()
    print(f"[CLEAN] After unique filter (Run_ID <= 15): {len(df):,} rows (removed {before_filter - len(df)})")

    # Step 5: Reset index after filtering
    df = df.reset_index(drop=True)

    # Step 6: Compute a DRIFT COLUMN
    # Drift = how far each reading is from the overall mean temperature
    # This is the core engineering metric for sensor drift calibration
    overall_mean_temp = df['Reactor_Temp_C'].mean()
    df['Temp_Drift'] = df['Reactor_Temp_C'] - overall_mean_temp

    print(f"[CLEAN] Drift column 'Temp_Drift' computed. Global mean = {overall_mean_temp:.3f} °C")
    print(f"[CLEAN] Final dataset: {len(df):,} rows, {len(df.columns)} columns.")

    # Step 7: Save cleaned file
    try:
        df.to_csv(save_path, index=False)
        print(f"[CLEAN] Cleaned dataset saved to: {save_path}")
    except Exception as e:
        print(f"[CLEAN] WARNING: Could not save cleaned file: {e}")

    return df