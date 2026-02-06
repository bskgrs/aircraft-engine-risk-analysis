import pandas as pd

DATA_PATH = "data/processed/engine_flight_processed.csv"

def run_eda():
    df = pd.read_csv(DATA_PATH)

    print("\n--- BASIC INFO ---")
    print(df.info())

    print("\n--- DESCRIPTIVE STATS ---")
    print(df.describe())

    print("\n--- FAILURE DISTRIBUTION ---")
    print(df["failure_event"].value_counts())

    print("\n--- SAMPLE ENGINES ---")
    for engine_id in df["engine_id"].unique()[:3]:
        engine_df = df[df.engine_id == engine_id]
        print(
            f"Engine {engine_id} | "
            f"Cycles: {engine_df.flight_cycle.min()} → {engine_df.flight_cycle.max()}"
        )

if __name__ == "__main__":
    run_eda()
