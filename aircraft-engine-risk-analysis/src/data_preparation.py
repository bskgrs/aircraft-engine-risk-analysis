import pandas as pd
import os

RAW_PATH = "data/raw/train_FD001.txt"
PROCESSED_PATH = "data/processed/engine_flight_processed.csv"

def prepare_dataset():
    # NASA column structure
    columns = (
        ["engine_id", "flight_cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"s{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(RAW_PATH, sep=r"\s+", header=None)
    df.columns = columns

    df_processed = df[[
        "engine_id",
        "flight_cycle",
        "s4",
        "s11",
        "s7",
        "s15"
    ]].copy()

    df_processed.columns = [
        "engine_id",
        "flight_cycle",
        "vibration_level",
        "exhaust_gas_temp",
        "fuel_flow_rate",
        "pressure_ratio"
    ]

    df_processed["failure_event"] = 0
    last_cycles = df_processed.groupby("engine_id")["flight_cycle"].max()

    for engine_id, last_cycle in last_cycles.items():
        df_processed.loc[
            (df_processed.engine_id == engine_id) &
            (df_processed.flight_cycle == last_cycle),
            "failure_event"
        ] = 1

    os.makedirs("data/processed", exist_ok=True)
    df_processed.to_csv(PROCESSED_PATH, index=False)

    print("Processed dataset created:")
    print(df_processed.head())

if __name__ == "__main__":
    prepare_dataset()
