import pandas as pd
from lifelines import CoxPHFitter

DATA_PATH = "data/processed/engine_flight_processed.csv"

def run_survival_model():
    df = pd.read_csv(DATA_PATH)

    survival_df = df[[
        "flight_cycle",
        "failure_event",
        "vibration_level",
        "exhaust_gas_temp",
        "fuel_flow_rate",
        "pressure_ratio"
    ]].copy()

    cph = CoxPHFitter()
    cph.fit(
        survival_df,
        duration_col="flight_cycle",
        event_col="failure_event"
    )

    print("\n--- COX SURVIVAL MODEL SUMMARY ---")
    cph.print_summary()

if __name__ == "__main__":
    run_survival_model()
