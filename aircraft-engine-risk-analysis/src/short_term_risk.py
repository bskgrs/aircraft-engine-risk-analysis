import pandas as pd
from lifelines import CoxPHFitter

DATA_PATH = "data/processed/engine_flight_processed.csv"

def calculate_short_term_risk(engine_id=1, horizon=20):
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

    engine_df = df[df.engine_id == engine_id].copy()
    current_cycle = engine_df.flight_cycle.max()

    covariates = engine_df[[
        "vibration_level",
        "exhaust_gas_temp",
        "fuel_flow_rate",
        "pressure_ratio"
    ]]

    survival_function = cph.predict_survival_function(covariates)

    S_now = survival_function.loc[current_cycle].mean()
    S_future = survival_function.loc[current_cycle + horizon].mean()

    risk = 1 - (S_future / S_now)

    print(
        f"Engine {engine_id} | "
        f"Failure risk in next {horizon} cycles: "
        f"{risk:.2%}"
    )

if __name__ == "__main__":
    calculate_short_term_risk(engine_id=1, horizon=20)
