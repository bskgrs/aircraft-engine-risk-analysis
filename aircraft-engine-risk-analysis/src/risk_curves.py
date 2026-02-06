import pandas as pd
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter

DATA_PATH = "data/processed/engine_flight_processed.csv"

def plot_risk_curve(engine_id=1):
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

    covariates = engine_df[[
        "vibration_level",
        "exhaust_gas_temp",
        "fuel_flow_rate",
        "pressure_ratio"
    ]]

    survival_function = cph.predict_survival_function(covariates)

    plt.figure()
    plt.plot(survival_function.index, survival_function.mean(axis=1))
    plt.xlabel("Flight Cycle")
    plt.ylabel("Survival Probability")
    plt.title(f"Survival Curve – Engine {engine_id}")
    plt.show()

if __name__ == "__main__":
    plot_risk_curve(engine_id=1)
