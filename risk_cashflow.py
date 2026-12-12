import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor

# ==========================================
# CONFIGURATION & TRANSPARENT THRESHOLDS
# ==========================================
RISK_THRESHOLDS = {
    "LOW_MAX": 39.99,
    "MEDIUM_MAX": 69.99,
    "DELAY_CAP_DAYS": 60.0,
    "PROB_WEIGHT": 0.6,
    "DELAY_WEIGHT": 0.4,
}


def prepare_predictions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Trains a time-split late-payment classifier & delay regressor on paid invoices,
    then adds `late_prob`, `expected_delay`, and `expected_payment_date` to the full dataset.
    Returns: (full_df_with_preds, held_out_test_df)
    """
    data = df.copy()
    data["invoice_date"] = pd.to_datetime(data["invoice_date"], errors="coerce")
    data["due_date"] = pd.to_datetime(data["due_date"], errors="coerce")
    data["payment_date"] = pd.to_datetime(data["payment_date"], errors="coerce")

    data["is_paid"] = (
        data["payment_date"].notna()
        | (data["payment_status"].astype(str).str.strip().str.lower() == "paid")
    ).astype(int)
    data["payment_terms_days"] = (data["due_date"] - data["invoice_date"]).dt.days.fillna(30)

    num_cols = ["total_amount", "quantity", "unit_price", "discount_percent", "tax_percent", "shipping_cost", "payment_terms_days"]
    cat_cols = ["customer_country", "product_category", "currency", "payment_method", "order_channel"]
    feature_cols = [c for c in num_cols + cat_cols if c in data.columns]

    # Time-based 80/20 split on paid invoices for honest held-out validation
    paid = data[data["is_paid"] == 1].sort_values("invoice_date").copy()
    split_idx = int(len(paid) * 0.8)
    train_df = paid.iloc[:split_idx].copy()
    test_df = paid.iloc[split_idx:].copy()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), [c for c in num_cols if c in data.columns]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), [c for c in cat_cols if c in data.columns]),
    ])

    clf = Pipeline([("prep", preprocessor), ("model", LogisticRegression(max_iter=1000))])
    clf.fit(train_df[feature_cols], train_df["is_paid_late"].fillna(0).astype(int))

    reg = Pipeline([("prep", preprocessor), ("model", GradientBoostingRegressor(random_state=42))])
    y_delay = train_df["payment_delay_days"].fillna(0).clip(lower=0, upper=RISK_THRESHOLDS["DELAY_CAP_DAYS"])
    reg.fit(train_df[feature_cols], y_delay)

    # Predict on full dataset and held-out test set
    for frame in (data, test_df):
        frame["late_prob"] = clf.predict_proba(frame[feature_cols])[:, 1]
        frame["expected_delay"] = np.clip(reg.predict(frame[feature_cols]), 0, RISK_THRESHOLDS["DELAY_CAP_DAYS"])
        frame["expected_payment_date"] = frame["due_date"] + pd.to_timedelta(np.round(frame["expected_delay"]), unit="D")

    return data, test_df


# 1. INVOICE-LEVEL RISK SCORING
def score_invoices(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    norm_delay = np.clip(data["expected_delay"], 0, RISK_THRESHOLDS["DELAY_CAP_DAYS"]) / RISK_THRESHOLDS["DELAY_CAP_DAYS"]

    data["invoice_risk_score"] = (
        100 * (RISK_THRESHOLDS["PROB_WEIGHT"] * data["late_prob"] + RISK_THRESHOLDS["DELAY_WEIGHT"] * norm_delay)
    ).round(2)

    conditions = [
        data["invoice_risk_score"] <= RISK_THRESHOLDS["LOW_MAX"],
        data["invoice_risk_score"] <= RISK_THRESHOLDS["MEDIUM_MAX"],
    ]
    data["risk_category"] = np.select(conditions, ["LOW", "MEDIUM"], default="HIGH")
    return data


# 2. CUSTOMER RISK TABLE
def build_customer_risk_table(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["unpaid_amount"] = np.where(data["is_paid"] == 0, data["total_amount"], 0.0)
    data["customer_label"] = data["customer_name"].fillna(data["customer_id"])

    cust = (
        data.groupby(["customer_id", "customer_label"], as_index=False)
        .agg(
            Risk_Score=("invoice_risk_score", "mean"),
            Outstanding=("unpaid_amount", "sum"),
            Average_Delay=("expected_delay", "mean"),
            Late_Payment_Pct=("is_paid_late", lambda x: x.mean() * 100),
        )
    )

    cust = cust.rename(columns={
        "customer_label": "Customer",
        "Risk_Score": "Risk Score (0-100)",
        "Average_Delay": "Average Delay",
        "Late_Payment_Pct": "Late Payment %",
    })[["Customer", "Risk Score (0-100)", "Outstanding", "Average Delay", "Late Payment %"]]

    for col in ["Risk Score (0-100)", "Outstanding", "Average Delay", "Late Payment %"]:
        cust[col] = cust[col].round(2)

    return cust.sort_values("Risk Score (0-100)", ascending=False).reset_index(drop=True)


# 3. VALIDATE RISK SCORE ON HELD-OUT DATA
def validate_risk_scores(df_test: pd.DataFrame) -> pd.DataFrame:
    validation = (
        df_test.groupby("risk_category", as_index=False)
        .agg(
            Invoice_Count=("is_paid_late", "count"),
            Actual_Late_Rate_Pct=("is_paid_late", lambda x: round(x.mean() * 100, 2)),
            Avg_Actual_Delay=("payment_delay_days", lambda x: round(x.mean(), 2)),
        )
    )
    order = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    validation["sort_key"] = validation["risk_category"].map(order)
    return validation.sort_values("sort_key").drop(columns="sort_key").reset_index(drop=True)


# 4 & 5. CASH-FLOW FORECAST + BEST/WORST SCENARIOS
def forecast_cash_flow(df: pd.DataFrame, as_of_date=None, horizons=(30, 60, 90)) -> pd.DataFrame:
    as_of = pd.to_datetime(as_of_date) if as_of_date else df["invoice_date"].max()
    unpaid = df[df["is_paid"] == 0].copy()

    rows = []
    for h in horizons:
        cutoff = as_of + pd.Timedelta(days=h)
        in_window = unpaid[(unpaid["expected_payment_date"] >= as_of) & (unpaid["expected_payment_date"] <= cutoff)]

        best_case = in_window["total_amount"].sum()
        worst_case = (in_window["total_amount"] * (1 - in_window["late_prob"])).sum()
        expected = (in_window["total_amount"] * (1 - 0.5 * in_window["late_prob"])).sum()

        rows.append({
            "Horizon (Days)": h,
            "Best Case": round(best_case, 2),
            "Expected Collection": round(expected, 2),
            "Worst Case": round(worst_case, 2),
        })
    return pd.DataFrame(rows)


# 6. BACK-TEST THE FORECAST
def backtest_forecast(df: pd.DataFrame, split_date=None, horizons=(30, 60, 90)) -> pd.DataFrame:
    paid = df[df["is_paid"] == 1].copy()
    split = pd.to_datetime(split_date) if split_date else (paid["payment_date"].max() - pd.Timedelta(days=90))

    # Invoices issued on/before split_date that were still unpaid as of split_date
    open_at_split = paid[(paid["invoice_date"] <= split) & (paid["payment_date"] > split)].copy()

    results = []
    for h in horizons:
        cutoff = split + pd.Timedelta(days=h)
        pred_mask = (open_at_split["expected_payment_date"] > split) & (open_at_split["expected_payment_date"] <= cutoff)
        actual_mask = (open_at_split["payment_date"] > split) & (open_at_split["payment_date"] <= cutoff)

        predicted = (open_at_split.loc[pred_mask, "total_amount"] * (1 - 0.5 * open_at_split.loc[pred_mask, "late_prob"])).sum()
        actual = open_at_split.loc[actual_mask, "total_amount"].sum()

        abs_error = abs(predicted - actual)
        mape = (abs_error / actual * 100) if actual > 0 else np.nan

        results.append({
            "Horizon (Days)": h,
            "Predicted Collection": round(predicted, 2),
            "Actual Collection": round(actual, 2),
            "Absolute Error": round(abs_error, 2),
            "MAPE (%)": round(mape, 2),
        })
    return pd.DataFrame(results)


# 7. OVERVIEW KPIs
def compute_overview_kpis(customer_table: pd.DataFrame, forecast_table: pd.DataFrame) -> dict:
    high_risk_customers = int((customer_table["Risk Score (0-100)"] >= 70).sum())
    exp_30 = float(forecast_table.loc[forecast_table["Horizon (Days)"] == 30, "Expected Collection"].values[0])
    exp_90 = float(forecast_table.loc[forecast_table["Horizon (Days)"] == 90, "Expected Collection"].values[0])

    return {
        "High-Risk Customers": high_risk_customers,
        "Expected 30-Day Collection": round(exp_30, 2),
        "Expected 90-Day Collection": round(exp_90, 2),
    }


# CHART HELPER
def plot_cash_flow_forecast(forecast_df: pd.DataFrame, save_path: str = "cashflow_forecast_chart.png"):
    x = np.arange(len(forecast_df["Horizon (Days)"]))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, forecast_df["Worst Case"], width, label="Worst Case")
    ax.bar(x, forecast_df["Expected Collection"], width, label="Expected")
    ax.bar(x + width, forecast_df["Best Case"], width, label="Best Case")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d} Days" for d in forecast_df["Horizon (Days)"]])
    ax.set_ylabel("Amount")
    ax.set_title("30 / 60 / 90-Day Cash-Flow Forecast Scenarios")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
