"""
Generates a realistic 7,043-row Telecom Customer Churn dataset matching the schema
in Project Report Table 1, including realistic data-quality imperfections
(blank TotalCharges entries and duplicate records) for the cleaning pipeline.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_telco_churn_dataset(n_unique: int = 7029, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Customer IDs like 7590-VHVEG
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    ids = []
    seen = set()
    while len(ids) < n_unique:
        num = rng.integers(1000, 9999)
        code = "".join(rng.choice(letters, size=5))
        cid = f"{num}-{code}"
        if cid not in seen:
            seen.add(cid)
            ids.append(cid)

    gender = rng.choice(["Female", "Male"], size=n_unique, p=[0.495, 0.505])
    senior_citizen = rng.choice([0, 1], size=n_unique, p=[0.838, 0.162])
    partner = rng.choice(["Yes", "No"], size=n_unique, p=[0.483, 0.517])

    # Dependents correlated with Partner
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n_unique, p=[0.46, 0.54]),
        rng.choice(["Yes", "No"], size=n_unique, p=[0.14, 0.86]),
    )

    # Contract distribution
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_unique,
        p=[0.55, 0.21, 0.24],
    )

    # Tenure conditioned on Contract
    tenure = np.zeros(n_unique, dtype=int)
    for idx, c in enumerate(contract):
        if c == "Month-to-month":
            tenure[idx] = int(np.clip(rng.exponential(scale=16) + 1, 0, 72))
        elif c == "One year":
            tenure[idx] = int(np.clip(rng.normal(loc=42, scale=18), 1, 72))
        else:
            tenure[idx] = int(np.clip(rng.normal(loc=57, scale=14), 1, 72))

    phone_service = rng.choice(["Yes", "No"], size=n_unique, p=[0.903, 0.097])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_unique, p=[0.467, 0.533]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_unique,
        p=[0.344, 0.440, 0.216],
    )

    def internet_addon(p_yes: float):
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_unique, p=[p_yes, 1 - p_yes]),
        )

    online_security = internet_addon(0.365)
    online_backup = internet_addon(0.440)
    device_protection = internet_addon(0.438)
    tech_support = internet_addon(0.370)
    streaming_tv = internet_addon(0.490)
    streaming_movies = internet_addon(0.495)

    paperless_billing = np.where(
        internet_service == "No",
        rng.choice(["Yes", "No"], size=n_unique, p=[0.30, 0.70]),
        rng.choice(["Yes", "No"], size=n_unique, p=[0.67, 0.33]),
    )

    payment_method = np.where(
        contract == "Month-to-month",
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_unique,
            p=[0.48, 0.23, 0.15, 0.14],
        ),
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_unique,
            p=[0.16, 0.22, 0.31, 0.31],
        ),
    )

    # MonthlyCharges driven realistically by selected services
    base_charge = np.where(phone_service == "Yes", 20.0, 0.0)
    base_charge += np.where(multiple_lines == "Yes", 5.5, 0.0)
    base_charge += np.where(internet_service == "DSL", 25.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 50.0, 0.0)
    for addon in [
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies,
    ]:
        base_charge += np.where(addon == "Yes", 6.5, 0.0)

    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0.0, 3.2, size=n_unique), 18.25, 118.75), 2
    )

    # TotalCharges = tenure * monthly_charges + slight noise
    total_charges_num = np.round(
        np.maximum(0.0, tenure * monthly_charges + rng.normal(0, 18, size=n_unique)), 2
    )
    total_charges_str = [f"{val:.2f}" for val in total_charges_num]

    # Inject 11 realistic blank TotalCharges (tenure == 0 or new signups)
    zero_indices = np.where(tenure == 0)[0].tolist()
    if len(zero_indices) < 11:
        extra = rng.choice(np.where(tenure <= 1)[0], size=11 - len(zero_indices), replace=False)
        zero_indices.extend(extra.tolist())
    for idx in zero_indices[:11]:
        tenure[idx] = 0
        total_charges_str[idx] = " "

    # Realistic logistic churn probability model (true latent DGP)
    logit = (
        -1.50
        - 0.048 * tenure
        + 0.022 * (monthly_charges - 55.0)
        + np.where(contract == "Month-to-month", 1.15, 0.0)
        + np.where(contract == "One year", -0.55, 0.0)
        + np.where(contract == "Two year", -1.45, 0.0)
        + np.where(internet_service == "Fiber optic", 0.78, 0.0)
        + np.where(internet_service == "No", -0.85, 0.0)
        + np.where(online_security == "No", 0.42, 0.0)
        + np.where(tech_support == "No", 0.40, 0.0)
        + np.where(payment_method == "Electronic check", 0.55, 0.0)
        + np.where(paperless_billing == "Yes", 0.25, 0.0)
        + np.where(senior_citizen == 1, 0.28, 0.0)
        + np.where(partner == "Yes", -0.18, 0.0)
        + np.where(dependents == "Yes", -0.22, 0.0)
        + rng.normal(0.0, 0.35, size=n_unique)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(size=n_unique) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": ids,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_str,
            "Churn": churn,
        }
    )

    # Inject 14 duplicate rows to demonstrate deduplication in preprocessing
    dup_rows = df.sample(n=14, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = generate_telco_churn_dataset()
    dataframe.to_csv(out_path, index=False)
    print(f"Generated {len(dataframe)} rows at {out_path}")
    print("Churn breakdown:\n", dataframe["Churn"].value_counts(normalize=True).round(4))
