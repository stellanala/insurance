"""Konfigurasi proyek: path, kolom, dan konstanta."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "medical_insurance.csv"
MODELS_DIR = ROOT / "models"
MLP_DIR = MODELS_DIR / "mlp_model"
RF_DIR = MODELS_DIR / "random_forest"
ARTIFACTS_DIR = ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

TARGET = "is_high_risk"
SEED = 42
TEST_SIZE = 0.20
VALID_SIZE = 0.15  # bagian dari data training

DISEASES = [
    "hypertension", "diabetes", "asthma", "copd", "cardiovascular_disease",
    "cancer_history", "kidney_disease", "liver_disease", "arthritis", "mental_health",
]
# ID dan leakage
EXCLUDED = [
    "person_id", "risk_score", "annual_medical_cost", "annual_premium",
    "monthly_premium", "claims_count", "avg_claim_amount", "total_claims_paid",
]
# kelompok input -> (kuota, kandidat)
GROUPS = {
    "Personal": (3, ["age", "sex", "region", "urban_rural"]),
    "Socioeconomic": (3, ["income", "education", "marital_status", "employment_status",
                          "household_size", "dependents"]),
    "Health": (6, ["bmi", "smoker", "alcohol_freq", "systolic_bp", "diastolic_bp", "ldl", "hba1c"]),
    "Medical History": (6, ["chronic_count", *DISEASES, "visits_last_year",
                            "hospitalizations_last_3yrs", "days_hospitalized_last_3yrs",
                            "medication_count", "proc_imaging_count", "proc_surgery_count",
                            "proc_physio_count", "proc_consult_count", "proc_lab_count",
                            "had_major_procedure"]),
    "Insurance": (2, ["plan_type", "network_tier", "deductible", "copay", "policy_term_years",
                      "policy_changes_last_2yrs", "provider_quality"]),
}
