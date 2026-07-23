# train_kmeans.py
import os, json, argparse, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

FEATURES = ["Revenue", "Margin", "Discount Uplift", "ROI"]

def _resolve_investment_column(df: pd.DataFrame) -> str:
    if "Dollor Investment" in df.columns:
        return "Dollor Investment"
    if "Dollar Investment" in df.columns:
        return "Dollar Investment"
    raise ValueError("Input data must contain 'Dollor Investment' or 'Dollar Investment' column.")

def _compute_roi(df: pd.DataFrame) -> pd.DataFrame:
    inv_col = _resolve_investment_column(df)
    df = df.copy()
    df["ROI"] = df["Margin"] / df[inv_col].replace(0, np.nan)
    df["ROI"] = df["ROI"].fillna(0)
    return df

def _compute_performance_score(df_region: pd.DataFrame) -> pd.Series:
    # Same weighting as your app
    return (
        0.4 * df_region["Revenue"].rank(pct=True) +
        0.2 * df_region["Margin"].rank(pct=True) +
        0.2 * df_region["Discount Uplift"].rank(pct=True) +
        0.2 * df_region["ROI"].rank(pct=True)
    )

def train_region(df_region: pd.DataFrame, n_clusters: int, random_state: int):
    scaler = StandardScaler()
    X = scaler.fit_transform(df_region[FEATURES])

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    raw_labels = kmeans.fit_predict(X)

    # Stable relabel map learned on training data
    perf = _compute_performance_score(df_region)
    df_tmp = df_region.copy()
    df_tmp["raw_label"] = raw_labels
    df_tmp["PerformanceScore"] = perf

    # Mean performance per raw cluster, lower score → lower label (0..k-1)
    cluster_perf = df_tmp.groupby("raw_label")["PerformanceScore"].mean().sort_values()
    relabel = {int(old): int(new) for new, old in enumerate(cluster_perf.index)}

    return scaler, kmeans, relabel

def save_artifacts(output_dir: str, region: str, scaler, kmeans, relabel_map: dict):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{region}_scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(output_dir, f"{region}_kmeans.pkl"), "wb") as f:
        pickle.dump(kmeans, f)
    with open(os.path.join(output_dir, f"{region}_relabel.json"), "w") as f:
        json.dump(relabel_map, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Train per-region KMeans and save artifacts.")
    parser.add_argument("--input_csv", required=True, help="Path to training CSV with Region/Revenue/Margin/Discount Uplift/Investment columns.")
    parser.add_argument("--output_dir", default="artifacts/kmeans", help="Where to store *.pkl and *_relabel.json")
    parser.add_argument("--n_clusters", type=int, default=5)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if "Region" not in df.columns:
        raise ValueError("Input CSV must contain a 'Region' column.")

    # Compute ROI; verify required features
    df = _compute_roi(df)
    missing = [c for c in ["Revenue", "Margin", "Discount Uplift"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for region in sorted(df["Region"].dropna().unique()):
        df_r = df[df["Region"] == region].copy()
        if df_r.empty:
            continue
        # Ensure features exist and are numeric
        for col in FEATURES:
            df_r[col] = pd.to_numeric(df_r[col], errors="coerce").fillna(0.0)

        scaler, kmeans, relabel = train_region(df_r, args.n_clusters, args.random_state)
        save_artifacts(args.output_dir, region, scaler, kmeans, relabel)
        print(f"[OK] Trained & saved artifacts for region: {region}")

if __name__ == "__main__":
    main()
