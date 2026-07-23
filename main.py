# FastAPI and related libraries for building the web application
from fastapi import FastAPI, Request, Form, Depends, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
# Scientific and plotting libraries for optimization and data visualization
from scipy.optimize import minimize, Bounds, NonlinearConstraint, differential_evolution
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import seaborn as sns
import uuid
import os
import json
from pathlib import Path
# Typing and session management
from typing import Dict, Any, Tuple, Optional, List
from starlette.middleware.sessions import SessionMiddleware
import random
import pickle

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
KMEANS_MODELS_DIR = os.environ.get("KMEANS_MODELS_DIR", str(BASE_DIR / "artifacts" / "kmeans"))

# Set the global Matplotlib style for consistent, clean plots
plt.style.use('seaborn-v0_8-whitegrid')

# Initialize the FastAPI app instance
app = FastAPI()
# Add session middleware with a placeholder secret key (must be changed in production)
app.add_middleware(SessionMiddleware, secret_key="a-very-secret-key-please-change-me")

# Ensure required directories exist for static files and templates
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

# Mount the static files directory and set up the Jinja2 templates engine
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# In-memory storage for user sessions (use persistent DB in production)
sessions: Dict[str, Dict[str, Any]] = {}

# Toggle for verbose output during optimization (useful for debugging)
OPTIMIZER_VERBOSE_DEBUG = False # Set to True for detailed optimizer console output

# --- Generic Helper Functions ---

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

# Retailer Clustering Function 
# Cluster retailers within each region based on performance metrics using KMeans
# Also computes a performance score and re-labels clusters by their average score

def _resolve_investment_column(df: pd.DataFrame) -> str:
    if "Dollor Investment" in df.columns:
        return "Dollor Investment"
    if "Dollar Investment" in df.columns:
        return "Dollar Investment"
    # Fall back to creating it if missing (keeps your app resilient)
    df["Dollor Investment"] = 0.0
    return "Dollor Investment"

def _load_region_artifacts(region: str, models_dir: str = KMEANS_MODELS_DIR):
    scaler_path = os.path.join(models_dir, f"{region}_scaler.pkl")
    kmeans_path = os.path.join(models_dir, f"{region}_kmeans.pkl")
    relabel_path = os.path.join(models_dir, f"{region}_relabel.json")

    if not (os.path.exists(scaler_path) and os.path.exists(kmeans_path)):
        raise FileNotFoundError(
            f"Missing artifacts for region '{region}'. Expected:\n"
            f"  {scaler_path}\n  {kmeans_path}\n"
            f"Run: python train_kmeans.py --input_csv data/retailers_training.csv"
        )

    with open(scaler_path, "rb") as f: scaler = pickle.load(f)
    with open(kmeans_path, "rb") as f: kmeans = pickle.load(f)
    relabel = None
    if os.path.exists(relabel_path):
        with open(relabel_path, "r") as f: relabel = json.load(f)
        # keys in JSON are strings; normalize to int→int
        relabel = {int(k): int(v) for k, v in relabel.items()}
    return scaler, kmeans, relabel

def cluster_retailers_by_region(retailers_df: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    df = retailers_df.copy()
    print("Dataframe prepared")
    print(df)
    df["Cluster"] = -1  # default

    inv_col = _resolve_investment_column(df)
    print(df["Region"].dropna().unique())

    for region in df["Region"].dropna().unique():
        print(f"Clustering Region : {region}")
        region_df = df[df["Region"] == region].copy()

        # Compute ROI (same as training)
        region_df["ROI"] = region_df["Margin"] / region_df[inv_col].replace(0, np.nan)
        region_df["ROI"] = region_df["ROI"].fillna(0)

        features = ["Revenue", "Margin", "Discount Uplift", "ROI"]

        # Load pretrained artifacts
        scaler, kmeans, relabel = _load_region_artifacts(region, KMEANS_MODELS_DIR)
        print("Model Loaded")

        # Ensure numeric inputs
        for col in features:
            region_df[col] = pd.to_numeric(region_df[col], errors="coerce").fillna(0.0)

        print("Performing scaling operation")

        X = scaler.transform(region_df[features])
        print("Clustreing")
        raw_labels = kmeans.predict(X)

        # Stable relabel if available; else fall back to dynamic relabel using current data
        if relabel is not None:
            region_df["Cluster"] = [relabel.get(int(lbl), int(lbl)) for lbl in raw_labels]
        else:
            # Fallback: derive performance-based relabel on the fly
            perf = (
                0.4 * region_df["Revenue"].rank(pct=True) +
                0.2 * region_df["Margin"].rank(pct=True) +
                0.2 * region_df["Discount Uplift"].rank(pct=True) +
                0.2 * region_df["ROI"].rank(pct=True)
            )
            tmp = region_df.copy()
            tmp["raw_label"] = raw_labels
            tmp["PerformanceScore"] = perf
            cluster_perf = tmp.groupby("raw_label")["PerformanceScore"].mean().sort_values()
            dyn_relabel = {old: new for new, old in enumerate(cluster_perf.index)}
            region_df["Cluster"] = [dyn_relabel[int(lbl)] for lbl in raw_labels]

        # Write clusters back
        print("Updating Dataframe")
        df.loc[region_df.index, "Cluster"] = region_df["Cluster"]
    print(df)

    return df

# Plot to Base64 Encoder
# Converts a Matplotlib figure to a base64-encoded PNG string for embedding in HTML
def save_plot_to_base64(fig: plt.Figure) -> str:
    """Saves a Matplotlib figure to a base64 encoded string."""
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig) # Close the figure to free memory
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return img_str

# Value Formatting Utility
# Format numerical values into user-friendly strings for display
# Supports currency, units, percentage, and general float formatting
def format_value(value, kind="currency", currency_symbol="₹"):
    if pd.isna(value) or value == '' or value is None: return ''
    try:
        val_float = float(value)
        if kind == "currency": return f"{currency_symbol}{val_float:,.2f}"
        elif kind == "units": return f"{val_float:,.0f}"
        elif kind == "percentage": return f"{val_float:.2f}%"
        elif kind == "general_float": return f"{val_float:,.2f}"
        else: return str(value)
    except (ValueError, TypeError): return str(value)


# Generate synthetic retailer-level data with randomized pricing, volume, and uplift.
# This simulates realistic retailer behaviors and metrics across regions.
def generate_retailer_level_data(retailer_names: List[str],retailer_regions_map: Dict[str, List[str]] = None) -> pd.DataFrame:
    data_list = []
    for name in retailer_names:
        # Seed the random generator with the retailer's name hash for reproducibility.
        np.random.seed(hash(name) % (2**32 - 1))
        # Simulate total forecast base volume (e.g., total transactions or baskets).
        total_base_volume = np.random.randint(50000, 200000)
        
        # Logic changed from 'average list price' to 'sum of list prices' to represent a basket of goods.
        # This, combined with higher uplift, allows for more significant optimization results.

        # Each retailer sells a basket of 3–5 products, prices drawn from a uniform distribution.
        num_prices = np.random.randint(3, 6) # Each retailer sells a mix of 3-5 key products.
        list_prices = np.round(np.random.uniform(25, 75, num_prices), 2)
        sum_list_price = np.sum(list_prices)

        # Simulate average cost-of-goods-sold ratio to estimate profit margin.
        avg_cogs_ratio = np.random.uniform(0.4, 0.6) # Lower COGS for better margin potential.
        sum_cogs = np.round(sum_list_price * avg_cogs_ratio, 2)
        
        # Increased discount uplift for more impactful promotions.
        # Simulate retailer-specific uplift in sales volume due to discounting.
        discount_uplift = np.round(np.random.uniform(2.5, 5.5), 4)
        
        units = total_base_volume # 'Units' can be interpreted as 'baskets' or 'transactions'.
        revenue = units * sum_list_price
        margin = revenue - (units * sum_cogs)
        # Determine the region of the retailer based on the mapping.
        region=""
        if name in retailer_regions_map['North']:
            region = "North"
        elif name in retailer_regions_map['South']:
            region = "South"
        elif name in retailer_regions_map['East']:
            region = "East"
        else:
            region = "West"
        # Compile all metrics into a dictionary for this retailer.
        data = {
            'Retailer Name': name, 'Forecast Avg. Base Volume': int(total_base_volume),
            'Units': int(units), 
            'Per Unit COGS': sum_cogs, # This is now 'Per-Basket COGS'
            'List/ Base Price': sum_list_price, # This now holds the SUM of prices for the basket.
            'Per Unit Selling Price': sum_list_price, # Now 'Per-Basket Selling Price'
            'Discount': 0.0, 'Revenue': np.round(revenue, 2),
            'Per Unit Margin': np.round(sum_list_price - sum_cogs, 2), # Now 'Per-Basket Margin'
            'Margin': np.round(margin, 2),
            'Per Unit Rebate': 0.0, 'Dollor Investment': 0.0, 'Discount Uplift': discount_uplift,
            'Tactic Uplift': 1.0,
            'Region': region,
        }
        data_list.append(data)
    return pd.DataFrame(data_list)

# Define region names and initialize data structures for region-retailer mapping.

with open(DATA_DIR / "region_map.json", "r", encoding="utf-8") as region_map_file:
    retailer_regions_map = json.load(region_map_file)
print(len(retailer_regions_map))

# Generate the complete synthetic retailer dataset and apply clustering.
retailer_df_main = pd.read_csv(DATA_DIR / "retailers_training.csv")
retailer_df = cluster_retailers_by_region(retailer_df_main, n_clusters=5)


# Define readable labels for cluster indices.
cluster_names = {
    0: "Low Performer",
    1: "Mid Performer",
    2: "High Potential",
    3: "High Performer",
    4: "Opportunistic"
}
retailer_df["Cluster Name"] = retailer_df["Cluster"].map(cluster_names)
retailer_df_main=retailer_df
print(retailer_df_main)

# Core function for optimizing discount allocation across retailers.
# Uses multiple fallback strategies (SLSQP, Trust-Constr, Differential Evolution) with constraints.
def optimize_discounts_retailer(df_input_planned: pd.DataFrame, max_investment: float,
                                lower_discount_pct: float, upper_discount_pct: float,
                                optimization_goal: str = "Revenue",
                                flow_type: str = 'retailer') -> Tuple[pd.DataFrame, Optional[str]]:
    # This function is the `optimize_discounts_hybrid` from the original retailer code.
    # It is kept separate to adhere to the request of not mixing the core logic.

    # Validate input discount ranges and investment limits before proceeding.


    df_planned_static_values = df_input_planned.copy()
    planned_margins_per_retailer = df_planned_static_values['Margin'].values.astype(float)
    planned_margins_per_retailer = np.nan_to_num(planned_margins_per_retailer, nan=0.0)
    df_opt = df_input_planned.copy()

    if not (0 <= lower_discount_pct <= 100 and 0 <= upper_discount_pct <= 100 and lower_discount_pct <= upper_discount_pct):
        return pd.DataFrame(), "Input Error: Invalid discount range. Ensure 0 <= Lower <= Upper <= 100."
    if max_investment < 0:
        return pd.DataFrame(), "Input Error: Maximum investment cannot be negative."

    # Estimate the minimum required investment at lower discount bounds to ensure feasibility.

    if lower_discount_pct > 1e-6:
        df_temp_check = df_planned_static_values[df_planned_static_values['Forecast Avg. Base Volume'] > 0].copy()
        if not df_temp_check.empty:
            hypothetical_units_at_lower_bound = df_temp_check['Forecast Avg. Base Volume'] * \
                                                np.exp(df_temp_check['Discount Uplift'] * lower_discount_pct / 100) * \
                                                df_temp_check['Tactic Uplift']
            investment_at_lower_bound = (lower_discount_pct / 100) * df_temp_check['List/ Base Price'] * \
                                        hypothetical_units_at_lower_bound
            min_required_investment = investment_at_lower_bound.sum()
            if min_required_investment > max_investment + 1e-3:
                return pd.DataFrame(), (
                    f"Configuration Issue: Applying the minimum discount of {lower_discount_pct:.2f}% to all selected retailers "
                    f"requires an investment of approx. {format_value(min_required_investment)}, "
                    f"which exceeds the maximum allowed investment of {format_value(max_investment)} for this selection. "
                    "Suggestions: Increase Max Investment, or reduce the Lower Discount Range for selected retailers."
                )

    num_retailers = len(df_opt)
    if num_retailers == 0:
        return pd.DataFrame(), "No retailers selected for optimization."
    
    # Initialize optimization variables (discounts) with midpoint of the allowed range.

    x0 = np.full(num_retailers, np.clip((lower_discount_pct + upper_discount_pct) / 2, lower_discount_pct, upper_discount_pct))
    bounds_list = [(lower_discount_pct, upper_discount_pct)] * num_retailers
    
    # Relax margin constraint based on the optimization goal for more aggressive optimization
    # Set margin tolerance based on the optimization goal and flow type.
    if flow_type == 'retailer':
        if optimization_goal == "Revenue":
            margin_tolerance_factor = 0.60 # More aggressive: allow up to 60% margin drop for max revenue
        elif optimization_goal == "Both":
            margin_tolerance_factor = 0.20 # Balanced: allow up to 20% margin drop
        else: # "Margin"
            margin_tolerance_factor = 0.02 # Stricter: keep it very tight (2% drop) when goal is to maximize margin
    else: # product flow
        margin_tolerance_factor = 0.1 # Keep original tolerance for product optimization
        
    MARGIN_CONSTRAINT_TOLERANCE = margin_tolerance_factor * np.abs(planned_margins_per_retailer)

    # Compute all relevant metrics (units, revenue, margin, investment) for a given set of discounts.

    def calculate_all_metrics_for_optimizer(current_discount_percentages_raw):
        current_discount_percentages = np.clip(current_discount_percentages_raw, lower_discount_pct, upper_discount_pct)
        base_volumes = df_planned_static_values['Forecast Avg. Base Volume'].values
        discount_uplifts = df_planned_static_values['Discount Uplift'].values
        tactic_uplifts = df_planned_static_values['Tactic Uplift'].values
        list_prices = df_planned_static_values['List/ Base Price'].values
        cogs_per_unit = df_planned_static_values['Per Unit COGS'].values

        retailer_optimized_units = base_volumes * np.exp(discount_uplifts * current_discount_percentages / 100) * tactic_uplifts
        retailer_absolute_discount_value_per_unit = list_prices * current_discount_percentages / 100
        retailer_net_selling_price_per_unit = np.maximum(1e-6, list_prices - retailer_absolute_discount_value_per_unit)

        retailer_optimized_revenues = retailer_optimized_units * retailer_net_selling_price_per_unit
        retailer_optimized_cogs_total = retailer_optimized_units * cogs_per_unit
        retailer_optimized_margins = retailer_optimized_revenues - retailer_optimized_cogs_total

        total_revenue = np.sum(retailer_optimized_revenues)
        total_margin = np.sum(retailer_optimized_margins)
        total_investment_cost = np.sum(retailer_absolute_discount_value_per_unit * retailer_optimized_units)
        return total_revenue, total_investment_cost, total_margin, retailer_optimized_margins

    # Define the objective function to minimize: Revenue, Margin, or a combination.
    def objective_function(current_discount_percentages):
        total_revenue, _, total_margin, _ = calculate_all_metrics_for_optimizer(current_discount_percentages)
        planned_total_revenue = np.sum(df_planned_static_values['Revenue'].values)
        planned_total_margin = np.sum(df_planned_static_values['Margin'].values)
        obj_val = 0
        if optimization_goal == "Margin":
            obj_val = -total_margin
        elif optimization_goal == "Both":
            # Using a product of relative gains to ensure balanced growth.
            # This is more sensitive than a simple weighted average.
            rel_revenue = total_revenue / planned_total_revenue if planned_total_revenue > 1e-6 else 1.0
            rel_margin = total_margin / planned_total_margin if planned_total_margin > 1e-6 else 1.0
            obj_val = -(rel_revenue * rel_margin) # Maximize the product of the relative gains
        else:
            obj_val = -total_revenue
        return obj_val if np.isfinite(obj_val) else 1e12
    
    # Constraint function to ensure total investment does not exceed the specified maximum.
    def investment_constraint_func(current_discount_percentages):
        _, total_investment_cost, _, _ = calculate_all_metrics_for_optimizer(current_discount_percentages)
        return max_investment - (total_investment_cost if np.isfinite(total_investment_cost) else max_investment + 1)
    
    # Constraint function to prevent margin drops beyond the acceptable tolerance.
    def retailer_margin_constraint_func(current_discount_percentages):
        _, _, _, retailer_optimized_margins = calculate_all_metrics_for_optimizer(current_discount_percentages)
        constraint_values = retailer_optimized_margins - (planned_margins_per_retailer - MARGIN_CONSTRAINT_TOLERANCE)
        return np.nan_to_num(constraint_values, nan=-1e9)
    
    # Define constraints for SLSQP optimizer.
    constraints_slsqp = [{'type': 'ineq', 'fun': investment_constraint_func}, {'type': 'ineq', 'fun': retailer_margin_constraint_func}]

    # Attempt primary optimization using SLSQP method with defined constraints.
    result = minimize(objective_function, x0, method='SLSQP', bounds=bounds_list, constraints=constraints_slsqp, options={'disp': OPTIMIZER_VERBOSE_DEBUG, 'ftol': 1e-6, 'maxiter': 500})

    # Fallback to trust-constr optimizer if SLSQP fails.
    if not result.success:
        try:
            bounds_trust_constr = Bounds([b[0] for b in bounds_list], [b[1] for b in bounds_list])
            nonlinear_constraints_trust_constr = [NonlinearConstraint(investment_constraint_func, 0, np.inf), NonlinearConstraint(retailer_margin_constraint_func, 0, np.inf)]
            result_trust = minimize(objective_function, x0, method='trust-constr', bounds=bounds_trust_constr, constraints=nonlinear_constraints_trust_constr, options={'disp': OPTIMIZER_VERBOSE_DEBUG, 'gtol': 1e-6, 'maxiter': 500})
            if result_trust.success: result = result_trust
        except Exception: pass

    # Final fallback using Differential Evolution with penalty if previous attempts fail.
    if not result.success:
        def penalized_objective(x):
            return objective_function(x) + 1e6 * (max(0, -investment_constraint_func(x)) + np.sum(np.maximum(0, -retailer_margin_constraint_func(x))))
        try:
            result_de = differential_evolution(penalized_objective, bounds_list, maxiter=1000, popsize=15, atol=1e-6, tol=1e-6, polish=True, disp=OPTIMIZER_VERBOSE_DEBUG, seed=42)
            if result_de.success and investment_constraint_func(result_de.x) >= -1e-3 and np.all(retailer_margin_constraint_func(result_de.x) >= -1e-3):
                result = result_de
        except Exception: pass

    # If any optimizer succeeded, calculate and attach optimized metrics to the dataframe.
    if result.success or (optimization_goal == "Both" and hasattr(result, 'x') and result.x is not None):
        optimized_discounts_final = np.round(np.clip(result.x, lower_discount_pct, upper_discount_pct), 2)
        df_opt['Optimized Discount'] = optimized_discounts_final
        final_total_revenue, final_total_investment, final_total_margin, final_retailer_margins = calculate_all_metrics_for_optimizer(optimized_discounts_final)
        df_opt['Optimized Units'] = (df_planned_static_values['Forecast Avg. Base Volume'].values * np.exp(df_planned_static_values['Discount Uplift'].values * optimized_discounts_final / 100) * df_planned_static_values['Tactic Uplift'].values)
        df_opt['Optimized Per Unit Selling Price'] = np.maximum(1e-6, df_planned_static_values['List/ Base Price'].values * (1 - optimized_discounts_final / 100))
        df_opt['Optimized Revenue'] = df_opt['Optimized Units'] * df_opt['Optimized Per Unit Selling Price']
        df_opt['Optimized Margin'] = final_retailer_margins
        df_opt['investment'] = ((df_planned_static_values['List/ Base Price'].values * optimized_discounts_final / 100) * df_opt['Optimized Units'])
        return df_opt, None
    else:
        # If all optimization attempts fail, return error message with failure reason.
        return pd.DataFrame(), f"Optimization failed. The optimizer message was: {result.message}. This can happen if constraints are too tight."

# --- Product-Specific Data and Functions ---

# Generate synthetic product-level data for different sub-categories.
# Each product is simulated with base volume, pricing, COGS, and discount uplift parameters.
def generate_product_data(product_names: List[str], base_volume_range: tuple, list_price_range: tuple, cogs_ratio_range: tuple, discount_uplift_range: tuple):
    data_list = []
    for name in product_names:
        # Seed random generator with hashed product name to ensure reproducible values.
        np.random.seed(hash(name) % (2**32 - 1))

        # Simulate base volume (e.g., demand forecast) within the given range.
        base_volume = np.random.randint(base_volume_range[0], base_volume_range[1])
        # Randomly assign a list/base price from the provided range.
        list_price = np.round(np.random.uniform(list_price_range[0], list_price_range[1]), 2)
        # Calculate cost of goods sold (COGS) using a ratio of list price.
        cogs = np.round(list_price * np.random.uniform(cogs_ratio_range[0], cogs_ratio_range[1]), 2)
        # Simulate expected uplift in units sold due to discounting.
        discount_uplift = np.round(np.random.uniform(discount_uplift_range[0], discount_uplift_range[1]), 4)
        # Calculate revenue and margin based on simulated values.
        revenue = base_volume * list_price
        margin = revenue - (base_volume * cogs)
        # Package all simulated metrics for a single product into a dictionary.
        data = {
            'PL4 Sub-Category': name, 'Forecast Avg. Base Volume': base_volume, 'Units': base_volume,
            'Per Unit COGS': cogs, 'List/ Base Price': list_price, 'Per Unit Selling Price': list_price,
            'Discount': 0.0, 'Revenue': revenue, 'Per Unit Margin': list_price - cogs, 'Margin': margin,
            'Per Unit Rebate': 0.0, 'Dollor Investment': 0.0, 'Discount Uplift': discount_uplift, 'Tactic Uplift': 1.0
        }
        data_list.append(data)
    return pd.DataFrame(data_list)

# Define product categories and generate synthetic data for each using realistic parameters.
product_categories_map = {
    "Tea": generate_product_data(['Assam Gold', 'Darjeeling First Flush', 'Masala Chai', 'Green Tea Classic', 'Earl Grey Imperial'], (500,2500), (200,800), (0.4,0.6), (1.5,4.0)),
    "Poha": generate_product_data(['Classic Poha', 'Thick Poha', 'Red Rice Poha', 'Organic Poha'], (2000,10000), (40,120), (0.5,0.7), (2.0,5.0)),
    "Coffee": generate_product_data(['Espresso Beans', 'Arabica Gold', 'Instant Classic', 'Decaf Smooth'], (800,3000), (150,500), (0.3,0.5), (1.2,3.5)),
    "Spices": generate_product_data(['Turmeric Powder', 'Chilli Powder', 'Garam Masala', 'Cumin Seeds'], (1000,7000), (50,250), (0.2,0.4), (1.8,4.5)),
}

# Optimize discount allocation for product-level data using the same logic as the retailer optimizer.
# Internally reuses the retailer optimizer to avoid code duplication.
def optimize_discounts_product(df_input_planned: pd.DataFrame, max_investment: float,
                                lower_discount_pct: float, upper_discount_pct: float,
                                optimization_goal: str = "Revenue") -> Tuple[pd.DataFrame, Optional[str]]:
    # This is the `optimize_discounts_hybrid` from the original product code.
    # The logic is identical to the retailer version, just with product column names.
    # To avoid code duplication in this example, we rename columns and call the retailer function.

    # Temporarily rename 'PL4 Sub-Category' to 'Retailer Name' to reuse the common optimizer logic.
    df_input_planned_renamed = df_input_planned.rename(columns={'PL4 Sub-Category': 'Retailer Name'})
    # Call the shared discount optimization logic with flow_type set to 'product'.
    df_opt_renamed, error_msg = optimize_discounts_retailer(
        df_input_planned_renamed, max_investment, lower_discount_pct, upper_discount_pct, optimization_goal,
        flow_type='product'
    )
    if error_msg:
        return pd.DataFrame(), error_msg
    # Rename column back to 'PL4 Sub-Category' in the output dataframe.
    df_opt_final = df_opt_renamed.rename(columns={'Retailer Name': 'PL4 Sub-Category'})
    return df_opt_final, None

# --- Generic Plotting Functions ---

# Create a grouped bar plot comparing planned and optimized values (e.g., revenue, margin) per item.
# Returns the plot as a base64-encoded PNG string.
def create_generic_bar_plot(df_optimized: pd.DataFrame, df_planned_subset: pd.DataFrame, item_col: str, value_col: str, plot_title: str, palette: dict) -> str:
    if df_optimized.empty or df_planned_subset.empty: return ""

    # Merge planned and optimized dataframes on the item column, aligning corresponding values.
    merged_df = pd.merge(
        df_planned_subset[[item_col, value_col]].rename(columns={value_col: f'Planned {value_col}'}),
        df_optimized[[item_col, f'Optimized {value_col}']],
        on=item_col, how='left'
    )

    # Fill any missing optimized values with planned values to ensure complete comparison.
    merged_df[f'Optimized {value_col}'] = merged_df[f'Optimized {value_col}'].fillna(merged_df[f'Planned {value_col}'])

    # Convert the dataframe to long format for seaborn plotting (Planned vs Optimized).
    plot_df = merged_df.melt(id_vars=item_col, var_name=f'{value_col} Type', value_name=f'{value_col} Value')

    # Create a seaborn bar plot with rotated x-axis labels for better readability.
    fig, ax = plt.subplots(figsize=(max(10, len(merged_df[item_col]) * 0.8), 6))
    sns.barplot(data=plot_df, x=item_col, y=f'{value_col} Value', hue=f'{value_col} Type', ax=ax, palette=palette)
    ax.set_title(plot_title, fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=9); plt.yticks(fontsize=9)

    # Return the rendered figure as a base64-encoded string.
    fig.tight_layout(); return save_plot_to_base64(fig)


# Generate side-by-side bar charts highlighting top/bottom performers by revenue %, margin %, and discount.
# Returns a dictionary with base64-encoded images.
def create_top_bottom_performers_charts(df_optimized: pd.DataFrame, df_planned_subset: pd.DataFrame, item_col: str) -> Dict[str, str]:
    plots = {k: "" for k in ['revenue_increase', 'margin_increase', 'optimized_discount_applied']}
    if df_optimized.empty or df_planned_subset.empty: return plots

    # Prepare planned data subset and rename relevant columns.
    df_planned_selected = df_planned_subset[[item_col, 'Revenue', 'Margin']].copy().rename(columns={'Revenue': 'Revenue_planned', 'Margin': 'Margin_planned'})
    df_optimized_selected = df_optimized[[item_col, 'Optimized Revenue', 'Optimized Margin', 'Optimized Discount']].copy()

    # Merge planned and optimized metrics into a single dataframe for comparison.
    merged_df = pd.merge(df_planned_selected, df_optimized_selected, on=item_col, how='left')

    # Fill missing optimized values with corresponding planned defaults.
    merged_df.fillna({'Optimized Revenue': merged_df['Revenue_planned'], 'Optimized Margin': merged_df['Margin_planned'], 'Optimized Discount': 0}, inplace=True)

    # Compute percentage increase in revenue and margin to assess optimization impact.
    merged_df['Revenue Increase %'] = np.where(np.abs(merged_df['Revenue_planned']) > 1e-6, ((merged_df['Optimized Revenue'] - merged_df['Revenue_planned']) / merged_df['Revenue_planned']) * 100, 1000.0)
    merged_df['Margin Increase %'] = np.where(np.abs(merged_df['Margin_planned']) > 1e-6, ((merged_df['Optimized Margin'] - merged_df['Margin_planned']) / merged_df['Margin_planned']) * 100, 1000.0)
    merged_df.fillna({'Revenue Increase %': 0, 'Margin Increase %': 0}, inplace=True)
    
    # Limit the number of items to show to avoid overcrowding in plots.
    num_items_to_show = min(5, len(merged_df))
    if num_items_to_show == 0: return plots

    # Helper function to generate top/bottom bar plots for a given metric.
    def create_bar_subplot(data_series: pd.Series, title_suffix: str, palette_pair: Tuple[str, str], ax_pair: np.ndarray):
        df_plot_top = data_series.nlargest(num_items_to_show).reset_index()
        df_plot_bottom = data_series.nsmallest(num_items_to_show).reset_index()
        if not df_plot_top.empty:
            sns.barplot(data=df_plot_top, x=data_series.name, y=item_col, ax=ax_pair[0], palette=palette_pair[0], hue=item_col, legend=False, dodge=False)
            ax_pair[0].set_title(f'Top {num_items_to_show} by {title_suffix}'); ax_pair[0].set_ylabel('')
        if not df_plot_bottom.empty:
            sns.barplot(data=df_plot_bottom, x=data_series.name, y=item_col, ax=ax_pair[1], palette=palette_pair[1], hue=item_col, legend=False, dodge=False)
            ax_pair[1].set_title(f'Bottom {num_items_to_show} by {title_suffix}'); ax_pair[1].set_ylabel('')

    # Create individual bar plots for revenue, margin, and discount increase/decrease.
    fig_rev, ax_rev = plt.subplots(1, 2, figsize=(12, max(4, num_items_to_show * 0.8))); create_bar_subplot(merged_df.set_index(item_col)['Revenue Increase %'], 'Revenue Increase %', ("Greens_r", "Reds_r"), ax_rev)
    fig_rev.tight_layout(); plots['revenue_increase'] = save_plot_to_base64(fig_rev)

    # Create individual bar plots for revenue, margin, and discount increase/decrease.
    fig_mar, ax_mar = plt.subplots(1, 2, figsize=(12, max(4, num_items_to_show * 0.8))); create_bar_subplot(merged_df.set_index(item_col)['Margin Increase %'], 'Margin Increase %', ("Blues_r", "Oranges_r"), ax_mar)
    fig_mar.tight_layout(); plots['margin_increase'] = save_plot_to_base64(fig_mar)

    # Create individual bar plots for revenue, margin, and discount increase/decrease.
    fig_disc, ax_disc = plt.subplots(1, 2, figsize=(12, max(4, num_items_to_show * 0.8))); create_bar_subplot(merged_df.set_index(item_col)['Optimized Discount'], 'Optimized Discount (%)', ("Purples_r", "Greys_r"), ax_disc)
    fig_disc.tight_layout(); plots['optimized_discount_applied'] = save_plot_to_base64(fig_disc)
    return plots

# Generate a pie chart showing investment allocation by item.
# Handles edge cases where no meaningful investment data is available.
def create_investment_allocation_pie_chart(df_optimized: pd.DataFrame, item_col: str) -> str:

    # Return an empty plot message if investment data is not available or negligible.
    if df_optimized.empty or 'investment' not in df_optimized.columns or df_optimized['investment'].sum() < 1e-6:
        fig, ax = plt.subplots(figsize=(10, 7)); ax.text(0.5, 0.5, "No investment data available.", ha='center', va='center'); return save_plot_to_base64(fig)

    fig, ax = plt.subplots(figsize=(10, 7))

    # Aggregate investment values by item.
    investment_data = df_optimized.groupby(item_col)['investment'].sum()
    investment_data = investment_data[investment_data > 1e-6]

    # Handle the case where all investment values are too small to display.
    if investment_data.empty:
        ax.text(0.5,0.5, "No significant investment to display.", ha='center', va='center'); return save_plot_to_base64(fig)
    
    plot_data = investment_data

    # Combine minor items into "Others" if there are too many to display clearly.
    if len(investment_data) > 7:
        top_n = investment_data.nlargest(6)
        others_sum = investment_data[~investment_data.index.isin(top_n.index)].sum()
        plot_data = pd.concat([top_n, pd.Series([others_sum], index=['Others (Combined)'])])
    
    # Draw pie chart with enhanced formatting and central whitespace.
    ax.pie(plot_data, labels=plot_data.index, autopct='%1.1f%%', startangle=140, pctdistance=0.85)
    ax.set_title(f'Investment Allocation by {item_col.split(" ")[0]} (Selected Items)', fontsize=14)
    centre_circle = plt.Circle((0,0),0.70,fc='white')
    fig.gca().add_artist(centre_circle)
    fig.tight_layout(); return save_plot_to_base64(fig)


# Generate a dual-axis line plot showing hypothetical revenue and margin growth across uniform discount levels.
# Simulates how discounting affects volume and profitability for selected items.
def create_cumulative_growth_curve(df_planned_subset: pd.DataFrame) -> str:
    if df_planned_subset.empty: return ""
    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Define discount levels ranging from 0% to 50% in 5% steps.
    discount_levels = np.linspace(0, 50, 11)

    # Extract relevant numeric columns needed for simulation calculations.
    base_vol = df_planned_subset['Forecast Avg. Base Volume'].astype(float).values
    uplift = df_planned_subset['Discount Uplift'].astype(float).values
    tactic_up = df_planned_subset['Tactic Uplift'].astype(float).values
    list_price = df_planned_subset['List/ Base Price'].astype(float).values
    cogs = df_planned_subset['Per Unit COGS'].astype(float).values
    total_rev_points, total_marg_points = [], []

    # Calculate total revenue and margin for each discount level using uplift models.
    for d_pct in discount_levels:
        current_rev_total = np.sum(base_vol * np.exp(uplift * d_pct/100) * tactic_up * (list_price * (1-d_pct/100)))
        current_marg_total = np.sum(base_vol * np.exp(uplift * d_pct/100) * tactic_up * (list_price * (1-d_pct/100) - cogs))
        total_rev_points.append(current_rev_total); total_marg_points.append(current_marg_total)

    # Plot total revenue on the primary Y-axis and total margin on the secondary Y-axis.
    ax1.plot(discount_levels, total_rev_points, color='tab:blue', marker='o', label='Total Revenue')
    # Plot total revenue on the primary Y-axis and total margin on the secondary Y-axis.
    ax2 = ax1.twinx(); ax2.plot(discount_levels, total_marg_points, color='tab:green', marker='x', label='Total Margin')
    ax1.set_xlabel('Uniform Discount (%)'); ax1.set_ylabel('Total Revenue (₹)'); ax2.set_ylabel('Total Margin (₹)')
    # Set plot title and layout, then return the base64-encoded figure.
    fig.suptitle('Hypothetical Growth for Selected Items (Uniform Discount)', fontsize=12)
    fig.legend(); fig.tight_layout(rect=[0, 0.03, 1, 0.95]); return save_plot_to_base64(fig)

# Generate a horizontal bar chart showing ROI (Return on Investment) per item based on optimized margin gain.
# Returns the plot as a base64-encoded string.
def create_roi_by_item_chart(df_optimized: pd.DataFrame, df_planned_subset: pd.DataFrame, item_col: str) -> str:
    if df_optimized.empty or df_planned_subset.empty: return ""

    # Select and prepare relevant planned and optimized columns.
    df_planned = df_planned_subset[[item_col, 'Margin']].rename(columns={'Margin': 'Margin_planned'})

    # Select and prepare relevant planned and optimized columns.
    df_opt = df_optimized[[item_col, 'Optimized Margin', 'investment']].copy()
    roi_df = pd.merge(df_planned, df_opt, on=item_col, how='left')

    # Merge and fill missing values to ensure ROI can be calculated for all items.
    roi_df.fillna({'Optimized Margin': roi_df['Margin_planned'], 'investment': 0}, inplace=True)

    # Compute absolute margin gain and ROI percentage.
    roi_df['Margin Gain'] = roi_df['Optimized Margin'] - roi_df['Margin_planned']
    roi_df['ROI'] = np.where(np.abs(roi_df['investment']) > 1e-6, (roi_df['Margin Gain'] / roi_df['investment']) * 100, 0)

    # Sort items by descending ROI to highlight top-performing items.
    roi_df_sorted = roi_df.sort_values(by='ROI', ascending=False)
    if roi_df_sorted.empty: return ""
    
    # Plot ROI by item using a horizontal bar chart.
    fig, ax = plt.subplots(figsize=(10, max(5, len(roi_df_sorted) * 0.4)))
    sns.barplot(data=roi_df_sorted, x='ROI', y=item_col, hue=item_col, palette="viridis", ax=ax, legend=False, dodge=False)
    ax.set_title(f'ROI by {item_col.split(" ")[0]} (Top Selected)', fontsize=14)
    fig.tight_layout(); return save_plot_to_base64(fig)


# Generate a bubble chart to visualize trade-offs between volume increase and margin increase.
# Bubble size represents optimized revenue; color represents the item.
def create_volume_margin_tradeoff_bubble_chart(df_optimized: pd.DataFrame, df_planned_subset: pd.DataFrame, item_col: str) -> str:
    if df_optimized.empty or df_planned_subset.empty: return ""
    # Prepare planned and optimized dataframes with renamed columns for clarity.
    df_p = df_planned_subset[[item_col, 'Units', 'Margin', 'Revenue']].rename(columns={'Units':'U_p','Margin':'M_p','Revenue':'R_p'})
    df_o = df_optimized[[item_col, 'Optimized Units', 'Optimized Margin', 'Optimized Revenue']].rename(columns={'Optimized Units':'U_o','Optimized Margin':'M_o','Optimized Revenue':'R_o'})

    # Merge planned and optimized datasets on item column.
    tdf = pd.merge(df_p, df_o, on=item_col, how='left')
    tdf.fillna({'U_o': tdf['U_p'], 'M_o': tdf['M_p'], 'R_o': tdf['R_p']}, inplace=True)

    # Compute percentage increases in volume and margin for each item.
    tdf['Volume Increase %'] = np.where(np.abs(tdf['U_p']) > 1e-6, ((tdf['U_o'] - tdf['U_p']) / tdf['U_p']) * 100, 1000.0)
    tdf['Margin Increase %'] = np.where(np.abs(tdf['M_p']) > 1e-6, ((tdf['M_o'] - tdf['M_p']) / tdf['M_p']) * 100, 1000.0)
    tdf.fillna(0, inplace=True)

    # Create scatterplot with bubbles representing revenue size and position based on % increases.
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.scatterplot(data=tdf, x='Volume Increase %', y='Margin Increase %', size='R_o', hue=item_col, alpha=0.7, ax=ax, sizes=(50, 1500))
    ax.set_title(f'Volume vs. Margin Trade-off (Selected {item_col.split(" ")[0]}s)', fontsize=14)
    # Add reference lines at 0% for easier quadrant analysis.
    ax.axhline(0,c='grey',ls='--'); ax.axvline(0,c='grey',ls='--')
    ax.legend(bbox_to_anchor=(1.02,1), loc='upper left', borderaxespad=0)
    fig.tight_layout(); return save_plot_to_base64(fig)

# --- Common DataFrame Structures ---

# Initialize a basic dataframe structure for displaying planned vs optimized totals.
def create_total_df_structure():
    return pd.DataFrame({'Data-Totals': ['Units', 'Revenue', 'Margins', 'Investment'], 'Planned': [0.0]*4, 'Optimized': [0.0]*4, '% Change': ['']*4})

# Initialize an extended version of the total summary dataframe with labeled states.
def create_full_total_df_structure():
    return pd.DataFrame({'Data-Totals': ['Units', 'Revenue', 'Margins', 'Investment'], 'Planned': [0.0]*4, 'Optimized State': [0.0]*4, '% Change': ['']*4})

# --- Main Landing Page Endpoint ---
# Main landing page endpoint serving the homepage HTML template.
@app.get("/", response_class=HTMLResponse)
async def read_landing(request: Request):
    return templates.TemplateResponse(request, "landing.html")

# --- Retailer Endpoints ---
# Retailer entry point: Initializes a new session and renders the retailer home interface.
@app.get("/retailer/", response_class=HTMLResponse)
async def retailer_home(request: Request):

    # Generate a unique session ID for the user and store it in both session and global state.
    session_id = str(uuid.uuid4())
    request.session["session_id"] = session_id
    sessions[session_id] = {'flow_type': 'retailer'}

    # Render the retailer homepage with available regions and any error messages.
    return templates.TemplateResponse(request, "retailer/index.html", {
        "request": request, "session_id": session_id,
        "regions": list(retailer_regions_map.keys()),
        "session_error_message": request.session.pop('session_error_message', None)
    })

# Helper function to validate session and prepare retailer selection data for a given region.
def _prepare_retailer_selection_data(request: Request, session_id: str, region: str):

    # Redirect to home if the session is invalid or expired.
    if session_id not in sessions:
        return None, RedirectResponse("/retailer/?error_message=Invalid session", status_code=303)
    
    current_app_session = sessions[session_id]
    retailers_in_region = retailer_regions_map.get(region)

    # Handle case where the selected region does not exist in the map.
    if retailers_in_region is None:
        return None, RedirectResponse(f"/retailer/?error_message=Region not found", status_code=303)
    
    # Reset selected retailers if the region has changed.
    if current_app_session.get('region_name') != region:
        current_app_session['selected_retailer_names'] = []

    # Filter main retailer dataset to include only retailers in the selected region.
    df_region = retailer_df_main[retailer_df_main['Retailer Name'].isin(retailers_in_region)].copy()

    # Group retailers by cluster to support clustered selection UI.
    cluster_to_retailers = (
        df_region
        .groupby('Cluster Name')['Retailer Name']
        .apply(list)
        .to_dict()
    )

    # Store the full region plan and reset temporary session state.
    current_app_session.update({
        'region_name': region,
        'df_full_region_plan': df_region,
        'df_planned_subset': None,
        'df_optimized_subset': None
    })

    # Initialize or update optimization parameters for the selected region.
    current_params = current_app_session.get('params', {}).copy()
    if not current_params or current_params.get('region') != region:
        current_params = {
            'max_investment': 500000,
            'lower_discount': 0,
            'upper_discount': 15,
            'optimization_goal': 'Revenue'
        }
    current_params['region'] = region
    current_app_session['params'] = current_params

    # Return a context dictionary for template rendering and no redirect.
    return {
        "request": request,
        "session_id": session_id,
        "region_name": region,
        "clustered_retailers": cluster_to_retailers,
        "current_params": current_params,
        "selected_retailers": current_app_session.get('selected_retailer_names', []),
        "session_error_message": request.session.pop('session_error_message', None)
    }, None


# Handle POST request for retailer selection; prepares session and context data.
@app.post("/retailer/show_retailer_selection", response_class=HTMLResponse)
async def show_retailer_selection_post(request: Request, session_id: str = Form(...), region: str = Form(...)):
    context_data, redirect = _prepare_retailer_selection_data(request, session_id, region)
    return redirect or templates.TemplateResponse(request, "retailer/retailer_selection.html", context_data)

# Handle GET request to navigate to retailer selection; used for redirection or bookmarking.
@app.get("/retailer/go_to_retailer_selection", response_class=HTMLResponse)
async def show_retailer_selection_get(request: Request, session_id: str = Query(...), region: str = Query(...)):
    context_data, redirect = _prepare_retailer_selection_data(request, session_id, region)
    return redirect or templates.TemplateResponse(request, "retailer/retailer_selection.html", context_data)


# ### START CORRECTION ###

# Endpoint to process selected retailers and user inputs to generate a planning view before optimization.
@app.post("/retailer/prepare_plan_view", response_class=HTMLResponse)
async def retailer_prepare_plan_view(
    request: Request,
    session_id: str = Form(...),
    selected_retailers: List[str] = Form([]),
    max_investment: float = Form(...),
    lower_discount: float = Form(...),
    upper_discount: float = Form(...),
    optimization_goal: str = Form(...)
):
    # Validate session and region existence.
    if session_id not in sessions: return RedirectResponse("/retailer/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]
    region = current_app_session.get('region_name')
    if not region: return RedirectResponse("/retailer/?error_message=Session data missing", status_code=303)

    # Redirect back with an error if no retailers are selected.
    if not selected_retailers:
        request.session['session_error_message'] = "No retailers selected. Please select at least one."
        return RedirectResponse(f"/retailer/go_to_retailer_selection?session_id={session_id}®ion={region}", status_code=303)

    df_full_plan = current_app_session['df_full_region_plan']
    # Filter the full region plan to include only the selected retailers.
    df_planned_subset = df_full_plan[df_full_plan['Retailer Name'].isin(selected_retailers)].copy()
    
    current_app_session['df_planned_subset'] = df_planned_subset
    current_app_session['selected_retailer_names'] = selected_retailers
    
    # Store optimization parameters provided by the user.
    user_params = {
        'region': region,
        'num_selected_retailers': len(selected_retailers),
        'max_investment': max_investment,
        'lower_discount': lower_discount,
        'upper_discount': upper_discount,
        'optimization_goal': optimization_goal,
        'flow_type': current_app_session.get('flow_type')
    }
    current_app_session['params'] = user_params

    display_cols = ['Retailer Name', 'Units', 'Revenue', 'Margin', 'Discount','Cluster Name']

    # Format selected retailer data for display in the planning template.
    display_data = [{**r, 'Units': format_value(r.get('Units'),"units"), 'Revenue': format_value(r.get('Revenue'),"currency"), 'Margin': format_value(r.get('Margin'),"currency"), 'Discount': format_value(r.get('Discount',0.0),"percentage"),'Cluster Name': r.get("Cluster Name")} for i,r in df_planned_subset[display_cols].iterrows()]
    
    # Render the optimization planning view with selected retailer data and parameters.
    return templates.TemplateResponse(request, "retailer/optimization.html", {"request": request, "data": display_data, "columns": display_cols, "region_display_name": f"{region} (Selected Retailers)", "session_id": session_id, "params": user_params})
# ### END CORRECTION ###

# Endpoint to execute the optimization process using selected parameters and return the results.
@app.post("/retailer/optimize_run", response_class=HTMLResponse)
async def retailer_optimize_run(request: Request, session_id: str = Form(...), max_investment: float = Form(...), lower_discount: float = Form(...), upper_discount: float = Form(...), optimization_goal: str = Form(...)):

    # Validate session and required data before optimization.
    if session_id not in sessions: return RedirectResponse("/retailer/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]
    df_planned_subset = current_app_session.get('df_planned_subset')
    region_name = current_app_session.get('region_name')
    if df_planned_subset is None or not region_name: return RedirectResponse(f"/retailer/?error_message=Data missing", status_code=303)

    params = current_app_session['params']

    # Update current session parameters with new values submitted by the user.
    params.update({
        'max_investment': max_investment, 
        'lower_discount': lower_discount, 
        'upper_discount': upper_discount,
        'optimization_goal': optimization_goal
    })
    
    # Call the optimization logic with user-specified bounds and investment.
    df_optimized_subset, error_msg = optimize_discounts_retailer(df_planned_subset, params['max_investment'], params['lower_discount'], params['upper_discount'], params['optimization_goal'], flow_type=params.get('flow_type', 'retailer'))

    # Handle optimization failure and show fallback planning view with error message.
    if error_msg or df_optimized_subset.empty:
        display_cols = ['Retailer Name', 'Units', 'Revenue', 'Margin', 'Discount']
        display_data = [{**r, 'Units': format_value(r.get('Units'),"units"), 'Revenue': format_value(r.get('Revenue'),"currency"), 'Margin': format_value(r.get('Margin'),"currency"), 'Discount': format_value(r.get('Discount',0.0),"percentage")} for i,r in df_planned_subset[display_cols].iterrows()]
        return templates.TemplateResponse(request, "retailer/optimization.html", {"request": request, "data": display_data, "columns": display_cols, "region_display_name": f"{region_name} (Selected)", "error": error_msg or "Opt failed.", "session_id": session_id, "params": params})
    
    # Store optimized results in session for later retrieval.
    current_app_session['df_optimized_subset'] = df_optimized_subset
    return RedirectResponse(url=f"/retailer/view_results?session_id={session_id}", status_code=303)

# Endpoint to display the comparison between planned and optimized data for both subset and full region.
@app.get("/retailer/view_results", response_class=HTMLResponse)
async def retailer_view_results(request: Request, session_id: str = Query(...)):

    # Ensure session is valid and required datasets are present.
    if session_id not in sessions: return RedirectResponse("/retailer/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]
    df_opt = current_app_session.get('df_optimized_subset')
    df_plan_sub = current_app_session.get('df_planned_subset')
    df_plan_full = current_app_session.get('df_full_region_plan')
    if df_opt is None or df_plan_sub is None or df_plan_full is None: return RedirectResponse(f"/retailer/?error_message=Results missing", status_code=303)

    # --- Subset Totals ---
    # Compute summary totals for the selected subset of retailers (planned vs optimized).
    tf_comp_sub = create_total_df_structure()
    tf_comp_sub.loc[0, ['Planned', 'Optimized']] = [df_plan_sub['Units'].sum(), df_opt['Optimized Units'].sum()]
    tf_comp_sub.loc[1, ['Planned', 'Optimized']] = [df_plan_sub['Revenue'].sum(), df_opt['Optimized Revenue'].sum()]
    tf_comp_sub.loc[2, ['Planned', 'Optimized']] = [df_plan_sub['Margin'].sum(), df_opt['Optimized Margin'].sum()]
    tf_comp_sub.loc[3, ['Planned', 'Optimized']] = [df_plan_sub['Dollor Investment'].sum(), df_opt['investment'].sum()]
    
    # --- Full Region Totals ---

    # Integrate optimized values into the full region plan.
    df_full_opt = df_plan_full.copy().set_index('Retailer Name')
    df_updates = df_opt[['Retailer Name', 'Optimized Units', 'Optimized Revenue', 'Optimized Margin', 'investment']].rename(columns={'Optimized Units':'Units','Optimized Revenue':'Revenue','Optimized Margin':'Margin','investment':'Dollor Investment'}).set_index('Retailer Name')
    df_full_opt.update(df_updates)
    df_full_opt.reset_index(inplace=True)

    # Compute summary totals for the full region with updated optimization results.
    tf_comp_full = create_full_total_df_structure()
    tf_comp_full.loc[0, ['Planned', 'Optimized State']] = [df_plan_full['Units'].sum(), df_full_opt['Units'].sum()]
    tf_comp_full.loc[1, ['Planned', 'Optimized State']] = [df_plan_full['Revenue'].sum(), df_full_opt['Revenue'].sum()]
    tf_comp_full.loc[2, ['Planned', 'Optimized State']] = [df_plan_full['Margin'].sum(), df_full_opt['Margin'].sum()]
    tf_comp_full.loc[3, ['Planned', 'Optimized State']] = [df_plan_full['Dollor Investment'].sum(), df_full_opt['Dollor Investment'].sum()]

    # --- Formatting for display and plots ---
    def format_df_for_display(df, opt_col_name):
        # Create a copy of the input DataFrame to avoid modifying the original
        df_copy = df.copy()
        p, o = df_copy['Planned'].values, df_copy[opt_col_name].values

        # Initialize a list to store the percentage changes for each row
        pct_changes = []
        for idx, (row, p_v, o_v) in enumerate(zip(df_copy['Data-Totals'], p, o)):

            # Handle cases where planned value is near zero to avoid division errors
            if abs(p_v) < 1e-9:
                pct_changes.append("∞")
            
            # Special handling for investment row: reverse the percentage change formula
            elif row == 'Investment':
                pct_changes.append(f"{((p_v - o_v)/abs(p_v))*100:.2f}%")
            else:
                pct_changes.append(f"{((o_v - p_v)/abs(p_v))*100:.2f}%")
        
        # Add the computed % Change column to the DataFrame
        df_copy['% Change'] = pct_changes

        # Format numeric values for display (currency/units) and return the final list of row dictionaries
        return [{**r, 'Planned': format_value(r['Planned'], 'units' if r['Data-Totals'] == 'Units' else 'currency'), opt_col_name: format_value(r[opt_col_name], 'units' if r['Data-Totals'] == 'Units' else 'currency')} for i, r in df_copy.iterrows()]
    
    # Prepare formatted display data for the selected subset comparison (Planned vs Optimized)
    total_subset_data = format_df_for_display(tf_comp_sub, 'Optimized')

    # Prepare formatted display data for the full region comparison (Planned vs Optimized State)
    total_full_region_data = format_df_for_display(tf_comp_full, 'Optimized State')

    # Merge optimized results with original planned metrics for detailed comparison per retailer
    df_results_display = pd.merge(df_opt, df_plan_sub[['Retailer Name', 'Units', 'Revenue', 'Margin', 'Discount']].rename(columns={'Units': 'Planned Units', 'Revenue': 'Planned Revenue', 'Margin': 'Planned Margin', 'Discount': 'Planned Discount (%)'}), on='Retailer Name', how='left')
    opt_display_cols = ['Retailer Name', 'Planned Units', 'Optimized Units', 'Planned Revenue', 'Optimized Revenue', 'Planned Margin', 'Optimized Margin', 'Planned Discount (%)', 'Optimized Discount', 'investment']
    
    # Format each row of the merged results for display with currency, units, and percentage formatting
    formatted_optimized_data = [
        {'Retailer Name': r.get('Retailer Name'), 'Planned Units': format_value(r.get('Planned Units'),"units"), 'Optimized Units': format_value(r.get('Optimized Units'),"units"),
         'Planned Revenue': format_value(r.get('Planned Revenue'),"currency"), 'Optimized Revenue': format_value(r.get('Optimized Revenue'),"currency"), 'Planned Margin': format_value(r.get('Planned Margin'),"currency"), 
         'Optimized Margin': format_value(r.get('Optimized Margin'),"currency"), 'Planned Discount (%)': format_value(r.get('Planned Discount (%)',0.0),"percentage"), 
         'Optimized Discount': format_value(r.get('Optimized Discount',0.0),"percentage"), 'investment': format_value(r.get('investment'),"currency")}
        for i,r in df_results_display[opt_display_cols].iterrows()
    ]

    item_col = 'Retailer Name'

    # Generate multiple plots for visual comparison between planned and optimized metrics
    plot_data = {
        'plot_planned_vs_optimized_margin': create_generic_bar_plot(df_opt, df_plan_sub, item_col, 'Margin', 'Planned vs. Optimized Margin (Selected Retailers)', {'Planned Margin': 'lightcoral', 'Optimized Margin': 'mediumseagreen'}),
        'plot_planned_vs_optimized_revenue': create_generic_bar_plot(df_opt, df_plan_sub, item_col, 'Revenue', 'Planned vs. Optimized Revenue (Selected Retailers)', {'Planned Revenue': 'skyblue', 'Optimized Revenue': 'royalblue'}),
        **create_top_bottom_performers_charts(df_opt, df_plan_sub, item_col),
        'plot_investment_allocation_pie': create_investment_allocation_pie_chart(df_opt, item_col),
        'plot_cumulative_growth_curve': create_cumulative_growth_curve(df_plan_sub),
        'plot_roi_by_item': create_roi_by_item_chart(df_opt, df_plan_sub, item_col),
        'plot_volume_margin_tradeoff_bubble': create_volume_margin_tradeoff_bubble_chart(df_opt, df_plan_sub, item_col)
    }


    # Render the results HTML page with all prepared data, summaries, and plots
    return templates.TemplateResponse(request, "retailer/results.html", {
        "request": request, "session_id": session_id, "processed": request.query_params.get("processed", "false").lower() == "true",
        "total_subset_data": total_subset_data, "total_subset_columns": tf_comp_sub.columns.tolist(),
        "total_full_region_data": total_full_region_data, "total_full_region_columns": tf_comp_full.columns.tolist(),
        "optimized_data": formatted_optimized_data, "optimized_columns": opt_display_cols, "plots": plot_data,
        "num_optimized_items": len(df_opt), "region_name": current_app_session['region_name'],
        "optimization_goal": current_app_session['params']['optimization_goal']
    })

@app.post("/retailer/process_results_page", response_class=HTMLResponse)
async def retailer_process_results_page(request: Request, session_id: str = Form(...)):
    if session_id not in sessions: return RedirectResponse("/retailer/?error_message=Invalid session", status_code=303)
    return RedirectResponse(url=f"/retailer/view_results?session_id={session_id}&processed=true", status_code=303)


# --- Product Endpoints (Mirrors the retailer flow structure) ---

@app.get("/product/", response_class=HTMLResponse)
async def product_home(request: Request):
    session_id = str(uuid.uuid4())
    request.session["session_id"] = session_id
    sessions[session_id] = {'flow_type': 'product'}

    # Redirect to the view results page with processed flag set to true
    return templates.TemplateResponse(request, "product/index.html", {
        "request": request, "session_id": session_id,
        "categories": list(product_categories_map.keys()),
        "session_error_message": request.session.pop('session_error_message', None)
    })

def _prepare_product_selection_data(request: Request, session_id: str, category: str):
    # Validate session ID; redirect if session is invalid
    if session_id not in sessions: return None, RedirectResponse("/product/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]

    # Retrieve the full product DataFrame for the given category
    df_category_full = product_categories_map.get(category)
    if df_category_full is None: return None, RedirectResponse(f"/product/?error_message=Category not found", status_code=303)

    # Reset selected products if category has changed
    if current_app_session.get('category_name') != category:
        current_app_session['selected_product_names'] = []


    # Store category and planning data in the session context
    current_app_session.update({
        'category_name': category, 'df_full_category_plan': df_category_full.copy(),
        'df_planned_subset': None, 'df_optimized_subset': None
    })
    
    # Load or initialize parameter settings for the selected category
    current_params = current_app_session.get('params', {}).copy()

    if not current_params or current_params.get('category') != category:
        current_params = {'max_investment': 10000, 'lower_discount': 0, 'upper_discount': 10, 'optimization_goal':'Revenue'}

    # Ensure category is included in the parameter set
    current_params['category'] = category
    current_app_session['params'] = current_params

    # Return data required to render product selection page
    return {
        "request": request, "session_id": session_id, "category_name": category,
        "product_list": df_category_full['PL4 Sub-Category'].tolist(), "current_params": current_params,
        "selected_products": current_app_session.get('selected_product_names', []),
        "session_error_message": request.session.pop('session_error_message', None)
    }, None

# POST handler to render product selection page with form submission
@app.post("/product/show_product_selection", response_class=HTMLResponse)
async def show_product_selection_post(request: Request, session_id: str = Form(...), category: str = Form(...)):
    context_data, redirect = _prepare_product_selection_data(request, session_id, category)
    return redirect or templates.TemplateResponse(request, "product/product_selection.html", context_data)

# GET handler to render product selection page using URL parameters
@app.get("/product/go_to_product_selection", response_class=HTMLResponse)
async def show_product_selection_get(request: Request, session_id: str = Query(...), category: str = Query(...)):
    context_data, redirect = _prepare_product_selection_data(request, session_id, category)
    return redirect or templates.TemplateResponse(request, "product/product_selection.html", context_data)


# ### START CORRECTION ###
@app.post("/product/prepare_plan_view", response_class=HTMLResponse)
async def product_prepare_plan_view(
    request: Request,
    session_id: str = Form(...),
    selected_products: List[str] = Form([]),
    max_investment: float = Form(...),
    lower_discount: float = Form(...),
    upper_discount: float = Form(...),
    optimization_goal: str = Form(...)
):
    
    if session_id not in sessions: return RedirectResponse("/product/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]
    category = current_app_session.get('category_name')
    if not category: return RedirectResponse("/product/?error_message=Session data missing", status_code=303)

    # Ensure user has selected at least one product
    if not selected_products:
        request.session['session_error_message'] = "No products selected. Please select at least one."
        return RedirectResponse(f"/product/go_to_product_selection?session_id={session_id}&category={category}", status_code=303)

    df_full_plan = current_app_session['df_full_category_plan']\
    
    # Filter full plan to include only selected products
    df_planned_subset = df_full_plan[df_full_plan['PL4 Sub-Category'].isin(selected_products)].copy()
    
    # Store selected subset and product list in session
    current_app_session['df_planned_subset'] = df_planned_subset
    current_app_session['selected_product_names'] = selected_products
    
    # Compile user-defined parameters for optimization
    user_params = {
        'category': category,
        'num_selected_products': len(selected_products),
        'max_investment': max_investment,
        'lower_discount': lower_discount,
        'upper_discount': upper_discount,
        'optimization_goal': optimization_goal,
        'flow_type': current_app_session.get('flow_type')
    }
    current_app_session['params'] = user_params

    # Define columns for display in the optimization view
    display_cols = ['PL4 Sub-Category', 'Units', 'Revenue', 'Margin', 'Discount']

    # Format subset data for display in the optimization page
    display_data = [{**r, 'Units': format_value(r.get('Units'),"units"), 'Revenue': format_value(r.get('Revenue'),"currency"), 'Margin': format_value(r.get('Margin'),"currency"), 'Discount': format_value(r.get('Discount',0.0),"percentage")} for i,r in df_planned_subset[display_cols].iterrows()]
    
    return templates.TemplateResponse(request, "product/optimization.html", {"request": request, "data": display_data, "columns": display_cols, "category_display_name": f"{category} (Selected Products)", "session_id": session_id, "params": user_params})
# ### END CORRECTION ###


@app.post("/product/optimize_run", response_class=HTMLResponse)
async def product_optimize_run(request: Request, session_id: str = Form(...), max_investment: float = Form(...), lower_discount: float = Form(...), upper_discount: float = Form(...), optimization_goal: str = Form(...)):
    if session_id not in sessions: return RedirectResponse("/product/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]
    df_planned_subset = current_app_session.get('df_planned_subset')
    category_name = current_app_session.get('category_name')
    if df_planned_subset is None or not category_name: return RedirectResponse(f"/product/?error_message=Data missing", status_code=303)

    params = current_app_session['params']

    # Update session parameters with user-defined optimization inputs
    params.update({
        'max_investment': max_investment,
        'lower_discount': lower_discount,
        'upper_discount': upper_discount,
        'optimization_goal': optimization_goal
    })
    
    # Run the optimization function on the selected product subset
    df_optimized_subset, error_msg = optimize_discounts_product(df_planned_subset, params['max_investment'], params['lower_discount'], params['upper_discount'], params['optimization_goal'])

    # Handle optimization failure by redisplaying the planned data with an error message
    if error_msg or df_optimized_subset.empty:
        display_cols = ['PL4 Sub-Category', 'Units', 'Revenue', 'Margin', 'Discount']
        display_data = [{**r, 'Units': format_value(r.get('Units'),"units"), 'Revenue': format_value(r.get('Revenue'),"currency"), 'Margin': format_value(r.get('Margin'),"currency"), 'Discount': format_value(r.get('Discount',0.0),"percentage")} for i,r in df_planned_subset[display_cols].iterrows()]
        return templates.TemplateResponse(request, "product/optimization.html", {"request": request, "data": display_data, "columns": display_cols, "category_display_name": f"{category_name} (Selected)", "error": error_msg or "Opt failed.", "session_id": session_id, "params": params})
    
    # Store optimized data in session for later display
    current_app_session['df_optimized_subset'] = df_optimized_subset
    return RedirectResponse(url=f"/product/view_results?session_id={session_id}", status_code=303)

@app.get("/product/view_results", response_class=HTMLResponse)
async def product_view_results(request: Request, session_id: str = Query(...)):
    if session_id not in sessions: return RedirectResponse("/product/?error_message=Invalid session", status_code=303)
    current_app_session = sessions[session_id]
    df_opt = current_app_session.get('df_optimized_subset')
    df_plan_sub = current_app_session.get('df_planned_subset')
    df_plan_full = current_app_session.get('df_full_category_plan')
    if df_opt is None or df_plan_sub is None or df_plan_full is None: return RedirectResponse(f"/product/?error_message=Results missing", status_code=303)

    # Initialize structure for comparing planned vs. optimized results (subset)
    tf_comp_sub = create_total_df_structure()
    # Populate subset totals for Units, Revenue, Margin, Investment
    tf_comp_sub.loc[0, ['Planned', 'Optimized']] = [df_plan_sub['Units'].sum(), df_opt['Optimized Units'].sum()]
    tf_comp_sub.loc[1, ['Planned', 'Optimized']] = [df_plan_sub['Revenue'].sum(), df_opt['Optimized Revenue'].sum()]
    tf_comp_sub.loc[2, ['Planned', 'Optimized']] = [df_plan_sub['Margin'].sum(), df_opt['Optimized Margin'].sum()]
    tf_comp_sub.loc[3, ['Planned', 'Optimized']] = [df_plan_sub['Dollor Investment'].sum(), df_opt['investment'].sum()]

    # Prepare a copy of full plan data for integrating optimized values
    df_full_opt = df_plan_full.copy().set_index('PL4 Sub-Category')
    df_updates = df_opt[['PL4 Sub-Category', 'Optimized Units', 'Optimized Revenue', 'Optimized Margin', 'investment']].rename(columns={'Optimized Units':'Units','Optimized Revenue':'Revenue','Optimized Margin':'Margin','investment':'Dollor Investment'}).set_index('PL4 Sub-Category')
    # Update full plan with optimized metrics where applicable
    df_full_opt.update(df_updates)
    df_full_opt.reset_index(inplace=True)

    # Initialize structure for comparing planned vs. optimized state (full category)
    tf_comp_full = create_full_total_df_structure()
    # Populate full category totals
    tf_comp_full.loc[0, ['Planned', 'Optimized State']] = [df_plan_full['Units'].sum(), df_full_opt['Units'].sum()]
    tf_comp_full.loc[1, ['Planned', 'Optimized State']] = [df_plan_full['Revenue'].sum(), df_full_opt['Revenue'].sum()]
    tf_comp_full.loc[2, ['Planned', 'Optimized State']] = [df_plan_full['Margin'].sum(), df_full_opt['Margin'].sum()]
    tf_comp_full.loc[3, ['Planned', 'Optimized State']] = [df_plan_full['Dollor Investment'].sum(), df_full_opt['Dollor Investment'].sum()]

    def format_df_for_display(df, opt_col_name):
        df_copy = df.copy()
        p, o = df_copy['Planned'].values, df_copy[opt_col_name].values
        pct_changes = []
        for idx, (row, p_v, o_v) in enumerate(zip(df_copy['Data-Totals'], p, o)):
            # Avoid division by zero or near-zero in percentage change calculations
            if abs(p_v) < 1e-9:
                pct_changes.append("∞")
            # For investment row, reverse calculation to show reduced cost
            elif row == 'Investment':
                pct_changes.append(f"{((p_v - o_v)/abs(p_v))*100:.2f}%")
            else:
                pct_changes.append(f"{((o_v - p_v)/abs(p_v))*100:.2f}%")
        df_copy['% Change'] = pct_changes
        # Format values for display and return structured rows
        return [{**r, 'Planned': format_value(r['Planned'], 'units' if r['Data-Totals'] == 'Units' else 'currency'), opt_col_name: format_value(r[opt_col_name], 'units' if r['Data-Totals'] == 'Units' else 'currency')} for i, r in df_copy.iterrows()]
    
    # Format summary results for selected subset
    total_subset_data = format_df_for_display(tf_comp_sub, 'Optimized')
    total_full_category_data = format_df_for_display(tf_comp_full, 'Optimized State')

    # Merge planned and optimized data for per-product comparison
    df_results_display = pd.merge(df_opt, df_plan_sub[['PL4 Sub-Category', 'Units', 'Revenue', 'Margin', 'Discount']].rename(columns={'Units': 'Planned Units', 'Revenue': 'Planned Revenue', 'Margin': 'Planned Margin', 'Discount': 'Planned Discount (%)'}), on='PL4 Sub-Category', how='left')
    opt_display_cols = ['PL4 Sub-Category', 'Planned Units', 'Optimized Units', 'Planned Revenue', 'Optimized Revenue', 'Planned Margin', 'Optimized Margin', 'Planned Discount (%)', 'Optimized Discount', 'investment']

    # Format per-product metrics for final results display
    formatted_optimized_data = [{'PL4 Sub-Category': r.get('PL4 Sub-Category'), 'Planned Units': format_value(r.get('Planned Units'),"units"), 'Optimized Units': format_value(r.get('Optimized Units'),"units"), 'Planned Revenue': format_value(r.get('Planned Revenue'),"currency"), 'Optimized Revenue': format_value(r.get('Optimized Revenue'),"currency"), 'Planned Margin': format_value(r.get('Planned Margin'),"currency"), 'Optimized Margin': format_value(r.get('Optimized Margin'),"currency"), 'Planned Discount (%)': format_value(r.get('Planned Discount (%)',0.0),"percentage"), 'Optimized Discount': format_value(r.get('Optimized Discount',0.0),"percentage"), 'investment': format_value(r.get('investment'),"currency")} for i,r in df_results_display[opt_display_cols].iterrows()]

    item_col = 'PL4 Sub-Category'
    # Generate visualizations for optimization results
    plot_data = {
        'plot_planned_vs_optimized_margin': create_generic_bar_plot(df_opt, df_plan_sub, item_col, 'Margin', 'Planned vs. Optimized Margin (Selected Products)', {'Planned Margin': 'lightcoral', 'Optimized Margin': 'mediumseagreen'}),
        'plot_planned_vs_optimized_revenue': create_generic_bar_plot(df_opt, df_plan_sub, item_col, 'Revenue', 'Planned vs. Optimized Revenue (Selected Products)', {'Planned Revenue': 'skyblue', 'Optimized Revenue': 'royalblue'}),
        **create_top_bottom_performers_charts(df_opt, df_plan_sub, item_col),
        'plot_investment_allocation_pie': create_investment_allocation_pie_chart(df_opt, item_col),
        'plot_cumulative_growth_curve': create_cumulative_growth_curve(df_plan_sub),
        'plot_roi_by_item': create_roi_by_item_chart(df_opt, df_plan_sub, item_col),
        'plot_volume_margin_tradeoff_bubble': create_volume_margin_tradeoff_bubble_chart(df_opt, df_plan_sub, item_col)}
    
    # Render results page with data tables, plots, and summary metrics
    return templates.TemplateResponse(request, "product/results.html", {
        "request": request, "session_id": session_id, "processed": request.query_params.get("processed", "false").lower() == "true",
        "total_subset_data": total_subset_data, "total_subset_columns": tf_comp_sub.columns.tolist(),
        "total_full_category_data": total_full_category_data, "total_full_category_columns": tf_comp_full.columns.tolist(),
        "optimized_data": formatted_optimized_data, "optimized_columns": opt_display_cols, "plots": plot_data,
        "num_optimized_items": len(df_opt), "category_name": current_app_session['category_name'],
        "optimization_goal": current_app_session['params']['optimization_goal']
    })

# Handler to redirect to view results page after processing is complete
@app.post("/product/process_results_page", response_class=HTMLResponse)
async def product_process_results_page(request: Request, session_id: str = Form(...)):
    if session_id not in sessions: return RedirectResponse("/product/?error_message=Invalid session", status_code=303)
    return RedirectResponse(url=f"/product/view_results?session_id={session_id}&processed=true", status_code=303)

# Run FastAPI app using Uvicorn server for local development
if __name__ == "__main__":
    import uvicorn
    print(f"OPTIMIZER_VERBOSE_DEBUG is set to: {OPTIMIZER_VERBOSE_DEBUG}")
    uvicorn.run("main:app", host="0.0.0.0", port=8006, reload=True)
