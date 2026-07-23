# FastAPI and related libraries for building the web application
from fastapi import FastAPI, Request, Form, Depends, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import json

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

# Typing and session management
from typing import Dict, Any, Tuple, Optional, List
from starlette.middleware.sessions import SessionMiddleware
import random

# ✅ Add tqdm for progress bar
from tqdm import tqdm

def generate_retailer_level_data(retailer_names: List[str], retailer_regions_map: Dict[str, List[str]] = None) -> pd.DataFrame:
    data_list = []
    # Wrap retailer_names with tqdm to show progress
    for name in tqdm(retailer_names, desc="Generating retailer data", unit="retailer"):
        np.random.seed(hash(name) % (2**32 - 1))
        total_base_volume = np.random.randint(50000, 200000)

        num_prices = np.random.randint(3, 6)
        list_prices = np.round(np.random.uniform(25, 75, num_prices), 2)
        sum_list_price = np.sum(list_prices)

        avg_cogs_ratio = np.random.uniform(0.4, 0.6)
        sum_cogs = np.round(sum_list_price * avg_cogs_ratio, 2)

        discount_uplift = np.round(np.random.uniform(2.5, 5.5), 4)

        units = total_base_volume
        revenue = units * sum_list_price
        margin = revenue - (units * sum_cogs)

        if name in retailer_regions_map['North']:
            region = "North"
        elif name in retailer_regions_map['South']:
            region = "South"
        elif name in retailer_regions_map['East']:
            region = "East"
        else:
            region = "West"

        data = {
            'Retailer Name': name, 'Forecast Avg. Base Volume': int(total_base_volume),
            'Units': int(units), 
            'Per Unit COGS': sum_cogs,
            'List/ Base Price': sum_list_price,
            'Per Unit Selling Price': sum_list_price,
            'Discount': 0.0, 'Revenue': np.round(revenue, 2),
            'Per Unit Margin': np.round(sum_list_price - sum_cogs, 2),
            'Margin': np.round(margin, 2),
            'Per Unit Rebate': 0.0, 'Dollor Investment': 0.0, 'Discount Uplift': discount_uplift,
            'Tactic Uplift': 1.0,
            'Region': region,
        }
        data_list.append(data)
    return pd.DataFrame(data_list)

# Define region names and initialize data structures
regions = ['North', 'South', 'East', 'West']
retailer_regions_map = {}
retailer_names_list = []

retailer_id = 1
for region in regions:
    region_retailers = []
    # ⚠️ You set this to 1,000,000–3,000,000 which will create up to 12M retailers
    # That’s extremely heavy — tqdm will help monitor progress, but it will still be slow
    for i in tqdm(range(random.randint(100, 200)), desc=f"Creating retailers for {region}", unit="retailer"):
        retailer_name = f"{region}_Retailer_{retailer_id}"
        region_retailers.append(retailer_name)
        retailer_names_list.append(retailer_name)
        retailer_id += 1
    retailer_regions_map[region] = region_retailers

retailer_regions_map['Overall'] = retailer_names_list

# Generate dataset (with progress bar) and save to CSV
retailer_df_main = generate_retailer_level_data(retailer_names_list, retailer_regions_map)
os.makedirs("data", exist_ok=True)
with open("data/region_map.json", "w") as f:
    json.dump(retailer_regions_map, f, indent=4)
retailer_df_main.to_csv("data/retailers_training.csv", index=False)
