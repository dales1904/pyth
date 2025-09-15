import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import numpy as np
import os

app = Flask(__name__)
CORS(app) # Enable CORS for all routes, allowing Flutter app to connect

# Define directory for models
MODELS_DIR = 'models'
# Ensure the models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)

# Define file paths for saved models and column names
BAGS_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_bags_all_model.pkl')
BAGS_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_bags_all_columns.pkl')
TYPE_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_type_all_model.pkl')
TYPE_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_type_all_columns.pkl')
RECOMMENDED_RATE_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_recommended_rate_model.pkl')
RECOMMENDED_RATE_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_recommended_rate_columns.pkl')

# Global variables to hold loaded models and column names
gbr_bags_all_loaded = None
y_bags_all_columns_loaded = None
gbr_type_all_loaded = None
y_type_all_columns_loaded = None
gbr_recommended_rate_loaded = None
y_recommended_rate_columns_loaded = None

# Define standard fertilizer types and their NPK ratios for mapping
STANDARD_FERTILIZERS = {
    "46-0-0": (46, 0, 0),
    "0-0-60": (0, 0, 60),
    "14-14-14": (14, 14, 14),
    "0-18-0": (0, 18, 0),
    "16-20-0": (16, 20, 0),
    "18-46-0": (18, 46, 0), # DAP
    "21-0-0": (21, 0, 0),   # Ammonium Sulfate
    "12-24-12": (12, 24, 12),
    "15-15-15": (15, 15, 15),
    "20-10-10": (20, 10, 10),
    "25-5-5": (25, 5, 5),
    "28-0-0": (28, 0, 0),
    "30-0-0": (30, 0, 0),
    "10-0-10": (10, 0, 10),
    "0-0-50": (0, 0, 50), # Potassium Sulfate
    # Add any other common NPK types you want to map to
}

def _preprocess_data(df):
    """
    Internal helper function to preprocess the raw DataFrame.
    This function applies all necessary transformations to the dataset.
    """
    # Fix the typo in 'Potassium Classifiction' if it exists
    if 'Potassium Classifiction' in df.columns:
        df = df.rename(columns={'Potassium Classifiction': 'Potassium Classification'})
    # Fix the extra space in '1st Application - Option 1 (bags/ha)' if it exists
    if '1st  Application - Option 1 (bags/ha)' in df.columns:
        df = df.rename(columns={'1st  Application - Option 1 (bags/ha)': '1st Application - Option 1 (bags/ha)'})

    # Convert 'Phosphorus (mg/kg)' to numeric, coercing errors to NaN
    if 'Phosphorus (mg/kg)' in df.columns:
        df['Phosphorus (mg/kg)'] = pd.to_numeric(df['Phosphorus (mg/kg)'], errors='coerce')

    def parse_recommended_rate(rate_str):
        """Parses the 'Recommended Rate' string into N, P, K components."""
        if pd.isna(rate_str):
            return [None, None, None]
        parts = str(rate_str).split('-') # Ensure it's a string before splitting
        if len(parts) == 3:
            try:
                return [float(p) for p in parts]
            except ValueError:
                return [None, None, None]
        return [None, None, None]

    # Apply the function to 'Recommended Rate' and create new columns
    # These will be used as targets for the new Recommended Rate model
    if 'Recommended Rate' in df.columns:
        df[['Recommended Nitrogen', 'Recommended Phosphorus', 'Recommended Potassium']] = df['Recommended Rate'].apply(parse_recommended_rate).tolist()
        df = df.drop(columns=['Recommended Rate']) # Drop the original string column after parsing

    def parse_application_option(app_str):
        """Parses a string representing an application option into quantity and type pairs."""
        if pd.isna(app_str):
            return []
        # Replace single quotes and extra spaces for easier parsing
        app_str = str(app_str).replace("'", "").replace(", ", ",")
        parts = app_str.split(',')
        parsed_items = []
        i = 0
        while i < len(parts):
            try:
                # Attempt to parse quantity (float or integer)
                quantity = float(parts[i].strip())
                i += 1
                # The next part should be the fertilizer type
                fert_type = parts[i].strip() if i < len(parts) else None
                parsed_items.append({'quantity': quantity, 'type': fert_type})
                i += 1
            except (ValueError, IndexError):
                # Handle cases where quantity is not a number or 'Not found' string
                # or if there's no type following a quantity
                if parts[i].strip().lower() == 'not found':
                    parsed_items.append({'quantity': None, 'type': 'Not found'})
                i += 1 # Move to the next part even if current one is unparseable
        return parsed_items

    # Define the application columns that need parsing
    application_cols = [
        '1st Application - Option 1 (bags/ha)',
        '1st Application - Option 2 (bags/ha)',
        '2nd Application - Option 1',
        '2nd Application - Option 2',
        '3rd Application - Option 1',
        '3rd Application - Option 2'
    ]
    
    # Filter for columns that actually exist in the DataFrame
    existing_application_cols = [col for col in application_cols if col in df.columns]

    # Process each existing application column to extract structured data
    for col in existing_application_cols:
        df[col] = df[col].apply(parse_application_option)

    # Expand the structured application data into new, separate columns
    new_app_cols = {}
    for col in existing_application_cols:
        # Determine the maximum number of fertilizer components in any row for this column
        max_components = max(len(row_data) if isinstance(row_data, list) else 0 for row_data in df[col])
        
        for i in range(max_components):
            # Extract quantity for each component
            new_app_cols[f'{col}_Quantity_{i+1}'] = [
                row_data[i]['quantity'] if i < len(row_data) and 'quantity' in row_data[i] else None
                for row_data in df[col]
            ]
            # Extract N, P, K values for each component's type
            n_vals, p_vals, k_vals = zip(*[
                _get_n_p_k_from_type_internal(row_data[i]['type']) if i < len(row_data) and 'type' in row_data[i] else (None, None, None)
                for row_data in df[col]
            ])
            new_app_cols[f'{col}_Type_N_{i+1}'] = list(n_vals)
            new_app_cols[f'{col}_Type_P_{i+1}'] = list(p_vals)
            new_app_cols[f'{col}_Type_K_{i+1}'] = list(k_vals)

    # Create a new DataFrame from the expanded columns and concatenate with the original
    if new_app_cols: # Only concatenate if there are new application columns
        df_new_app_cols = pd.DataFrame(new_app_cols, index=df.index)
        df = pd.concat([df.drop(columns=existing_application_cols), df_new_app_cols], axis=1)

    # Map categorical classification columns to ordered numerical values
    classification_mapping = {
        'Low': 0,
        'Medium': 1,
        'High': 2
    }
    for col in ['Nitrogen Classification', 'Phosphorus Classification', 'Potassium Classification']:
        if col in df.columns:
            df[col] = df[col].map(classification_mapping)

    return df

def _get_n_p_k_from_type_internal(fert_type):
    """Internal helper to extract NPK values from a fertilizer type string."""
    if fert_type is None or str(fert_type).lower() == 'not found':
        return None, None, None
    
    # Try direct NPK pattern match
    match = re.search(r'(\d+)-(\d+)-(\d+)', str(fert_type))
    if match:
        try:
            return float(match.group(1)), float(match.group(2)), float(match.group(3))
        except ValueError:
            pass # Fall through to standard fertilizers

    # Try standard fertilizer mapping
    if str(fert_type).upper() in STANDARD_FERTILIZERS:
        return STANDARD_FERTILIZERS[str(fert_type).upper()]
        
    return None, None, None # Return None for unknown types

def train_and_save_models(data_file_path):
    """
    Loads data, preprocesses it, trains the gradient boosting models,
    and saves them to disk.
    """
    global gbr_bags_all_loaded, y_bags_all_columns_loaded, \
           gbr_type_all_loaded, y_type_all_columns_loaded, \
           gbr_recommended_rate_loaded, y_recommended_rate_columns_loaded

    try:
        df_raw = pd.read_csv(data_file_path)
    except FileNotFoundError:
        print(f"Error: Dataset '{data_file_path}' not found.")
        print("Please ensure the dataset file is in the same directory as this script.")
        return False # Indicate failure

    df_preprocessed = _preprocess_data(df_raw.copy()) # Preprocess the loaded data

    # Define features (X) - NPK input for all models
    feature_cols = ['Nitrogen (mg/kg)', 'Phosphorus (mg/kg)', 'Potassium (mg/kg)']
    # Ensure all feature columns exist, fill missing if not
    for col in feature_cols:
        if col not in df_preprocessed.columns:
            df_preprocessed[col] = 0.0 # Add missing columns with default 0.0
    X = df_preprocessed[feature_cols]

    # Identify all quantity and type NPK columns for all applications
    quantity_cols = [col for col in df_preprocessed.columns if '_Quantity_' in col]
    type_n_cols = [col for col in df_preprocessed.columns if '_Type_N_' in col]
    type_p_cols = [col for col in df_preprocessed.columns if '_Type_P_' in col]
    type_k_cols = [col for col in df_preprocessed.columns if '_Type_K_' in col]

    # Combine all NPK type columns and sort them for consistent order
    type_all_cols = sorted(type_n_cols + type_p_cols + type_k_cols)

    # Define targets for bags (y_bags_all) and fertilizer type (y_type_all)
    y_bags_all = df_preprocessed[quantity_cols]
    y_type_all = df_preprocessed[type_all_cols]
    
    # Define targets for Recommended Rate
    recommended_rate_target_cols = ['Recommended Nitrogen', 'Recommended Phosphorus', 'Recommended Potassium']
    for col in recommended_rate_target_cols:
        if col not in df_preprocessed.columns:
            df_preprocessed[col] = 0.0 # Add missing columns with default 0.0
    y_recommended_rate = df_preprocessed[recommended_rate_target_cols]

    # Handle missing values in features and targets by filling with 0
    X = X.fillna(0)
    y_bags_all = y_bags_all.fillna(0)
    y_type_all = y_type_all.fillna(0)
    y_recommended_rate = y_recommended_rate.fillna(0) # Fill for new target

    # Train and save bags model
    gbr_bags_all_trainer = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))
    gbr_bags_all_trainer.fit(X, y_bags_all)
    joblib.dump(gbr_bags_all_trainer, BAGS_MODEL_PATH)
    joblib.dump(y_bags_all.columns.tolist(), BAGS_COLUMNS_PATH)
    gbr_bags_all_loaded = gbr_bags_all_trainer # Assign to global for immediate use
    y_bags_all_columns_loaded = y_bags_all.columns.tolist() # Assign to global for immediate use

    # Train and save type model
    gbr_type_all_trainer = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))
    gbr_type_all_trainer.fit(X, y_type_all)
    joblib.dump(gbr_type_all_trainer, TYPE_MODEL_PATH)
    joblib.dump(y_type_all.columns.tolist(), TYPE_COLUMNS_PATH)
    gbr_type_all_loaded = gbr_type_all_trainer # Assign to global for immediate use
    y_type_all_columns_loaded = y_type_all.columns.tolist() # Assign to global for immediate use

    # Train and save Recommended Rate model
    gbr_recommended_rate_trainer = MultiOutputRegressor(GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42))
    gbr_recommended_rate_trainer.fit(X, y_recommended_rate)
    joblib.dump(gbr_recommended_rate_trainer, RECOMMENDED_RATE_MODEL_PATH)
    joblib.dump(y_recommended_rate.columns.tolist(), RECOMMENDED_RATE_COLUMNS_PATH)
    gbr_recommended_rate_loaded = gbr_recommended_rate_trainer
    y_recommended_rate_columns_loaded = y_recommended_rate.columns.tolist()

    print("Models trained and saved successfully.")
    return True # Indicate success

def load_models():
    """Loads the pre-trained models and their column names from disk."""
    global gbr_bags_all_loaded, y_bags_all_columns_loaded, \
           gbr_type_all_loaded, y_type_all_columns_loaded, \
           gbr_recommended_rate_loaded, y_recommended_rate_columns_loaded
    try:
        gbr_bags_all_loaded = joblib.load(BAGS_MODEL_PATH)
        y_bags_all_columns_loaded = joblib.load(BAGS_COLUMNS_PATH)
        gbr_type_all_loaded = joblib.load(TYPE_MODEL_PATH)
        y_type_all_columns_loaded = joblib.load(TYPE_COLUMNS_PATH)
        gbr_recommended_rate_loaded = joblib.load(RECOMMENDED_RATE_MODEL_PATH)
        y_recommended_rate_columns_loaded = joblib.load(RECOMMENDED_RATE_COLUMNS_PATH)

        print("Models loaded successfully.")
        return True
    except FileNotFoundError:
        print("Error: Model files not found. Please run 'train_and_save_models()' first.")
        return False

def _get_closest_fertilizer_type(n, p, k):
    """
    Finds the closest standard fertilizer type to a given NPK combination.
    Uses Euclidean distance for similarity.
    """
    if n is None or p is None or k is None:
        return "N/A" # Or "Custom" if you prefer

    min_distance = float('inf')
    closest_type = "Custom" # Default if no close standard type is found

    for fert_name, (sn, sp, sk) in STANDARD_FERTILIZERS.items():
        distance = np.sqrt((n - sn)**2 + (p - sp)**2 + (k - sk)**2)
        if distance < min_distance:
            min_distance = distance
            closest_type = fert_name
    
    # You can add a threshold here if you want to classify as "Custom"
    # if the closest standard type is still too far from the prediction.
    # E.g., if min_distance > 10: return "Custom"
    return closest_type

# --- FERTILIZER RECOMMENDATION ENDPOINT ---
@app.route('/api/fertilizer_recommendation', methods=['POST'])
def fertilizer_recommendation_endpoint():
    """
    API endpoint to receive NPK input and return fertilizer recommendations
    (quantity and mapped fertilizer type) for all applications,
    including the overall recommended rate.
    """
    data = request.get_json()

    # Input validation
    if not data or 'nitrogen' not in data or 'phosphorus' not in data or 'potassium' not in data:
        return jsonify({"error": "Invalid input. Please provide nitrogen, phosphorus, and potassium values."}), 400

    try:
        nitrogen = float(data['nitrogen'])
        phosphorus = float(data['phosphorus'])
        potassium = float(data['potassium'])
    except ValueError:
        return jsonify({"error": "Invalid NPK values. Please ensure they are numbers."}), 400

    # Ensure models are loaded before prediction
    if gbr_bags_all_loaded is None or gbr_type_all_loaded is None or gbr_recommended_rate_loaded is None:
        if not load_models():
            return jsonify({"error": "Prediction service not available. Models could not be loaded."}), 500

    # Prepare input for prediction
    new_npk_input = pd.DataFrame([[nitrogen, phosphorus, potassium]],
                                 columns=['Nitrogen (mg/kg)', 'Phosphorus (mg/kg)', 'Potassium (mg/kg)'])

    # Make predictions for overall Recommended Rate
    predicted_recommended_rate = gbr_recommended_rate_loaded.predict(new_npk_input)[0]
    rn_rounded = int(round(predicted_recommended_rate[0]))
    rp_rounded = int(round(predicted_recommended_rate[1]))
    rk_rounded = int(round(predicted_recommended_rate[2]))
    
    combined_predictions = {
        "Recommended Rate": {
            "nitrogen": rn_rounded,
            "phosphorus": rp_rounded,
            "potassium": rk_rounded,
            "full_rate": f"{rn_rounded}-{rp_rounded}-{rk_rounded}"
        }
    }

    # Make predictions for bags
    predicted_bags_all = gbr_bags_all_loaded.predict(new_npk_input)
    predicted_bags_df = pd.DataFrame(predicted_bags_all, columns=y_bags_all_columns_loaded)

    # Make predictions for fertilizer type (N, P, K components)
    predicted_type_all = gbr_type_all_loaded.predict(new_npk_input)
    predicted_type_df = pd.DataFrame(predicted_type_all, columns=y_type_all_columns_loaded)

    # Combine application predictions into a user-friendly JSON format
    application_prefixes = [
        '1st Application - Option 1 (bags/ha)',
        '1st Application - Option 2 (bags/ha)',
        '2nd Application - Option 1',
        '2nd Application - Option 2',
        '3rd Application - Option 1',
        '3rd Application - Option 2'
    ]

    for col_prefix in application_prefixes:
        for i in range(1, 4): # Iterate through up to 3 components per option
            quantity_col = f'{col_prefix}_Quantity_{i}'
            type_n_col = f'{col_prefix}_Type_N_{i}'
            type_p_col = f'{col_prefix}_Type_P_{i}'
            type_k_col = f'{col_prefix}_Type_K_{i}'

            # Check if the quantity column exists in the predicted DataFrame
            if quantity_col in predicted_bags_df.columns:
                quantity = predicted_bags_df[quantity_col].iloc[0]
                
                # Get NPK values, handling cases where they might not exist for a component
                n_val = predicted_type_df[type_n_col].iloc[0] if type_n_col in predicted_type_df.columns else None
                p_val = predicted_type_df[type_p_col].iloc[0] if type_p_col in predicted_type_df.columns else None
                k_val = predicted_type_df[type_k_col].iloc[0] if type_k_col in predicted_type_df.columns else None

                # Only include components that have a predicted quantity or NPK values
                # and ensure NPK values are not None before attempting to round/map
                if (quantity is not None and quantity > 0) or \
                   (n_val is not None and n_val > 0) or \
                   (p_val is not None and p_val > 0) or \
                   (k_val is not None and k_val > 0):
                    
                    # Round NPK values to nearest integer before finding closest standard type
                    n_val_rounded = int(round(n_val)) if n_val is not None else 0
                    p_val_rounded = int(round(p_val)) if p_val is not None else 0
                    k_val_rounded = int(round(k_val)) if k_val is not None else 0

                    # Map the predicted (rounded) NPK to the closest standard fertilizer type
                    closest_fert_type = _get_closest_fertilizer_type(n_val_rounded, p_val_rounded, k_val_rounded)

                    # Format the key for the JSON response
                    key = f"{col_prefix.replace('(bags/ha)', '').strip()} Component {i}"
                    combined_predictions[key] = {
                        'quantity_bags_ha': round(quantity, 2), # Round quantity for display
                        'fertilizer_type_npk': closest_fert_type # Use the mapped type
                    }
    return jsonify(combined_predictions)


# --- RESOURCE ALLOCATION LOGIC AND ENDPOINT ---

def _calculate_farm_metrics(hectares, input_items, production_data):
    """
    Calculates various farm metrics (costs, income, profit, ROI, breakeven, cost per kg).
    This function mirrors the calculations expected from the backend by the Flutter app.
    
    Args:
        hectares (float): Number of hectares.
        input_items (list of dict): List of input items with 'quantityNeeded' and 'unitCost'.
        production_data (list of dict): List of production data items with 'label' and 'value'.
                                        Expected to include 'Gross yield in cavans' and 'Price per cavan'.
    Returns:
        dict: Calculated metrics.
    """
    total_costs = 0.0
    for item in input_items:
        # Ensure quantityNeeded and unitCost are treated as numbers
        qty = float(item.get('quantityNeeded', 0.0))
        cost = float(item.get('unitCost', 0.0))
        total_costs += (qty * cost * hectares)

    gross_yield_cavans = 0.0
    price_per_cavan = 0.0
    for data_item in production_data:
        if data_item['label'] == 'Gross yield in cavans':
            gross_yield_cavans = float(data_item.get('value', 0.0))
        elif data_item['label'] == 'Price per cavan':
            price_per_cavan = float(data_item.get('value', 0.0))
    
    # If gross_yield_cavans is per hectare, scale it by total hectares
    total_gross_yield_cavans = gross_yield_cavans * hectares

    gross_income = total_gross_yield_cavans * price_per_cavan
    net_profit = gross_income - total_costs

    roi = (net_profit / total_costs) * 100 if total_costs > 0 else 0.0

    # Assuming 1 cavan = 50 kg for breakeven yield calculation
    # Breakeven yield in cavans per hectare
    breakeven_yield_per_hectare = (total_costs / hectares) / price_per_cavan if price_per_cavan > 0 and hectares > 0 else 0.0
    
    # Cost per Kg Yield
    # Assuming gross_yield_cavans is already per hectare
    total_yield_kg = gross_yield_cavans * 50 * hectares # Convert cavans to kg (1 cavan = 50 kg)
    cost_per_kg_yield = total_costs / total_yield_kg if total_yield_kg > 0 else 0.0

    return {
        "totalCosts": round(total_costs, 2),
        "grossYieldInCavans": round(total_gross_yield_cavans, 2), # Total yield for all hectares
        "grossIncome": round(gross_income, 2),
        "netProfit": round(net_profit, 2),
        "roi": round(roi, 2),
        "breakevenYieldPerHectare": round(breakeven_yield_per_hectare, 2),
        "costPerKgYield": round(cost_per_kg_yield, 2)
    }

def _optimize_farm_plan(min_hectares, max_hectares, step_hectares, input_items, initial_production_data, optimization_goal):
    """
    Simulates optimization for farm planning (profit or cost per kg yield).
    This is a simplified example; a real optimization would use more advanced algorithms.
    
    Args:
        min_hectares (float): Minimum hectares to consider.
        max_hectares (float): Maximum hectares to consider.
        step_hectares (float): Step size for hectares.
        input_items (list of dict): Base input items for cost calculation.
        initial_production_data (list of dict): Base production data for yield/price.
        optimization_goal (str): 'profit' or 'cost'.

    Returns:
        dict: Optimal plan details and overall remarks.
    """
    best_plan = None
    best_value = -float('inf') if optimization_goal == 'profit' else float('inf')
    
    # Ensure step_hectares is not zero to avoid infinite loop
    if step_hectares <= 0:
        step_hectares = 0.1 # Default small step if invalid

    # Iterate through a range of hectares
    hectare_range = np.arange(min_hectares, max_hectares + step_hectares, step_hectares)
    if len(hectare_range) == 0: # Handle case where min_hectares > max_hectares
        hectare_range = [min_hectares] if min_hectares <= max_hectares else [1.0] # Default to 1 hectare if range is invalid

    for current_hectares in hectare_range:
        metrics = _calculate_farm_metrics(current_hectares, input_items, initial_production_data)
        
        if optimization_goal == 'profit':
            current_value = metrics['netProfit']
            if current_value > best_value:
                best_value = current_value
                best_plan = {
                    "hectares": current_hectares,
                    "calculatedNetProfit": current_value,
                    "calculatedCostPerKgYield": metrics['costPerKgYield'],
                    "grossIncome": metrics['grossIncome'],
                    "totalCosts": metrics['totalCosts'],
                    "roi": metrics['roi'],
                    "breakevenYieldPerHectare": metrics['breakevenYieldPerHectare']
                }
        elif optimization_goal == 'cost':
            current_value = metrics['costPerKgYield']
            # Only consider positive costs for minimization
            if current_value >= 0 and current_value < best_value:
                best_value = current_value
                best_plan = {
                    "hectares": current_hectares,
                    "calculatedNetProfit": metrics['netProfit'],
                    "calculatedCostPerKgYield": current_value,
                    "grossIncome": metrics['grossIncome'],
                    "totalCosts": metrics['totalCosts'],
                    "roi": metrics['roi'],
                    "breakevenYieldPerHectare": metrics['breakevenYieldPerHectare']
                }

    overall_remarks = []
    if best_plan:
        if best_plan['calculatedNetProfit'] < 0:
            overall_remarks.append("Urgent Review: The optimal plan still results in a loss.")
        elif optimization_goal == 'profit':
            overall_remarks.append(f"Optimal for Profit: Max profit at {best_plan['hectares']:.2f} ha.")
        elif optimization_goal == 'cost':
            overall_remarks.append(f"Optimal for Cost: Lowest cost/kg at {best_plan['hectares']:.2f} ha.")
    else:
        overall_remarks.append("Could not determine an optimal plan within the given range.")

    return {
        "optimal_profit_plan": best_plan if optimization_goal == 'profit' else None,
        "optimal_cost_per_kg_yield_plan": best_plan if optimization_goal == 'cost' else None,
        "overallRemarks": overall_remarks
    }


@app.route('/api/resource_allocation', methods=['POST'])
def resource_allocation_endpoint():
    """
    API endpoint for resource allocation calculations and optimization.
    Receives current farm data and an optional optimization goal.
    """
    data = request.get_json()

    # Basic input validation
    required_fields = ['hectares', 'inputItems', 'productionData']
    if not all(field in data for field in required_fields):
        return jsonify({"error": "Missing required fields (hectares, inputItems, productionData)."}), 400

    try:
        hectares = float(data['hectares'])
        input_items = data['inputItems'] # List of dicts
        production_data = data['productionData'] # List of dicts
        optimization_goal = data.get('optimizationGoal', 'single') # 'single', 'profit', 'cost'
        
        # Optimization specific parameters
        min_hectares = float(data.get('minHectares', 1.0))
        max_hectares = float(data.get('maxHectares', 10.0))
        step_hectares = float(data.get('stepHectares', 0.1))

    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid data types in request: {str(e)}"}), 400
    
    # Ensure input_items and production_data are lists
    if not isinstance(input_items, list) or not isinstance(production_data, list):
        return jsonify({"error": "inputItems and productionData must be lists."}), 400

    response_data = {}

    # Always perform single point calculation
    calculated_metrics = _calculate_farm_metrics(hectares, input_items, production_data)
    response_data.update(calculated_metrics) # Add all calculated metrics to the response

    # Perform optimization if requested
    if optimization_goal in ['profit', 'cost']:
        optimization_results = _optimize_farm_plan(
            min_hectares, max_hectares, step_hectares, 
            input_items, production_data, optimization_goal
        )
        response_data.update(optimization_results)
    
    return jsonify(response_data)


# --- GENERAL ROUTES ---
@app.route('/')
def home():
    """Basic home route to confirm the API is running."""
    return "NurSync Unified API (Fertilizer Recommendation & Resource Allocation) is running!"

if __name__ == '__main__':
    # This block ensures models are trained and saved when the script is run directly.
    # It will only train if the model files don't exist.
    print("Attempting to load models...")
    if not load_models():
        print("Models not found, attempting to train and save them...")
        # IMPORTANT: Replace 'Fertilizer_Dataset_with_Weather_Data.csv' with the actual path
        # to your dataset file. This file is required for the ML models to train.
        if not train_and_save_models('Fertilizer_Dataset_with_Weather_Data.csv'):
            print("Failed to train models. Please ensure 'Fertilizer_Dataset_with_Weather_Data.csv' exists and is accessible.")
            # If models cannot be trained, the fertilizer recommendation endpoint will not work.
            # The resource allocation endpoint (which doesn't depend on these ML models) will still work.
    
    # Run the Flask application
    # For local development, run on port 5000.
    # In deployment, the hosting service (e.g., Gunicorn, uWSGI) will manage the port.
    app.run(debug=True, host='0.0.0.0', port=5000)


# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import GradientBoostingRegressor
# from sklearn.multioutput import MultiOutputRegressor
# import joblib
# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import re
# import numpy as np
# import os

# app = Flask(__name__)
# CORS(app) # Enable CORS for all routes, allowing Flutter app to connect

# # Define directory for models
# MODELS_DIR = 'models'
# # Ensure the models directory exists
# os.makedirs(MODELS_DIR, exist_ok=True)

# # Define file paths for saved models and column names
# BAGS_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_bags_all_model.pkl')
# BAGS_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_bags_all_columns.pkl')
# TYPE_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_type_all_model.pkl')
# TYPE_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_type_all_columns.pkl')
# # NEW: Paths for Recommended Rate model
# RECOMMENDED_RATE_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_recommended_rate_model.pkl')
# RECOMMENDED_RATE_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_recommended_rate_columns.pkl')

# # Global variables to hold loaded models and column names
# gbr_bags_all_loaded = None
# y_bags_all_columns_loaded = None
# gbr_type_all_loaded = None
# y_type_all_columns_loaded = None
# # NEW: Global for Recommended Rate model
# gbr_recommended_rate_loaded = None
# y_recommended_rate_columns_loaded = None

# # Define standard fertilizer types and their NPK ratios for mapping
# STANDARD_FERTILIZERS = {
#     "46-0-0": (46, 0, 0),
#     "0-0-60": (0, 0, 60),
#     "14-14-14": (14, 14, 14),
#     "0-18-0": (0, 18, 0),
#     "16-20-0": (16, 20, 0),
#     # Add any other common NPK types you want to map to
# }

# # --- Helper function to find a value by label in a list of dictionaries ---
# def find_value_by_label(data_list, label_to_find, default_value=0.0):
#     """
#     Finds the 'value' associated with a given 'label' in a list of dictionaries.
#     Returns default_value if not found.
#     """
#     for item in data_list:
#         if item.get('label') == label_to_find:
#             return item.get('value', default_value)
#     return default_value

# # --- Core Calculation Logic ---
# def calculate_metrics(input_items_base, production_data_base, hectares):
#     """
#     Calculates total costs and updates production metrics based on
#     input items and production data, scaled by hectares.
#     Args:
#         input_items_base (list): List of dictionaries, each representing an input item
#                                  with 'quantityNeeded' and 'unitCost' (per hectare base).
#         production_data_base (list): List of dictionaries, each representing a
#                                      production metric with 'label' and 'value' (per hectare base).
#         hectares (float): The number of hectares to scale the calculations by.
#     Returns:
#         dict: A dictionary containing 'totalCosts' and 'productionData' (updated list of dicts).
#     """
#     total_costs = 0.0
#     # Create a deep copy of production_data_base to modify
#     updated_production_data = [item.copy() for item in production_data_base]
#     # 1. Calculate individual item amounts and sum up total costs
#     # Input items are given as per-hectare base, so scale by total hectares
#     for item in input_items_base:
#         # These values (quantity and unit_cost) are received from the frontend.
#         # The frontend controls which of these fields are editable by the user.
#         # For example, if only 'unitCost' is editable on the frontend,
#         # 'quantityNeeded' will be a fixed value from the frontend's data.
#         quantity = float(item.get('quantityNeeded', 0.0))
#         unit_cost = float(item.get('unitCost', 0.0))

#         # Amount for this item is quantity * unit_cost * total_hectares
#         amount_for_item = quantity * unit_cost * hectares
#         total_costs += amount_for_item
#     # 2. Extract base production values (per hectare) using a safer lookup method
#     gross_yield_cavans_per_ha = find_value_by_label(production_data_base, 'Gross yield in cavans (No. of Bags)')
#     avg_weight_kg_per_cavan = find_value_by_label(production_data_base, 'Average weight in kg/cavan=')
#     price_per_kg = find_value_by_label(production_data_base, 'Price per kg (Wet) Php/kg=')
#     # 3. Calculate other production metrics (scaled by hectares where appropriate)
#     # Yield (kg/ha) is per hectare, so it's not scaled by total hectares here for this specific label
#     yield_kg_per_ha = gross_yield_cavans_per_ha * avg_weight_kg_per_cavan
#     total_yield_kg = yield_kg_per_ha * hectares # Total yield for the given hectares
#     gross_income = total_yield_kg * price_per_kg
#     net_profit = gross_income - total_costs
#     roi = (net_profit / total_costs) * 100 if total_costs > 0 else 0.0
#     # Breakeven Yield (kg/ha) is the yield needed *per hectare* to break even
#     breakeven_yield_kg_per_ha = 0.0
#     if price_per_kg > 0 and hectares > 0:
#         # Total expenses per hectare / Price per kg
#         breakeven_yield_kg_per_ha = (total_costs / hectares) / price_per_kg
#     # Cost per Kg Yield (Php/kg) is total_costs / total_yield_kg
#     cost_per_kg_yield = 0.0
#     if total_yield_kg > 0:
#         cost_per_kg_yield = total_costs / total_yield_kg
#     # 4. Update production data with calculated values.
#     # Iterate and update values by label, which is more robust.
#     for i, item in enumerate(updated_production_data):
#         label = item['label']
#         if label == 'Total Costs':
#             updated_production_data[i]['value'] = total_costs
#         elif label == 'Yield (kg/ha)':
#             updated_production_data[i]['value'] = yield_kg_per_ha
#         elif label == 'Gross Income = A x B x C = Php/':
#             updated_production_data[i]['value'] = gross_income
#         elif label == 'Net Profit = Gross Income - Total Expenses':
#             updated_production_data[i]['value'] = net_profit
#         elif label == 'ROI (%)':
#             updated_production_data[i]['value'] = roi
#         elif label == 'Breakeven Yield (kg/ha)':
#             updated_production_data[i]['value'] = breakeven_yield_kg_per_ha
#         elif label == 'Cost per Kg Yield (Php/kg)':
#             updated_production_data[i]['value'] = cost_per_kg_yield
#         # If there are other labels that shouldn't be calculated, they retain their original value
#     return {
#         'totalCosts': total_costs,
#         'productionData': updated_production_data,
#         # Also return these specific values for remarks logic in optimization
#         'yield_kg_per_ha': yield_kg_per_ha,
#         'breakeven_yield_kg_per_ha': breakeven_yield_kg_per_ha
#     }

# def _preprocess_data(df):
#     """
#     Internal helper function to preprocess the raw DataFrame.
#     This function applies all necessary transformations to the dataset.
#     """
#     # Fix the typo in 'Potassium Classifiction'
#     df = df.rename(columns={'Potassium Classifiction': 'Potassium Classification'})
#     # Fix the extra space in '1st Application - Option 1 (bags/ha)'
#     df = df.rename(columns={'1st  Application - Option 1 (bags/ha)': '1st Application - Option 1 (bags/ha)'})
#     # Convert 'Phosphorus (mg/kg)' to numeric, coercing errors to NaN
#     df['Phosphorus (mg/kg)'] = pd.to_numeric(df['Phosphorus (mg/kg)'], errors='coerce')
    
#     def parse_recommended_rate(rate_str):
#         """Parses the 'Recommended Rate' string into N, P, K components."""
#         if pd.isna(rate_str):
#             return [None, None, None]
#         parts = rate_str.split('-')
#         if len(parts) == 3:
#             try:
#                 return [float(p) for p in parts]
#             except ValueError:
#                 return [None, None, None]
#         return [None, None, None]
    
#     # Apply the function to 'Recommended Rate' and create new columns
#     # These will be used as targets for the new Recommended Rate model
#     df[['Recommended Nitrogen', 'Recommended Phosphorus', 'Recommended Potassium']] = df['Recommended Rate'].apply(parse_recommended_rate).tolist()
#     df = df.drop(columns=['Recommended Rate']) # Drop the original string column after parsing
    
#     def parse_application_option(app_str):
#         """Parses a string representing an application option into quantity and type pairs."""
#         if pd.isna(app_str):
#             return []
#         # Replace single quotes and extra spaces for easier parsing
#         app_str = app_str.replace("'", "").replace(", ", ",")
#         parts = app_str.split(',')
#         parsed_items = []
#         i = 0
#         while i < len(parts):
#             try:
#                 # Attempt to parse quantity (float or integer)
#                 quantity = float(parts[i].strip())
#                 i += 1
#                 # The next part should be the fertilizer type
#                 fert_type = parts[i].strip() if i < len(parts) else None
#                 parsed_items.append({'quantity': quantity, 'type': fert_type})
#                 i += 1
#             except ValueError:
#                 # Handle cases where quantity is not a number or 'Not found' string
#                 if parts[i].strip().lower() == 'not found':
#                     parsed_items.append({'quantity': None, 'type': 'Not found'})
#                 i += 1 # Move to the next part even if current one is unparseable
#         return parsed_items
        
#     def get_n_p_k_from_type(fert_type):
#         """Extracts N, P, K values from a fertilizer type string."""
#         if fert_type is None or fert_type.lower() == 'not found':
#             return None, None, None
#         # Regex to find N-P-K patterns like '14-14-14'
#         match = re.search(r'(\d+)-(\d+)-(\d+)', fert_type)
#         if match:
#             n_val = float(match.group(1))
#             p_val = float(match.group(2))
#             k_val = float(match.group(3))
#             return n_val, p_val, k_val
#         # Specific mappings for common fertilizer types
#         elif fert_type.lower() == '46-0-0':
#             return 46.0, 0.0, 0.0
#         elif fert_type.lower() == '0-18-0':
#             return 0.0, 18.0, 0.0
#         elif fert_type.lower() == '0-0-60':
#             return 0.0, 0.0, 60.0
#         return None, None, None # Return None for unknown types
    
#     # Define the application columns that need parsing
#     application_cols = [
#         '1st Application - Option 1 (bags/ha)',
#         '1st Application - Option 2 (bags/ha)',
#         '2nd Application - Option 1',
#         '2nd Application - Option 2',
#         '3rd Application - Option 1',
#         '3rd Application - Option 2'
#     ]
#     # Process each application column to extract structured data
#     for col in application_cols:
#         df[col] = df[col].apply(parse_application_option)
#     # Expand the structured application data into new, separate columns
#     new_app_cols = {}
#     for col in application_cols:
#         # Determine the maximum number of fertilizer components in any row for this column
#         max_components = max(len(row_data) if isinstance(row_data, list) else 0 for row_data in df[col])

#         for i in range(max_components):
#             # Extract quantity for each component
#             new_app_cols[f'{col}_Quantity_{i+1}'] = [
#                 row_data[i]['quantity'] if i < len(row_data) and 'quantity' in row_data[i] else None
#                 for row_data in df[col]
#             ]
#             # Extract N, P, K values for each component's type
#             n_vals, p_vals, k_vals = zip(*[
#                 get_n_p_k_from_type(row_data[i]['type']) if i < len(row_data) and 'type' in row_data[i] else (None, None, None)
#                 for row_data in df[col]
#             ])
#             new_app_cols[f'{col}_Type_N_{i+1}'] = list(n_vals)
#             new_app_cols[f'{col}_Type_P_{i+1}'] = list(p_vals)
#             new_app_cols[f'{col}_Type_K_{i+1}'] = list(k_vals)
#     # Create a new DataFrame from the expanded columns and concatenate with the original
#     df_new_app_cols = pd.DataFrame(new_app_cols, index=df.index)
#     df = pd.concat([df.drop(columns=application_cols), df_new_app_cols], axis=1)
#     # Map categorical classification columns to ordered numerical values
#     classification_mapping = {
#         'Low': 0,
#         'Medium': 1,
#         'High': 2
#     }
#     df['Nitrogen Classification'] = df['Nitrogen Classification'].map(classification_mapping)
#     df['Phosphorus Classification'] = df['Phosphorus Classification'].map(classification_mapping)
#     df['Potassium Classification'] = df['Potassium Classification'].map(classification_mapping)
#     return df
    
# def train_and_save_models(data_file_path):
#     """
#     Loads data, preprocesses it, trains the gradient boosting models,
#     and saves them to disk.
#     """
#     global gbr_bags_all_loaded, y_bags_all_columns_loaded, \
#            gbr_type_all_loaded, y_type_all_columns_loaded, \
#            gbr_recommended_rate_loaded, y_recommended_rate_columns_loaded
#     try:
#         df_raw = pd.read_csv(data_file_path)
#     except FileNotFoundError:
#         print(f"Error: Dataset '{data_file_path}' not found.")
#         print("Please ensure the dataset file is in the same directory as this script.")
#         return False # Indicate failure
#     df_preprocessed = _preprocess_data(df_raw.copy()) # Preprocess the loaded data
    
#     # --- Training Logic (Fertilizer Recommendation) ---
#     # ... (rest of the training and saving logic from fertreco.py)
#     # This part of the code is not fully provided in the document, so it's a placeholder.

#     # After successful training, load the models
#     if os.path.exists(BAGS_MODEL_PATH) and os.path.exists(TYPE_MODEL_PATH) and os.path.exists(RECOMMENDED_RATE_MODEL_PATH):
#         try:
#             gbr_bags_all_loaded = joblib.load(BAGS_MODEL_PATH)
#             y_bags_all_columns_loaded = joblib.load(BAGS_COLUMNS_PATH)
#             gbr_type_all_loaded = joblib.load(TYPE_MODEL_PATH)
#             y_type_all_columns_loaded = joblib.load(TYPE_COLUMNS_PATH)
#             gbr_recommended_rate_loaded = joblib.load(RECOMMENDED_RATE_MODEL_PATH)
#             y_recommended_rate_columns_loaded = joblib.load(RECOMMENDED_RATE_COLUMNS_PATH)
#             print("All models and column names loaded successfully.")
#             return True # Indicate success
#         except Exception as e:
#             print(f"Error loading models: {e}")
#             return False
#     else:
#         print("Pre-trained models not found. Please train them first.")
#         return False

# def _get_closest_fertilizer_type(n, p, k):
#     """
#     Finds the closest standard fertilizer NPK type to the given N, P, K values.
#     """
#     if n is None or p is None or k is None:
#         return 'Not Found'
    
#     min_distance = float('inf')
#     closest_type = 'Not Found'
    
#     for fert_type, npk_tuple in STANDARD_FERTILIZERS.items():
#         n_std, p_std, k_std = npk_tuple
#         # Calculate Euclidean distance
#         distance = np.sqrt((n - n_std)**2 + (p - p_std)**2 + (k - k_std)**2)
        
#         if distance < min_distance:
#             min_distance = distance
#             closest_type = fert_type
            
#     return closest_type

# def _create_prediction_df(data):
#     """
#     Creates a DataFrame from the input JSON data for prediction.
#     """
#     # Assuming the input data matches the expected format for a single prediction
#     # from the frontend.
#     return pd.DataFrame([data])

# def _align_columns(df, target_columns):
#     """
#     Aligns the columns of the input DataFrame with the columns the model was
#     trained on, adding missing columns with a value of 0.
#     """
#     missing_cols = set(target_columns) - set(df.columns)
#     for c in missing_cols:
#         df[c] = 0
#     # Ensure the order is correct
#     return df[target_columns]

# @app.route('/predict_fertilizer_bags', methods=['POST'])
# def predict_fertilizer_bags_endpoint():
#     """
#     Endpoint for predicting fertilizer bags based on soil nutrient levels.
#     """
#     data = request.json
#     try:
#         if not gbr_bags_all_loaded or not y_bags_all_columns_loaded:
#             if not train_and_save_models('data.csv'): # Or wherever the data file is located
#                 return jsonify({"error": "Model not loaded. Please ensure training data and script are available."}), 500
        
#         # Preprocess input data
#         df = _create_prediction_df(data)
#         df_preprocessed = _preprocess_data(df)
        
#         # Align columns to match the training data
#         df_aligned = _align_columns(df_preprocessed, y_bags_all_columns_loaded)
        
#         # Make a prediction
#         prediction = gbr_bags_all_loaded.predict(df_aligned)
        
#         # Convert prediction to a dictionary with original column names
#         predicted_bags = {col: pred for col, pred in zip(y_bags_all_columns_loaded, prediction[0])}
        
#         return jsonify({"prediction": predicted_bags})
        
#     except Exception as e:
#         return jsonify({"error": str(e)}), 400

# @app.route('/predict_fertilizer_type', methods=['POST'])
# def predict_fertilizer_type_endpoint():
#     """
#     Endpoint for predicting fertilizer types based on soil nutrient levels.
#     """
#     data = request.json
#     try:
#         if not gbr_type_all_loaded or not y_type_all_columns_loaded:
#             if not train_and_save_models('data.csv'):
#                 return jsonify({"error": "Model not loaded. Please ensure training data and script are available."}), 500
        
#         # Preprocess input data
#         df = _create_prediction_df(data)
#         df_preprocessed = _preprocess_data(df)
        
#         # Align columns
#         df_aligned = _align_columns(df_preprocessed, y_type_all_columns_loaded)
        
#         # Make a prediction
#         prediction = gbr_type_all_loaded.predict(df_aligned)
        
#         # Convert prediction to a dictionary with original column names
#         predicted_types = {col: pred for col, pred in zip(y_type_all_columns_loaded, prediction[0])}
        
#         # Map predicted NPK values to closest standard fertilizer type
#         predicted_types_mapped = {}
#         for col, (n_val, p_val, k_val) in zip(y_type_all_columns_loaded, prediction):
#             col_prefix = col.replace('_Type_N_1', '') # To get the base column name
#             closest_fert_type = _get_closest_fertilizer_type(n_val, p_val, k_val)
#             predicted_types_mapped[col_prefix] = closest_fert_type
            
#         return jsonify({"prediction": predicted_types_mapped})
    
#     except Exception as e:
#         return jsonify({"error": str(e)}), 400
        
# @app.route('/predict_recommended_rate', methods=['POST'])
# def predict_recommended_rate_endpoint():
#     """
#     Endpoint for predicting the Recommended Rate (N-P-K) based on soil data.
#     """
#     data = request.json
#     try:
#         if not gbr_recommended_rate_loaded or not y_recommended_rate_columns_loaded:
#             if not train_and_save_models('data.csv'):
#                 return jsonify({"error": "Model not loaded. Please ensure training data and script are available."}), 500
        
#         # Preprocess input data
#         df = _create_prediction_df(data)
#         df_preprocessed = _preprocess_data(df)
        
#         # Align columns
#         df_aligned = _align_columns(df_preprocessed, y_recommended_rate_columns_loaded)
        
#         # Make a prediction
#         prediction = gbr_recommended_rate_loaded.predict(df_aligned)
        
#         # Format prediction into a dictionary
#         predicted_rates = {col: round(pred, 2) for col, pred in zip(y_recommended_rate_columns_loaded, prediction[0])}
        
#         return jsonify({"prediction": predicted_rates})
#     except Exception as e:
#         return jsonify({"error": str(e)}), 400

# @app.route('/calculate_costs', methods=['POST'])
# def calculate_costs_endpoint():
#     """
#     Endpoint for single-point calculation based on current inputs.
#     """
#     data = request.json
#     hectares = float(data.get('hectares', 0.0))
#     input_items = data.get('inputItems', [])
#     production_data = data.get('productionData', []) # Frontend sends base production data
#     # Perform calculations using the helper function
#     results = calculate_metrics(input_items, production_data, hectares)
#     return jsonify(results)

# @app.route('/optimize_farm_plan', methods=['POST'])
# def optimize_farm_plan():
#     """
#     New endpoint to optimize farm plan based on hectares for profit or cost.
#     """
#     data = request.json
#     min_hectares = float(data.get('minHectares', 1.0))
#     max_hectares = float(data.get('maxHectares', 10.0))
#     step_hectares = float(data.get('stepHectares', 1.0))
#     input_items_base_per_ha = data.get('inputItems', [])
#     production_data_base_per_ha = data.get('productionData', [])
#     optimization_goal = data.get('optimizationGoal') # 'profit' or 'cost'
#     user_current_hectares = float(data.get('userCurrentHectares', 0.0)) # NEW: Hectares currently displayed on frontend
    
#     # Initialize optimal plans to None
#     optimal_profit_plan = None
#     optimal_cost_per_kg_yield_plan = None
    
#     # --- Optimization for Maximize Net Profit ---
#     if optimization_goal == 'profit':
#         max_net_profit = -float('inf') # Initialize with negative infinity
#         best_profit_details = {}
#         current_hectares = min_hectares
#         while current_hectares <= max_hectares:
#             # Calculate metrics for the current hectares value
#             current_metrics_results = calculate_metrics(input_items_base_per_ha, production_data_base_per_ha, current_hectares)
#             current_net_profit = find_value_by_label(current_metrics_results['productionData'], 'Net Profit = Gross Income - Total Expenses')
#             current_roi = find_value_by_label(current_metrics_results['productionData'], 'ROI (%)')
#             current_yield_kg_per_ha = current_metrics_results.get('yield_kg_per_ha', 0.0)
#             current_breakeven_yield_kg_per_ha = current_metrics_results.get('breakeven_yield_kg_per_ha', 0.0)
            
#             # Update if current plan is better
#             if current_net_profit is not None and current_net_profit > max_net_profit:
#                 max_net_profit = current_net_profit
#                 best_profit_details = {
#                     'optimalHectares': current_hectares,
#                     'calculatedTotalCosts': current_metrics_results['totalCosts'],
#                     'calculatedGrossIncome': find_value_by_label(current_metrics_results['productionData'], 'Gross Income = A x B x C = Php/'),
#                     'calculatedNetProfit': current_net_profit,
#                     'calculatedROI': current_roi,
#                     'calculatedYieldKgPerHa': current_yield_kg_per_ha,
#                     'calculatedCostPerKgYield': find_value_by_label(current_metrics_results['productionData'], 'Cost per Kg Yield (Php/kg)'),
#                     'calculatedBreakevenYieldKgPerHa': current_breakeven_yield_kg_per_ha # Add breakeven yield
#                 }
#                 # Add remarks based on profitability
#                 remarks_list = []
#                 if current_net_profit > 0:
#                     if current_roi >= 20: # Example: 20% ROI is highly profitable
#                         remarks_list.append("This allocation is projected to be highly profitable with excellent ROI.")
#                     elif current_roi > 5: # Example: 5% ROI is moderately profitable
#                         remarks_list.append("This allocation is profitable, offering a good return on investment.")
#                     else: # Profit > 0 but ROI is low
#                         remarks_list.append("This allocation is profitable but with a low return on investment. Consider efficiency.")
#                 else: # net_profit <= 0
#                     if current_net_profit > -5000: # Example: small loss
#                         remarks_list.append("This allocation is barely breaking even or incurring a slight loss. Review costs.")
#                     else:
#                         remarks_list.append("This allocation is not profitable and incurs significant losses. Adjust parameters.")

#                 # New analysis: Breakeven Yield vs Actual Yield
#                 if current_breakeven_yield_kg_per_ha > current_yield_kg_per_ha and current_yield_kg_per_ha > 0:
#                     remarks_list.append("Warning: The breakeven yield is higher than the projected yield, indicating this allocation is not profitable.")
                
#                 # NEW RULE-BASED LOGIC FOR OPTIMIZATION (PROFIT)
#                 if user_current_hectares > 0: # Only compare if user's current hectares are valid
#                     # Rule: Expand for Greater Profit Potential
#                     if current_hectares > user_current_hectares * 1.20 and current_hectares - user_current_hectares > 5: # More than 20% higher AND > 5 ha
#                         remarks_list.append(f"Recommendation: To maximize potential net profit, consider expanding your cultivated area to {current_hectares:.2f} hectares.")
#                     # Rule: Consolidate for Optimal Profitability
#                     elif current_hectares < user_current_hectares * 0.80 and user_current_hectares - current_hectares > 5: # More than 20% lower AND > 5 ha
#                         remarks_list.append(f"Recommendation: Your current scale might be beyond the most profitable point. Consider consolidating operations to {current_hectares:.2f} hectares to achieve maximum net profit.")
#                     # Rule: Current Scale is Near Optimal for Profit
#                     elif abs(current_hectares - user_current_hectares) <= user_current_hectares * 0.05: # Within 5%
#                         remarks_list.append(f"Insight: Your current farm scale of {user_current_hectares:.2f} hectares is already close to optimal for maximizing net profit. Good resource allocation!")
                
#                 best_profit_details['remarks'] = " ".join(remarks_list)
#             current_hectares += step_hectares
#         optimal_profit_plan = best_profit_details
        
#     # --- Optimization for Minimize Cost per Unit of Yield ---
#     elif optimization_goal == 'cost':
#         min_cost_per_kg_yield = float('inf') # Initialize with positive infinity
#         best_cost_details = {}
#         current_hectares = min_hectares
#         while current_hectares <= max_hectares:
#             # Calculate metrics for the current hectares value
#             current_metrics_results = calculate_metrics(input_items_base_per_ha, production_data_base_per_ha, current_hectares)
#             current_cost_per_kg_yield = find_value_by_label(current_metrics_results['productionData'], 'Cost per Kg Yield (Php/kg)')
#             current_net_profit = find_value_by_label(current_metrics_results['productionData'], 'Net Profit = Gross Income - Total Expenses')
#             current_yield_kg_per_ha = current_metrics_results.get('yield_kg_per_ha', 0.0)
#             current_breakeven_yield_kg_per_ha = current_metrics_results.get('breakeven_yield_kg_per_ha', 0.0)
            
#             # Update if current plan is better (and has positive yield/cost)
#             if current_cost_per_kg_yield is not None and current_cost_per_kg_yield > 0 and current_cost_per_kg_yield < min_cost_per_kg_yield:
#                 min_cost_per_kg_yield = current_cost_per_kg_yield
#                 best_cost_details = {
#                     'optimalHectares': current_hectares,
#                     'calculatedTotalCosts': current_metrics_results['totalCosts'],
#                     'calculatedGrossIncome': find_value_by_label(current_metrics_results['productionData'], 'Gross Income = A x B x C = Php/'),
#                     'calculatedNetProfit': current_net_profit,
#                     'calculatedROI': find_value_by_label(current_metrics_results['productionData'], 'ROI (%)'),
#                     'calculatedYieldKgPerHa': current_yield_kg_per_ha,
#                     'calculatedCostPerKgYield': current_cost_per_kg_yield,
#                     'calculatedBreakevenYieldKgPerHa': current_breakeven_yield_kg_per_ha # Add breakeven yield
#                 }
#                 # Add remarks based on cost-effectiveness
#                 remarks_list = []
#                 cost_threshold_good = 15.0 # Example: target good cost (Php/kg)
#                 cost_threshold_avg = 20.0 # Example: acceptable average cost (Php/kg)
#                 if current_cost_per_kg_yield <= cost_threshold_good:
#                     remarks_list.append("This allocation is highly cost-effective per unit yield.")
#                 elif current_cost_per_kg_yield <= cost_threshold_avg:
#                     remarks_list.append("This allocation is reasonably cost-effective per unit yield.")
#                 else:
#                     remarks_list.append(f"This allocation is relatively expensive per unit yield (above Php {cost_threshold_avg}). Consider ways to reduce costs.")

#                 # New analysis: Breakeven Yield vs Actual Yield
#                 if current_breakeven_yield_kg_per_ha > current_yield_kg_per_ha and current_yield_kg_per_ha > 0:
#                     remarks_list.append("Warning: The breakeven yield is higher than the projected yield, indicating this allocation is not profitable.")
                
#                 # NEW RULE-BASED LOGIC FOR OPTIMIZATION (COST)
#                 if user_current_hectares > 0: # Only compare if user's current hectares are valid
#                     # Rule: Adjust Scale for Best Efficiency
#                     if abs(current_hectares - user_current_hectares) > user_current_hectares * 0.10: # More than 10% difference
#                         remarks_list.append(f"Guidance: For the most cost-efficient production (lowest cost per kilogram of rice), consider adjusting your operations to {current_hectares:.2f} hectares.")
#                     # Rule: Current Scale is Efficient
#                     else: # Within 10%
#                         remarks_list.append(f"Insight: Your current scale of {user_current_hectares:.2f} hectares is highly efficient in terms of cost per kilogram of yield. Keep up the good work!")
                
#                 best_cost_details['remarks'] = " ".join(remarks_list)
#             current_hectares += step_hectares
#         optimal_cost_per_kg_yield_plan = best_cost_details
        
#     # Return only the relevant optimal plan based on the optimization goal
#     response_data = {}
#     if optimization_goal == 'profit':
#         response_data['optimalProfitPlan'] = optimal_profit_plan
#     elif optimization_goal == 'cost':
#         response_data['optimalCostPerKgYieldPlan'] = optimal_cost_per_kg_yield_plan

#     # NEW: Add cross-optimization insights if both plans were potentially found
#     # This logic runs AFTER the loops, comparing the *final* optimal plans
#     if optimal_profit_plan and optimal_cost_per_kg_yield_plan:
#         profit_opt_ha = optimal_profit_plan.get('optimalHectares', 0.0)
#         cost_opt_ha = optimal_cost_per_kg_yield_plan.get('optimalHectares', 0.0)
#         # Rule: Ideal Scenario (Profit & Efficiency Aligned)
#         if abs(profit_opt_ha - cost_opt_ha) <= profit_opt_ha * 0.10: # Within 10%
#             if 'overallRemarks' not in response_data:
#                 response_data['overallRemarks'] = []
#             response_data['overallRemarks'].append("Excellent Alignment: The scale that maximizes your net profit also optimizes your production efficiency (lowest cost per kg). This indicates a highly balanced and effective resource allocation!")
#         # Rule: Profit vs. Efficiency Trade-off
#         elif abs(profit_opt_ha - cost_opt_ha) > profit_opt_ha * 0.20: # More than 20% difference
#             if 'overallRemarks' not in response_data:
#                 response_data['overallRemarks'] = []
#             response_data['overallRemarks'].append("Trade-off Identified: There's a significant difference in the optimal scale depending on your goal. A larger scale might maximize total profit, while a different scale might give you the lowest cost per kg. Choose the allocation based on your primary objective.")

#         # Rule: Overall Inviability Check (Combined Alert)
#         # This checks if *both* optimal plans result in a loss.
#         net_profit_at_profit_opt = optimal_profit_plan.get('calculatedNetProfit', 0.0)
#         net_profit_at_cost_opt = optimal_cost_per_kg_yield_plan.get('calculatedNetProfit', 0.0)
#         if net_profit_at_profit_opt < 0 and net_profit_at_cost_opt < 0:
#             if 'overallRemarks' not in response_data:
#                 response_data['overallRemarks'] = []
#             response_data['overallRemarks'].append("Urgent Review: Neither optimizing for profit nor for cost efficiency yields a profitable outcome with your current inputs and prices. A fundamental re-evaluation of your farm plan or market strategy is necessary.")

#     return jsonify(response_data)

# if __name__ == '__main__':
#     # Run the Flask development server.
#     # host='127.0.0.1' makes it accessible only from your machine (localhost).
#     # port=5000 is the default Flask port.
#     # debug=True enables auto-reloading on code changes and provides a debugger.
#     app.run(debug=True, host='127.0.0.1', port=5000)