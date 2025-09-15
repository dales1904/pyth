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
# NEW: Paths for Recommended Rate model
RECOMMENDED_RATE_MODEL_PATH = os.path.join(MODELS_DIR, 'gbr_recommended_rate_model.pkl')
RECOMMENDED_RATE_COLUMNS_PATH = os.path.join(MODELS_DIR, 'y_recommended_rate_columns.pkl')


# Global variables to hold loaded models and column names
gbr_bags_all_loaded = None
y_bags_all_columns_loaded = None
gbr_type_all_loaded = None
y_type_all_columns_loaded = None
# NEW: Global for Recommended Rate model
gbr_recommended_rate_loaded = None
y_recommended_rate_columns_loaded = None


# Define standard fertilizer types and their NPK ratios for mapping
STANDARD_FERTILIZERS = {
    "46-0-0": (46, 0, 0),
    "0-0-60": (0, 0, 60),
    "14-14-14": (14, 14, 14),
    "0-18-0": (0, 18, 0),
    "16-20-0": (16, 20, 0),
    # Add any other common NPK types you want to map to
}

def _preprocess_data(df):
    """
    Internal helper function to preprocess the raw DataFrame.
    This function applies all necessary transformations to the dataset.
    """
    # Fix the typo in 'Potassium Classifiction'
    df = df.rename(columns={'Potassium Classifiction': 'Potassium Classification'})
    # Fix the extra space in '1st Application - Option 1 (bags/ha)'
    df = df.rename(columns={'1st  Application - Option 1 (bags/ha)': '1st Application - Option 1 (bags/ha)'})

    # Convert 'Phosphorus (mg/kg)' to numeric, coercing errors to NaN
    df['Phosphorus (mg/kg)'] = pd.to_numeric(df['Phosphorus (mg/kg)'], errors='coerce')

    def parse_recommended_rate(rate_str):
        """Parses the 'Recommended Rate' string into N, P, K components."""
        if pd.isna(rate_str):
            return [None, None, None]
        parts = rate_str.split('-')
        if len(parts) == 3:
            try:
                return [float(p) for p in parts]
            except ValueError:
                return [None, None, None]
        return [None, None, None]

    # Apply the function to 'Recommended Rate' and create new columns
    # These will be used as targets for the new Recommended Rate model
    df[['Recommended Nitrogen', 'Recommended Phosphorus', 'Recommended Potassium']] = df['Recommended Rate'].apply(parse_recommended_rate).tolist()
    df = df.drop(columns=['Recommended Rate']) # Drop the original string column after parsing

    def parse_application_option(app_str):
        """Parses a string representing an application option into quantity and type pairs."""
        if pd.isna(app_str):
            return []
        # Replace single quotes and extra spaces for easier parsing
        app_str = app_str.replace("'", "").replace(", ", ",")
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
            except ValueError:
                # Handle cases where quantity is not a number or 'Not found' string
                if parts[i].strip().lower() == 'not found':
                    parsed_items.append({'quantity': None, 'type': 'Not found'})
                i += 1 # Move to the next part even if current one is unparseable
        return parsed_items

    def get_n_p_k_from_type(fert_type):
        """Extracts N, P, K values from a fertilizer type string."""
        if fert_type is None or fert_type.lower() == 'not found':
            return None, None, None
        # Regex to find N-P-K patterns like '14-14-14'
        match = re.search(r'(\d+)-(\d+)-(\d+)', fert_type)
        if match:
            n_val = float(match.group(1))
            p_val = float(match.group(2))
            k_val = float(match.group(3))
            return n_val, p_val, k_val
        # Specific mappings for common fertilizer types
        elif fert_type.lower() == '46-0-0':
            return 46.0, 0.0, 0.0
        elif fert_type.lower() == '0-18-0':
            return 0.0, 18.0, 0.0
        elif fert_type.lower() == '0-0-60':
            return 0.0, 0.0, 60.0
        return None, None, None # Return None for unknown types

    # Define the application columns that need parsing
    application_cols = [
        '1st Application - Option 1 (bags/ha)',
        '1st Application - Option 2 (bags/ha)',
        '2nd Application - Option 1',
        '2nd Application - Option 2',
        '3rd Application - Option 1',
        '3rd Application - Option 2'
    ]

    # Process each application column to extract structured data
    for col in application_cols:
        df[col] = df[col].apply(parse_application_option)

    # Expand the structured application data into new, separate columns
    new_app_cols = {}
    for col in application_cols:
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
                get_n_p_k_from_type(row_data[i]['type']) if i < len(row_data) and 'type' in row_data[i] else (None, None, None)
                for row_data in df[col]
            ])
            new_app_cols[f'{col}_Type_N_{i+1}'] = list(n_vals)
            new_app_cols[f'{col}_Type_P_{i+1}'] = list(p_vals)
            new_app_cols[f'{col}_Type_K_{i+1}'] = list(k_vals)

    # Create a new DataFrame from the expanded columns and concatenate with the original
    df_new_app_cols = pd.DataFrame(new_app_cols, index=df.index)
    df = pd.concat([df.drop(columns=application_cols), df_new_app_cols], axis=1)

    # Map categorical classification columns to ordered numerical values
    classification_mapping = {
        'Low': 0,
        'Medium': 1,
        'High': 2
    }
    df['Nitrogen Classification'] = df['Nitrogen Classification'].map(classification_mapping)
    df['Phosphorus Classification'] = df['Phosphorus Classification'].map(classification_mapping)
    df['Potassium Classification'] = df['Potassium Classification'].map(classification_mapping)

    return df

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
    X = df_preprocessed[['Nitrogen (mg/kg)', 'Phosphorus (mg/kg)', 'Potassium (mg/kg)']]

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
    
    # NEW: Define targets for Recommended Rate
    y_recommended_rate = df_preprocessed[['Recommended Nitrogen', 'Recommended Phosphorus', 'Recommended Potassium']]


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

    # NEW: Train and save Recommended Rate model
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
        # NEW: Load Recommended Rate model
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

@app.route('/predict', methods=['POST'])
def predict():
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

@app.route('/')
def home():
    """Basic home route to confirm the API is running."""
    return "Fertilizer Recommendation API is running!"

if __name__ == '__main__':
    # This block ensures models are trained and saved when the script is run directly.
    print("Attempting to load models...")
    if not load_models():
        print("Models not found, attempting to train and save them...")
        if not train_and_save_models('Fertilizer_Dataset_with_Weather_Data.csv'):
            print("Failed to train models. Please check dataset path and permissions.")
            exit() # Exit if we can't get models ready

    # Run the Flask application
    app.run(debug=True, host='0.0.0.0', port=5000)
