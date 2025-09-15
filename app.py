from flask import Flask, request, jsonify
from flask_cors import CORS # Import CORS to allow requests from your Flutter app

app = Flask(__name__)
CORS(app) # Enable CORS for all routes

# --- Helper function to find a value by label in a list of dictionaries ---
def find_value_by_label(data_list, label_to_find, default_value=0.0):
    """
    Finds the 'value' associated with a given 'label' in a list of dictionaries.
    Returns default_value if not found.
    """
    for item in data_list:
        if item.get('label') == label_to_find:
            return item.get('value', default_value)
    return default_value

# --- Core Calculation Logic ---
def calculate_metrics(input_items_base, production_data_base, hectares):
    """
    Calculates total costs and updates production metrics based on
    input items and production data, scaled by hectares.

    Args:
        input_items_base (list): List of dictionaries, each representing an input item
                                 with 'quantityNeeded' and 'unitCost' (per hectare base).
        production_data_base (list): List of dictionaries, each representing a
                                     production metric with 'label' and 'value' (per hectare base).
        hectares (float): The number of hectares to scale the calculations by.

    Returns:
        dict: A dictionary containing 'totalCosts' and 'productionData' (updated list of dicts).
    """
    total_costs = 0.0
    # Create a deep copy of production_data_base to modify
    updated_production_data = [item.copy() for item in production_data_base]

    # 1. Calculate individual item amounts and sum up total costs
    # Input items are given as per-hectare base, so scale by total hectares
    for item in input_items_base:
        # These values (quantity and unit_cost) are received from the frontend.
        # The frontend controls which of these fields are editable by the user.
        # For example, if only 'unitCost' is editable on the frontend,
        # 'quantityNeeded' will be a fixed value from the frontend's data.
        quantity = float(item.get('quantityNeeded', 0.0))
        unit_cost = float(item.get('unitCost', 0.0))
        
        # Amount for this item is quantity * unit_cost * total_hectares
        amount_for_item = quantity * unit_cost * hectares
        total_costs += amount_for_item

    # 2. Extract base production values (per hectare) using a safer lookup method
    gross_yield_cavans_per_ha = find_value_by_label(production_data_base, 'Gross yield in cavans (No. of Bags)')
    avg_weight_kg_per_cavan = find_value_by_label(production_data_base, 'Average weight in kg/cavan=')
    price_per_kg = find_value_by_label(production_data_base, 'Price per kg (Wet) Php/kg=')

    # 3. Calculate other production metrics (scaled by hectares where appropriate)
    # Yield (kg/ha) is per hectare, so it's not scaled by total hectares here for this specific label
    yield_kg_per_ha = gross_yield_cavans_per_ha * avg_weight_kg_per_cavan
    total_yield_kg = yield_kg_per_ha * hectares # Total yield for the given hectares

    gross_income = total_yield_kg * price_per_kg
    net_profit = gross_income - total_costs

    roi = (net_profit / total_costs) * 100 if total_costs > 0 else 0.0

    # Breakeven Yield (kg/ha) is the yield needed *per hectare* to break even
    breakeven_yield_kg_per_ha = 0.0
    if price_per_kg > 0 and hectares > 0:
        # Total expenses per hectare / Price per kg
        breakeven_yield_kg_per_ha = (total_costs / hectares) / price_per_kg

    # Cost per Kg Yield (Php/kg) is total_costs / total_yield_kg
    cost_per_kg_yield = 0.0
    if total_yield_kg > 0:
        cost_per_kg_yield = total_costs / total_yield_kg

    # 4. Update production data with calculated values.
    # Iterate and update values by label, which is more robust.
    for i, item in enumerate(updated_production_data):
        label = item['label']
        if label == 'Total Costs':
            updated_production_data[i]['value'] = total_costs
        elif label == 'Yield (kg/ha)':
            updated_production_data[i]['value'] = yield_kg_per_ha
        elif label == 'Gross Income = A x B x C = Php/':
            updated_production_data[i]['value'] = gross_income
        elif label == 'Net Profit = Gross Income - Total Expenses':
            updated_production_data[i]['value'] = net_profit
        elif label == 'ROI (%)':
            updated_production_data[i]['value'] = roi
        elif label == 'Breakeven Yield (kg/ha)':
            updated_production_data[i]['value'] = breakeven_yield_kg_per_ha
        elif label == 'Cost per Kg Yield (Php/kg)':
            updated_production_data[i]['value'] = cost_per_kg_yield
        # If there are other labels that shouldn't be calculated, they retain their original value

    return {
        'totalCosts': total_costs,
        'productionData': updated_production_data,
        # Also return these specific values for remarks logic in optimization
        'yield_kg_per_ha': yield_kg_per_ha,
        'breakeven_yield_kg_per_ha': breakeven_yield_kg_per_ha
    }

@app.route('/calculate_costs', methods=['POST'])
def calculate_costs_endpoint():
    """
    Endpoint for single-point calculation based on current inputs.
    """
    data = request.json
    hectares = float(data.get('hectares', 0.0))
    input_items = data.get('inputItems', [])
    production_data = data.get('productionData', []) # Frontend sends base production data

    # Perform calculations using the helper function
    results = calculate_metrics(input_items, production_data, hectares)
    return jsonify(results)

@app.route('/optimize_farm_plan', methods=['POST'])
def optimize_farm_plan():
    """
    New endpoint to optimize farm plan based on hectares for profit or cost.
    """
    data = request.json
    min_hectares = float(data.get('minHectares', 1.0))
    max_hectares = float(data.get('maxHectares', 10.0))
    step_hectares = float(data.get('stepHectares', 1.0))
    input_items_base_per_ha = data.get('inputItems', [])
    production_data_base_per_ha = data.get('productionData', [])
    optimization_goal = data.get('optimizationGoal') # 'profit' or 'cost'
    user_current_hectares = float(data.get('userCurrentHectares', 0.0)) # NEW: Hectares currently displayed on frontend

    # Initialize optimal plans to None
    optimal_profit_plan = None
    optimal_cost_per_kg_yield_plan = None

    # --- Optimization for Maximize Net Profit ---
    if optimization_goal == 'profit':
        max_net_profit = -float('inf') # Initialize with negative infinity
        best_profit_details = {}

        current_hectares = min_hectares
        while current_hectares <= max_hectares:
            # Calculate metrics for the current hectares value
            current_metrics_results = calculate_metrics(input_items_base_per_ha, production_data_base_per_ha, current_hectares)
            current_net_profit = find_value_by_label(current_metrics_results['productionData'], 'Net Profit = Gross Income - Total Expenses')
            current_roi = find_value_by_label(current_metrics_results['productionData'], 'ROI (%)')
            current_yield_kg_per_ha = current_metrics_results.get('yield_kg_per_ha', 0.0)
            current_breakeven_yield_kg_per_ha = current_metrics_results.get('breakeven_yield_kg_per_ha', 0.0)


            # Update if current plan is better
            if current_net_profit is not None and current_net_profit > max_net_profit:
                max_net_profit = current_net_profit
                best_profit_details = {
                    'optimalHectares': current_hectares,
                    'calculatedTotalCosts': current_metrics_results['totalCosts'],
                    'calculatedGrossIncome': find_value_by_label(current_metrics_results['productionData'], 'Gross Income = A x B x C = Php/'),
                    'calculatedNetProfit': current_net_profit,
                    'calculatedROI': current_roi,
                    'calculatedYieldKgPerHa': current_yield_kg_per_ha,
                    'calculatedCostPerKgYield': find_value_by_label(current_metrics_results['productionData'], 'Cost per Kg Yield (Php/kg)'),
                    'calculatedBreakevenYieldKgPerHa': current_breakeven_yield_kg_per_ha # Add breakeven yield
                }
                # Add remarks based on profitability
                remarks_list = []
                if current_net_profit > 0:
                    if current_roi >= 20: # Example: 20% ROI is highly profitable
                        remarks_list.append("This allocation is projected to be highly profitable with excellent ROI.")
                    elif current_roi > 5: # Example: 5% ROI is moderately profitable
                        remarks_list.append("This allocation is profitable, offering a good return on investment.")
                    else: # Profit > 0 but ROI is low
                        remarks_list.append("This allocation is profitable but with a low return on investment. Consider efficiency.")
                else: # net_profit <= 0
                    if current_net_profit > -5000: # Example: small loss
                        remarks_list.append("This allocation is barely breaking even or incurring a slight loss. Review costs.")
                    else:
                        remarks_list.append("This allocation is not profitable and incurs significant losses. Adjust parameters.")
                
                # New analysis: Breakeven Yield vs Actual Yield
                if current_breakeven_yield_kg_per_ha > current_yield_kg_per_ha and current_yield_kg_per_ha > 0:
                    remarks_list.append("Warning: The breakeven yield is higher than the projected yield, indicating this allocation is not profitable.")

                # NEW RULE-BASED LOGIC FOR OPTIMIZATION (PROFIT)
                if user_current_hectares > 0: # Only compare if user's current hectares are valid
                    # Rule: Expand for Greater Profit Potential
                    if current_hectares > user_current_hectares * 1.20 and current_hectares - user_current_hectares > 5: # More than 20% higher AND > 5 ha
                        remarks_list.append(f"Recommendation: To maximize potential net profit, consider expanding your cultivated area to {current_hectares:.2f} hectares.")
                    # Rule: Consolidate for Optimal Profitability
                    elif current_hectares < user_current_hectares * 0.80 and user_current_hectares - current_hectares > 5: # More than 20% lower AND > 5 ha
                        remarks_list.append(f"Recommendation: Your current scale might be beyond the most profitable point. Consider consolidating operations to {current_hectares:.2f} hectares to achieve maximum net profit.")
                    # Rule: Current Scale is Near Optimal for Profit
                    elif abs(current_hectares - user_current_hectares) <= user_current_hectares * 0.05: # Within 5%
                        remarks_list.append(f"Insight: Your current farm scale of {user_current_hectares:.2f} hectares is already close to optimal for maximizing net profit. Good resource allocation!")

                best_profit_details['remarks'] = " ".join(remarks_list)

            current_hectares += step_hectares
        optimal_profit_plan = best_profit_details

    # --- Optimization for Minimize Cost per Unit of Yield ---
    elif optimization_goal == 'cost':
        min_cost_per_kg_yield = float('inf') # Initialize with positive infinity
        best_cost_details = {}

        current_hectares = min_hectares
        while current_hectares <= max_hectares:
            # Calculate metrics for the current hectares value
            current_metrics_results = calculate_metrics(input_items_base_per_ha, production_data_base_per_ha, current_hectares)
            current_cost_per_kg_yield = find_value_by_label(current_metrics_results['productionData'], 'Cost per Kg Yield (Php/kg)')
            current_net_profit = find_value_by_label(current_metrics_results['productionData'], 'Net Profit = Gross Income - Total Expenses')
            current_yield_kg_per_ha = current_metrics_results.get('yield_kg_per_ha', 0.0)
            current_breakeven_yield_kg_per_ha = current_metrics_results.get('breakeven_yield_kg_per_ha', 0.0)

            # Update if current plan is better (and has positive yield/cost)
            if current_cost_per_kg_yield is not None and current_cost_per_kg_yield > 0 and current_cost_per_kg_yield < min_cost_per_kg_yield:
                min_cost_per_kg_yield = current_cost_per_kg_yield
                best_cost_details = {
                    'optimalHectares': current_hectares,
                    'calculatedTotalCosts': current_metrics_results['totalCosts'],
                    'calculatedGrossIncome': find_value_by_label(current_metrics_results['productionData'], 'Gross Income = A x B x C = Php/'),
                    'calculatedNetProfit': current_net_profit,
                    'calculatedROI': find_value_by_label(current_metrics_results['productionData'], 'ROI (%)'),
                    'calculatedYieldKgPerHa': current_yield_kg_per_ha,
                    'calculatedCostPerKgYield': current_cost_per_kg_yield,
                    'calculatedBreakevenYieldKgPerHa': current_breakeven_yield_kg_per_ha # Add breakeven yield
                }
                # Add remarks based on cost-effectiveness
                remarks_list = []
                cost_threshold_good = 15.0 # Example: target good cost (Php/kg)
                cost_threshold_avg = 20.0 # Example: acceptable average cost (Php/kg)

                if current_cost_per_kg_yield <= cost_threshold_good:
                    remarks_list.append("This allocation is highly cost-effective per unit yield.")
                elif current_cost_per_kg_yield <= cost_threshold_avg:
                    remarks_list.append("This allocation is reasonably cost-effective per unit yield.")
                else:
                    remarks_list.append(f"This allocation is relatively expensive per unit yield (above Php {cost_threshold_avg}). Consider ways to reduce costs.")
                
                # New analysis: Breakeven Yield vs Actual Yield
                if current_breakeven_yield_kg_per_ha > current_yield_kg_per_ha and current_yield_kg_per_ha > 0:
                    remarks_list.append("Warning: The breakeven yield is higher than the projected yield, indicating this allocation is not profitable.")

                # NEW RULE-BASED LOGIC FOR OPTIMIZATION (COST)
                if user_current_hectares > 0: # Only compare if user's current hectares are valid
                    # Rule: Adjust Scale for Best Efficiency
                    if abs(current_hectares - user_current_hectares) > user_current_hectares * 0.10: # More than 10% difference
                        remarks_list.append(f"Guidance: For the most cost-efficient production (lowest cost per kilogram of rice), consider adjusting your operations to {current_hectares:.2f} hectares.")
                    # Rule: Current Scale is Efficient
                    else: # Within 10%
                        remarks_list.append(f"Insight: Your current scale of {user_current_hectares:.2f} hectares is highly efficient in terms of cost per kilogram of yield. Keep up the good work!")

                best_cost_details['remarks'] = " ".join(remarks_list)

            current_hectares += step_hectares
        optimal_cost_per_kg_yield_plan = best_cost_details

    # Return only the relevant optimal plan based on the optimization goal
    response_data = {}
    if optimization_goal == 'profit':
        response_data['optimalProfitPlan'] = optimal_profit_plan
    elif optimization_goal == 'cost':
        response_data['optimalCostPerKgYieldPlan'] = optimal_cost_per_kg_yield_plan

    # NEW: Add cross-optimization insights if both plans were potentially found
    # This logic runs AFTER the loops, comparing the *final* optimal plans
    if optimal_profit_plan and optimal_cost_per_kg_yield_plan:
        profit_opt_ha = optimal_profit_plan.get('optimalHectares', 0.0)
        cost_opt_ha = optimal_cost_per_kg_yield_plan.get('optimalHectares', 0.0)

        # Rule: Ideal Scenario (Profit & Efficiency Aligned)
        if abs(profit_opt_ha - cost_opt_ha) <= profit_opt_ha * 0.10: # Within 10%
            if 'overallRemarks' not in response_data:
                response_data['overallRemarks'] = []
            response_data['overallRemarks'].append("Excellent Alignment: The scale that maximizes your net profit also optimizes your production efficiency (lowest cost per kg). This indicates a highly balanced and effective resource allocation!")
        # Rule: Profit vs. Efficiency Trade-off
        elif abs(profit_opt_ha - cost_opt_ha) > profit_opt_ha * 0.20: # More than 20% difference
            if 'overallRemarks' not in response_data:
                response_data['overallRemarks'] = []
            response_data['overallRemarks'].append("Trade-off Identified: There's a significant difference in the optimal scale depending on your goal. A larger scale might maximize total profit, while a different scale might give you the lowest cost per kg. Choose the allocation based on your primary objective.")
        
        # Rule: Overall Inviability Check (Combined Alert)
        # This checks if *both* optimal plans result in a loss.
        net_profit_at_profit_opt = optimal_profit_plan.get('calculatedNetProfit', 0.0)
        net_profit_at_cost_opt = optimal_cost_per_kg_yield_plan.get('calculatedNetProfit', 0.0)

        if net_profit_at_profit_opt < 0 and net_profit_at_cost_opt < 0:
            if 'overallRemarks' not in response_data:
                response_data['overallRemarks'] = []
            response_data['overallRemarks'].append("Urgent Review: Neither optimizing for profit nor for cost efficiency yields a profitable outcome with your current inputs and prices. A fundamental re-evaluation of your farm plan or market strategy is necessary.")


    return jsonify(response_data)

if __name__ == '__main__':
    # Run the Flask development server.
    # host='127.0.0.1' makes it accessible only from your machine (localhost).
    # port=5000 is the default Flask port.
    # debug=True enables auto-reloading on code changes and provides a debugger.
    app.run(debug=True, host='127.0.0.1', port=5000)
