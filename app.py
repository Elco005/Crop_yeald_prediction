from flask import Flask, render_template, request, session, make_response
import pickle
import numpy as np
import pandas as pd
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

app = Flask(__name__)
app.secret_key = "replace_with_a_secure_random_key"

# Load model and columns
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# Categorical fields that should use dropdowns
# NOTE: Training data used Soil_Type values 1, 2, 3 only (np.random.randint(1,4))
# Dropdown options must match the training distribution
categories = {
    "Soil_Type": {
        "loamy": 1,
        "sandy": 2,
        "clay": 3,
    }
}

# Ranges based on training data
ranges = {
    "Area": (50, 500),
    "Rainfall": (300, 800),
    "Temperature": (20, 35),
    "Fertilizer": (30, 100),
}

# Units for each input field to match dataset and model training
units = {
    "Area": "hectares",
    "Rainfall": "mm",
    "Temperature": "°C",
    "Fertilizer": "kg/ha",
    "Soil_Type": "",
}

# Build a short, professional report after prediction
def build_report(prediction, inputs):
    soil_type_name = next(
        (name for name, code in categories["Soil_Type"].items() if code == inputs.get("Soil_Type")),
        "Unknown"
    )

    if prediction < 3.2:
        yield_label = "Lower-than-average yield"
        recommendation = "Review fertilizer use and irrigation plans to improve yield potential."
    elif prediction > 4.2:
        yield_label = "Higher-than-average yield"
        recommendation = "The conditions appear strong; continue current practices and monitor crop health."
    else:
        yield_label = "Moderate yield"
        recommendation = "Small adjustments in nutrient or water management could further optimize performance."

    report_lines = [
        f"Estimated yield: {prediction:.2f} tons/hectare.",
        f"Input overview: {inputs['Area']} hectares, {inputs['Rainfall']} mm rainfall, {inputs['Temperature']}°C temperature, {inputs['Fertilizer']} kg/ha fertilizer, soil type {soil_type_name}.",
        f"Interpretation: {yield_label} based on the trained distribution.",
        "Model alignment: all inputs were validated against the original training distribution before prediction.",
    ]

    report_text = (
        "Crop Yield Prediction Report\n"
        "================================\n"
        f"Predicted yield: {prediction:.2f} tons/hectare\n"
        f"Area: {inputs['Area']} hectares\n"
        f"Rainfall: {inputs['Rainfall']} mm\n"
        f"Temperature: {inputs['Temperature']}°C\n"
        f"Fertilizer: {inputs['Fertilizer']} kg/ha\n"
        f"Soil type: {soil_type_name}\n"
        f"Assessment: {yield_label}\n"
        f"Recommendation: {recommendation}\n"
        "Notes: Inputs were checked against the trained range of the model.\n"
    )

    return {
        "lines": report_lines,
        "recommendation": recommendation,
        "text": report_text,
    }

def generate_prediction_graph(prediction, inputs):
    """Generate an interactive visualization of the prediction."""
    if not PLOTLY_AVAILABLE:
        return None
    
    try:
        # Create a gauge chart for the yield prediction
        fig = go.Figure(data=[
            go.Indicator(
                mode="gauge+number+delta",
                value=prediction,
                title={'text': "Predicted Yield (tons/hectare)"},
                delta={'reference': 3.5, 'increasing': {'color': "green"}},
                gauge={
                    'axis': {'range': [2.0, 6.0]},
                    'bar': {'color': "#3b82f6"},
                    'steps': [
                        {'range': [2.0, 3.2], 'color': "rgba(239, 68, 68, 0.2)"},
                        {'range': [3.2, 4.2], 'color': "rgba(251, 191, 36, 0.2)"},
                        {'range': [4.2, 6.0], 'color': "rgba(16, 185, 129, 0.2)"},
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 2},
                        'thickness': 0.75,
                        'value': prediction,
                    }
                }
            )
        ])
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=80, b=20),
            font=dict(size=12),
        )
        return fig.to_html(div_id="yield_gauge", include_plotlyjs="cdn")
    except Exception as e:
        return None

def generate_parameters_chart(inputs):
    """Generate a bar chart showing input parameters."""
    if not PLOTLY_AVAILABLE:
        return None
    
    try:
        # Filter numeric inputs for visualization
        numeric_params = {k: v for k, v in inputs.items() if k != 'Soil_Type'}
        param_names = list(numeric_params.keys())
        param_values = list(numeric_params.values())
        
        fig = go.Figure(data=[
            go.Bar(
                x=param_names,
                y=param_values,
                marker_color=['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6'],
                text=param_values,
                textposition='outside',
            )
        ])
        fig.update_layout(
            title="Field Parameters",
            xaxis_title="Parameter",
            yaxis_title="Value",
            height=350,
            margin=dict(l=20, r=20, t=60, b=20),
            showlegend=False,
        )
        return fig.to_html(div_id="params_chart", include_plotlyjs=False)
    except Exception as e:
        return None

def render_form(prediction_text=None, next_action=None, report_lines=None, report_recommendation=None, graph_yield=None, graph_params=None):
    return render_template(
        "index.html",
        columns=columns,
        categories=categories,
        ranges=ranges,
        units=units,
        prediction_text=prediction_text,
        next_action=next_action,
        report_lines=report_lines,
        report_recommendation=report_recommendation,
        graph_yield=graph_yield,
        graph_params=graph_params,
    )

@app.route("/")
def home():
    return render_form()

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Build input row with the correct columns
        input_data = [None] * len(columns)

        for i, col in enumerate(columns):
            value = request.form.get(col)

            # Bug Fix: server-side validation for missing fields
            if value is None or value == "":
                return render_form(
                    prediction_text=f"Error: Missing value for field '{col}'",
                    next_action="Please provide all values within the expected ranges and submit again."
                )

            if col in categories:
                try:
                    int_val = int(value)
                    if int_val not in categories[col].values():
                        return render_form(
                            prediction_text=f"Error: Invalid value for '{col}'. Must be one of {list(categories[col].keys())}",
                            next_action="Select a valid soil type and resubmit."
                        )
                    input_data[i] = int_val
                except ValueError:
                    return render_form(
                        prediction_text=f"Error: '{col}' must be an integer",
                        next_action="Enter a whole number for this field and submit again."
                    )
            else:
                try:
                    float_val = float(value)
                    if float_val < 0:
                        return render_form(
                            prediction_text=f"Error: '{col}' cannot be negative",
                            next_action="Use a non-negative input in the trained range and try again."
                        )
                    if col in ranges and not (ranges[col][0] <= float_val <= ranges[col][1]):
                        return render_form(
                            prediction_text=f"Error: '{col}' must be between {ranges[col][0]} and {ranges[col][1]}",
                            next_action="Adjust the value to the supported training range and submit again."
                        )
                    input_data[i] = float_val
                except ValueError:
                    return render_form(
                        prediction_text=f"Error: '{col}' must be a number",
                        next_action="Enter a valid numeric value and try again."
                    )

        input_df = pd.DataFrame([input_data], columns=columns)
        dtype_map = {
            col: "int64" if col in categories else "float64"
            for col in columns
        }
        input_df = input_df.astype(dtype_map)

        prediction = model.predict(input_df)[0]
        report_data = build_report(prediction, dict(zip(columns, input_data)))
        session["last_report_text"] = report_data["text"]
        
        # Generate graphs
        input_dict = dict(zip(columns, input_data))
        graph_yield = generate_prediction_graph(prediction, input_dict)
        graph_params = generate_parameters_chart(input_dict)

        return render_form(
            prediction_text=f"Predicted Yield: {prediction:.2f} tons/hectare",
            next_action="Review your result, and download the report if needed.",
            report_lines=report_data["lines"],
            report_recommendation=report_data["recommendation"],
            graph_yield=graph_yield,
            graph_params=graph_params,
        )

    except Exception as e:
        return render_form(
            prediction_text=f"Error: {str(e)}",
            next_action="Verify all inputs and try again, or review the allowed ranges."
        )

@app.route('/download-report')
def download_report():
    report_text = session.get("last_report_text")
    if not report_text:
        return render_form(
            prediction_text="Error: No report is available to download.",
            next_action="Submit a new prediction and then use the download button."
        )

    response = make_response(report_text)
    response.headers["Content-Type"] = "text/plain; charset=utf-8"
    response.headers["Content-Disposition"] = "attachment; filename=crop_yield_report.txt"
    return response

if __name__ == "__main__":
    app.run(debug=True)
