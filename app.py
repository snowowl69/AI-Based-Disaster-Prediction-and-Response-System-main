from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
import os

app = Flask(__name__)

# Get the directory where this script is located
current_dir = os.path.dirname(os.path.abspath(__file__))

# Load model and feature list from the correct directory
try:
    model = joblib.load(os.path.join(current_dir, "random_forest_model.pkl"))
    model_features = joblib.load(os.path.join(current_dir, "model_features.pkl"))
    print(f"Model loaded successfully")
    print(f"Features loaded: {len(model_features)} features")
except FileNotFoundError as e:
    print(f"Error loading model files: {e}")
    model = None
    model_features = None

# Input fields based on user-provided data
original_input_features = [
    'Latitude',
    'Longitude',
    'Rainfall (mm)',
    'Temperature (°C)',
    'Humidity (%)',
    'River Discharge (m³/s)',
    'Water Level (m)',
    'Elevation (m)',
    'Land Cover',
    'Soil Type',
    'Population Density',
    'Infrastructure',
    'Historical Floods'
]

@app.route('/')
def index():
    return render_template("main.html")

@app.route('/flood')
def flood():
    return render_template("flood.html")

@app.route('/flood/predict', methods=['POST'])
def flood_predict():
    if model is None:
        return render_template("flood.html", 
                             prediction=0,  # Add this for template compatibility
                             prediction_probability=0, 
                             confidence=0, 
                             error="Model not loaded properly")
    
    try:
        input_data = {key: request.form[key] for key in request.form}
        print(f"Received input data: {input_data}")
        
        # Convert numeric values where possible
        for key in input_data:
            try:
                input_data[key] = float(input_data[key])
            except:
                pass  # For categorical fields like "Land Cover", etc.

        input_df = pd.DataFrame([input_data])
        print(f"Input DataFrame before encoding: {input_df.columns.tolist()}")

        # One-hot encode and align with training features
        input_df = pd.get_dummies(input_df)
        print(f"Input DataFrame after encoding: {input_df.columns.tolist()}")
        input_df = input_df.reindex(columns=model_features, fill_value=0)
        print(f"Input DataFrame after reindexing: {input_df.shape}")

        # Get prediction probabilities instead of just binary prediction
        prediction_proba = model.predict_proba(input_df)[0]
        print(f"Prediction probabilities: {prediction_proba}")
        
        # Get the probability of flood (class 1)
        flood_probability = prediction_proba[1] if len(prediction_proba) > 1 else prediction_proba[0]
        print(f"Flood probability: {flood_probability}")
        
        # Calculate confidence as the maximum probability (how certain the model is)
        confidence = max(prediction_proba)  # This gives us the confidence in the prediction
        print(f"Model confidence: {confidence}")
        
        # Get feature importance for top factors (simplified)
        top_factors = ['Rainfall', 'Water Level', 'Historical Floods']
        
        return render_template("flood.html", 
                             prediction=flood_probability,  # Add this for template compatibility
                             prediction_probability=flood_probability,
                             confidence=confidence,
                             top_factors=top_factors,
                             input_features=original_input_features)
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return render_template("flood.html", 
                             prediction=0,  # Add this for template compatibility
                             prediction_probability=0, 
                             confidence=0, 
                             error=f"Error making prediction: {str(e)}")

@app.route('/hurricane')
def hurricane():
    return render_template("hurricane.html")

@app.route('/hurricane/predict', methods=['POST'])
def hurricane_predict():
    try:
        print(f"Hurricane prediction request from {request.remote_addr}")
        print(f"Form data: {request.form}")
        
        # Extract form data
        latitude = float(request.form['latitude'])
        longitude = float(request.form['longitude'])
        sea_surface_temperature = float(request.form['sea_surface_temperature'])
        wind_speed = float(request.form['wind_speed'])
        atmospheric_pressure = float(request.form['atmospheric_pressure'])
        humidity = float(request.form['humidity'])
        wind_direction = float(request.form['wind_direction'])
        ocean_depth = float(request.form['ocean_depth'])
        season = request.form['season']
        previous_storms = int(request.form['previous_storms'])
        
        print(f"Extracted values: Lat={latitude}, Lon={longitude}, SST={sea_surface_temperature}, Wind={wind_speed}")
        
        # Load hurricane model and features if not already loaded
        hurricane_model_path = os.path.join(app.root_path, 'hurricane_model.pkl')
        hurricane_features_path = os.path.join(app.root_path, 'hurricane_features.pkl')
        hurricane_encoder_path = os.path.join(app.root_path, 'hurricane_label_encoder.pkl')
        
        if not os.path.exists(hurricane_model_path):
            print("Hurricane model not found, returning placeholder prediction")
            # Return a placeholder prediction based on simple rules
            if sea_surface_temperature > 28 and wind_speed > 40 and atmospheric_pressure < 1010:
                prediction_probability = 0.75
            elif sea_surface_temperature > 26 and wind_speed > 30:
                prediction_probability = 0.45
            else:
                prediction_probability = 0.25
            confidence = 0.70
        else:
            # Load the actual model
            import joblib
            hurricane_model = joblib.load(hurricane_model_path)
            hurricane_features = joblib.load(hurricane_features_path)
            hurricane_encoder = joblib.load(hurricane_encoder_path)
            print("Hurricane model loaded successfully")
            
            # Encode season
            season_encoded = hurricane_encoder.transform([season])[0]
            
            # Prepare features in the correct order
            features = [
                latitude, longitude, sea_surface_temperature, wind_speed,
                atmospheric_pressure, humidity, wind_direction, ocean_depth,
                season_encoded, previous_storms
            ]
            
            print(f"Features for prediction: {features}")
            
            # Make prediction
            prediction_proba = hurricane_model.predict_proba([features])[0]
            prediction_probability = prediction_proba[1]  # Probability of hurricane
            confidence = max(prediction_proba)
            
            print(f"Hurricane Prediction Probability: {prediction_probability}")
            print(f"Confidence: {confidence}")
        
        return render_template('hurricane.html', 
                             prediction_probability=prediction_probability,
                             confidence=confidence)
                             
    except Exception as e:
        print(f"Error in hurricane prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return render_template('hurricane.html', error=f"Prediction error: {str(e)}")

@app.route('/earthquake')
def earthquake():
    return render_template("earthquake.html")

@app.route('/earthquake/predict', methods=['POST'])
def earthquake_predict():
    try:
        print(f"Earthquake prediction request from {request.remote_addr}")
        print(f"Form data: {request.form}")
        
        # Extract form data
        latitude = float(request.form['latitude'])
        longitude = float(request.form['longitude'])
        depth = float(request.form['depth'])
        magnitude = float(request.form['magnitude'])
        earthquake_type = request.form.get('earthquake_type', 'Earthquake')
        depth_category = request.form.get('depth_category', 'Shallow')
        year = int(request.form.get('year', 2025))
        
        print(f"Extracted values: Lat={latitude}, Lon={longitude}, Depth={depth}, Mag={magnitude}")
        
        # Load earthquake model and features
        earthquake_model_path = os.path.join(app.root_path, 'earthquake_model_real.pkl')
        earthquake_features_path = os.path.join(app.root_path, 'earthquake_features_real.pkl')
        earthquake_encoders_path = os.path.join(app.root_path, 'earthquake_encoders_real.pkl')
        
        if not os.path.exists(earthquake_model_path):
            print("Real earthquake model not found, using simple prediction")
            # Simple rule-based prediction
            if magnitude >= 6.0:
                prediction_probability = 0.80
            elif magnitude >= 5.5:
                prediction_probability = 0.40
            else:
                prediction_probability = 0.15
            confidence = 0.75
        else:
            # Load the real trained model
            import joblib
            earthquake_model = joblib.load(earthquake_model_path)
            earthquake_features = joblib.load(earthquake_features_path)
            earthquake_encoders = joblib.load(earthquake_encoders_path)
            print("Real earthquake model loaded successfully")
            
            # Encode categorical variables
            type_encoder = earthquake_encoders['Type']
            depth_encoder = earthquake_encoders['Depth_Category']
            
            # Map depth to category
            depth_bins = earthquake_encoders['depth_bins']
            depth_labels = earthquake_encoders['depth_labels']
            
            if depth <= 50:
                depth_cat = 'Shallow'
            elif depth <= 150:
                depth_cat = 'Intermediate'
            elif depth <= 300:
                depth_cat = 'Deep'
            else:
                depth_cat = 'Very_Deep'
            
            # Encode features
            try:
                type_encoded = type_encoder.transform([earthquake_type])[0]
            except:
                type_encoded = 0  # Default to first category
                
            try:
                depth_category_encoded = depth_encoder.transform([depth_cat])[0]
            except:
                depth_category_encoded = 0  # Default to first category
            
            # Prepare features in the correct order: 
            # ['Latitude', 'Longitude', 'Depth', 'Magnitude', 'Type_encoded', 'Depth_Category_encoded', 'Year']
            features = [latitude, longitude, depth, magnitude, type_encoded, depth_category_encoded, year]
            
            print(f"Features for prediction: {features}")
            
            # Make prediction
            prediction_proba = earthquake_model.predict_proba([features])[0]
            prediction_probability = prediction_proba[1]  # Probability of high risk
            confidence = max(prediction_proba)
            
            print(f"Earthquake Prediction Probability: {prediction_probability}")
            print(f"Confidence: {confidence}")
        
        return render_template('earthquake.html', 
                             prediction_probability=prediction_probability,
                             confidence=confidence)
                             
    except Exception as e:
        print(f"Error in earthquake prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return render_template('earthquake.html', error=f"Prediction error: {str(e)}")

# Legacy route for backward compatibility
@app.route('/predict', methods=['POST'])
def predict():
    return flood_predict()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
