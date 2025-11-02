from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
import os

app = Flask(__name__)

# Get the directory where this script is located
current_dir = os.path.dirname(os.path.abspath(__file__))

print("=== Loading Realistic Disaster Prediction Models ===")

# Load realistic models
models = {}
configs = {}

# Load Flood Model
try:
    models['flood'] = joblib.load('flood_model_realistic.pkl')
    models['flood_features'] = joblib.load('flood_features_realistic.pkl')
    models['flood_scaler'] = joblib.load('flood_scaler_realistic.pkl')
    configs['flood'] = joblib.load('flood_config_realistic.pkl')
    print("✅ Realistic Flood Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading flood model: {e}")
    models['flood'] = None

# Load Hurricane Model
try:
    models['hurricane'] = joblib.load('hurricane_model_realistic.pkl')
    models['hurricane_features'] = joblib.load('hurricane_features_realistic.pkl')
    configs['hurricane'] = joblib.load('hurricane_config_realistic.pkl')
    print("✅ Realistic Hurricane Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading hurricane model: {e}")
    models['hurricane'] = None

# Load Earthquake Model
try:
    models['earthquake'] = joblib.load('earthquake_model_realistic.pkl')
    models['earthquake_features'] = joblib.load('earthquake_features_realistic.pkl')
    configs['earthquake'] = joblib.load('earthquake_config_realistic.pkl')
    print("✅ Realistic Earthquake Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading earthquake model: {e}")
    models['earthquake'] = None

print("Model loading complete!\n")

@app.route('/')
def index():
    return render_template("main.html")

@app.route('/flood')
def flood():
    return render_template("flood.html")

@app.route('/flood/predict', methods=['POST'])
def flood_predict():
    if models['flood'] is None:
        return render_template("flood.html", error="Flood model not available")
    
    try:
        # Get form data
        elevation = float(request.form['elevation'])
        distance_to_river = float(request.form['distance_to_river'])
        soil_permeability = float(request.form['soil_permeability'])
        urban_density = float(request.form['urban_density'])
        drainage_system = int(request.form['drainage_system'])
        historical_floods = int(request.form['historical_floods'])
        rainfall_24h = float(request.form['rainfall_24h'])
        river_level = float(request.form['river_level'])
        region = request.form['region']
        season = request.form['season']
        
        # Create feature vector matching training format
        # Calculate interaction features
        rainfall_elevation_ratio = rainfall_24h / (elevation + 1)
        river_distance_factor = river_level / (distance_to_river + 0.1)
        urban_drainage_score = urban_density * (4 - drainage_system)
        
        # Create base features
        features_dict = {
            'Elevation': elevation,
            'Distance_to_River': distance_to_river,
            'Soil_Permeability': soil_permeability,
            'Urban_Density': urban_density,
            'Drainage_System': drainage_system,
            'Historical_Floods': historical_floods,
            'Rainfall_24h': rainfall_24h,
            'River_Level': river_level,
            'Rainfall_Elevation_Ratio': rainfall_elevation_ratio,
            'River_Distance_Factor': river_distance_factor,
            'Urban_Drainage_Score': urban_drainage_score
        }
        
        # Add region dummy variables
        regions = configs['flood']['regions']
        for r in regions:
            features_dict[f'Region_{r}'] = 1 if region == r else 0
        
        # Add season dummy variables
        seasons = configs['flood']['seasons']
        for s in seasons:
            features_dict[f'Season_{s}'] = 1 if season == s else 0
        
        # Create DataFrame with correct feature order
        feature_cols = models['flood_features']
        input_data = pd.DataFrame([features_dict])
        
        # Ensure all features are present
        for col in feature_cols:
            if col not in input_data.columns:
                input_data[col] = 0
        
        # Select and order features
        X = input_data[feature_cols]
        
        # Scale features
        X_scaled = models['flood_scaler'].transform(X)
        
        # Make prediction
        prediction = models['flood'].predict(X_scaled)[0]
        probability = models['flood'].predict_proba(X_scaled)[0]
        confidence = max(probability) * 100
        
        # Determine risk level
        if probability[1] > 0.7:
            risk_level = "High"
        elif probability[1] > 0.4:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return render_template("flood.html", 
                             prediction=prediction, 
                             confidence=confidence,
                             risk_level=risk_level,
                             probability=probability[1] * 100)
    
    except Exception as e:
        return render_template("flood.html", error=f"Prediction error: {str(e)}")

@app.route('/hurricane')
def hurricane():
    return render_template("hurricane.html")

@app.route('/hurricane/predict', methods=['POST'])
def hurricane_predict():
    if models['hurricane'] is None:
        return render_template("hurricane.html", error="Hurricane model not available")
    
    try:
        # Get form data matching the HTML form fields
        lat_numeric = float(request.form['latitude'])
        lon_numeric = float(request.form['longitude'])
        sea_surface_temp = float(request.form['sea_surface_temperature'])
        wind_speed = float(request.form['wind_speed'])
        atmospheric_pressure = float(request.form['atmospheric_pressure'])
        humidity = float(request.form['humidity'])
        wind_direction = float(request.form['wind_direction'])
        ocean_depth = float(request.form['ocean_depth'])
        season = request.form['season']
        previous_storms = int(request.form['previous_storms'])
        
        # Convert season to month (approximate)
        season_month_map = {'Spring': 4, 'Summer': 7, 'Fall': 9, 'Winter': 1}
        month = season_month_map.get(season, 7)
        year = 2024  # Default year
        
        # Use wind_speed as max_wind and atmospheric_pressure as min_pressure
        max_wind = wind_speed
        min_pressure = atmospheric_pressure
        
        # Create wind category
        if max_wind >= 157:
            wind_category = 6
        elif max_wind >= 130:
            wind_category = 5
        elif max_wind >= 111:
            wind_category = 4
        elif max_wind >= 96:
            wind_category = 3
        elif max_wind >= 74:
            wind_category = 2
        elif max_wind >= 39:
            wind_category = 1
        else:
            wind_category = 0
        
        # Create pressure category
        if min_pressure < 920:
            pressure_category = 4
        elif min_pressure < 950:
            pressure_category = 3
        elif min_pressure < 980:
            pressure_category = 2
        elif min_pressure < 1000:
            pressure_category = 1
        else:
            pressure_category = 0
        
        # Geographic and seasonal features
        tropical_zone = 1 if abs(lat_numeric) < 23.5 else 0
        peak_season = 1 if 8 <= month <= 10 else 0
        
        # Status encoding (default to Hurricane for high wind speeds)
        status_encoded = 2 if max_wind >= 74 else 1 if max_wind >= 39 else 0
        
        # Create feature vector
        features = [
            lat_numeric, lon_numeric, wind_category, pressure_category,
            tropical_zone, peak_season, month, year, status_encoded
        ]
        
        # Make prediction
        prediction = models['hurricane'].predict([features])[0]
        probability = models['hurricane'].predict_proba([features])[0]
        confidence = max(probability) * 100
        
        # Determine risk level
        if probability[1] > 0.8:
            risk_level = "Extreme"
        elif probability[1] > 0.6:
            risk_level = "High"
        elif probability[1] > 0.3:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return render_template("hurricane.html", 
                             prediction=prediction, 
                             confidence=confidence,
                             risk_level=risk_level,
                             probability=probability[1] * 100,
                             prediction_probability=probability[1])
    
    except Exception as e:
        return render_template("hurricane.html", error=f"Prediction error: {str(e)}")

@app.route('/earthquake')
def earthquake():
    return render_template("earthquake.html")

@app.route('/earthquake/predict', methods=['POST'])
def earthquake_predict():
    if models['earthquake'] is None:
        return render_template("earthquake.html", error="Earthquake model not available")
    
    try:
        # Get form data
        latitude = float(request.form['latitude'])
        longitude = float(request.form['longitude'])
        depth = float(request.form['depth'])
        magnitude = float(request.form['magnitude'])
        earthquake_type = request.form['earthquake_type']
        depth_category = request.form['depth_category']
        year = int(request.form['year'])
        
        # Create depth category features
        depth_shallow = 1 if depth <= 50 else 0
        depth_intermediate = 1 if 50 < depth <= 150 else 0
        depth_deep = 1 if depth > 150 else 0
        
        # Geographic risk zones
        ring_of_fire = 0
        if ((35 <= latitude <= 45 and 135 <= longitude <= 150) or
            (-40 <= latitude <= -10 and -80 <= longitude <= -70) or
            (32 <= latitude <= 42 and -125 <= longitude <= -115)):
            ring_of_fire = 1
        
        atlantic_ridge = 0
        if (-30 <= longitude <= -10 and abs(latitude) <= 60):
            atlantic_ridge = 1
        
        # Magnitude category
        if magnitude >= 7.0:
            mag_category = 4
        elif magnitude >= 6.5:
            mag_category = 3
        elif magnitude >= 6.0:
            mag_category = 2
        elif magnitude >= 5.5:
            mag_category = 1
        else:
            mag_category = 0
        
        # Type encoding (simplified)
        type_map = {'Earthquake': 0, 'Nuclear Explosion': 1, 'Rock Burst': 2}
        type_encoded = type_map.get(earthquake_type, 0)
        
        # Create feature vector with proper names
        feature_names = [
            'latitude', 'longitude', 'depth', 'depth_shallow', 'depth_intermediate', 
            'depth_deep', 'ring_of_fire', 'atlantic_ridge', 'mag_category', 
            'type_encoded', 'year'
        ]
        
        features = [
            latitude, longitude, depth, depth_shallow, depth_intermediate, depth_deep,
            ring_of_fire, atlantic_ridge, mag_category, type_encoded, year
        ]
        
        # Create DataFrame with feature names
        import pandas as pd
        X = pd.DataFrame([features], columns=feature_names)
        
        # Make prediction
        prediction = models['earthquake'].predict(X)[0]
        probability = models['earthquake'].predict_proba(X)[0]
        confidence = max(probability)
        
        # Debug print
        print(f"Earthquake prediction: {prediction}")
        print(f"Probability: {probability}")
        print(f"Confidence: {confidence}")
        
        # Determine risk level
        if probability[1] > 0.7:
            risk_level = "High"
        elif probability[1] > 0.4:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return render_template("earthquake.html", 
                             prediction=prediction, 
                             confidence=confidence,
                             risk_level=risk_level,
                             probability=probability[1] * 100,
                             prediction_probability=probability[1])
    
    except Exception as e:
        return render_template("earthquake.html", error=f"Prediction error: {str(e)}")

if __name__ == '__main__':
    print("🚀 Starting Realistic Disaster Prediction System...")
    print("📊 Model Accuracies:")
    if 'flood' in configs:
        print(f"   🌊 Flood: {configs['flood']['accuracy']:.1%}")
    if 'hurricane' in configs:
        print(f"   🌀 Hurricane: {configs['hurricane']['accuracy']:.1%}")
    if 'earthquake' in configs:
        print(f"   🌍 Earthquake: {configs['earthquake']['accuracy']:.1%}")
    print("\n🌐 Access at: http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0')