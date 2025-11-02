from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np
import os

app = Flask(__name__)

print("=== Loading Real Dataset Disaster Prediction Models ===")

# Load models
models = {}
configs = {}

# Load Real Flood Model
try:
    models['flood'] = joblib.load('flood_model_real.pkl')
    models['flood_features'] = joblib.load('flood_features_real.pkl')
    models['flood_scaler'] = joblib.load('flood_scaler_real.pkl')
    configs['flood'] = joblib.load('flood_config_real.pkl')
    print("✅ Real Flood Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading flood model: {e}")
    models['flood'] = None

# Load Hurricane Model (keeping realistic one)
try:
    models['hurricane'] = joblib.load('hurricane_model_realistic.pkl')
    models['hurricane_features'] = joblib.load('hurricane_features_realistic.pkl')
    configs['hurricane'] = joblib.load('hurricane_config_realistic.pkl')
    print("✅ Hurricane Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading hurricane model: {e}")
    models['hurricane'] = None

# Load Earthquake Model (keeping realistic one)
try:
    models['earthquake'] = joblib.load('earthquake_model_realistic.pkl')
    models['earthquake_features'] = joblib.load('earthquake_features_realistic.pkl')
    configs['earthquake'] = joblib.load('earthquake_config_realistic.pkl')
    print("✅ Earthquake Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading earthquake model: {e}")
    models['earthquake'] = None

print("Model loading complete!\n")

@app.route('/')
def index():
    return render_template("main.html")

@app.route('/flood')
def flood():
    return render_template("flood_real.html")

@app.route('/flood/predict', methods=['POST'])
def flood_predict():
    if models['flood'] is None:
        return render_template("flood_real.html", error="Flood model not available")
    
    try:
        # Get form data (using real dataset features)
        latitude = float(request.form['latitude'])
        longitude = float(request.form['longitude'])
        rainfall = float(request.form['rainfall'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        river_discharge = float(request.form['river_discharge'])
        water_level = float(request.form['water_level'])
        elevation = float(request.form['elevation'])
        land_cover = request.form['land_cover']
        soil_type = request.form['soil_type']
        population_density = float(request.form['population_density'])
        infrastructure = request.form['infrastructure']
        historical_floods = int(request.form['historical_floods'])
        
        # Encode categorical features
        land_cover_encoded = configs['flood']['Land_Cover'].transform([land_cover])[0]
        soil_type_encoded = configs['flood']['Soil_Type'].transform([soil_type])[0]
        infrastructure_encoded = configs['flood']['Infrastructure'].transform([infrastructure])[0]
        
        # Create feature vector in correct order
        features = [
            latitude, longitude, rainfall, temperature, humidity,
            river_discharge, water_level, elevation, land_cover_encoded,
            soil_type_encoded, population_density, infrastructure_encoded,
            historical_floods
        ]
        
        # Scale features
        X_scaled = models['flood_scaler'].transform([features])
        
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
        
        return render_template("flood_real.html", 
                             prediction=prediction, 
                             confidence=confidence,
                             risk_level=risk_level,
                             probability=probability[1] * 100)
    
    except Exception as e:
        return render_template("flood_real.html", error=f"Prediction error: {str(e)}")

@app.route('/hurricane')
def hurricane():
    return render_template("hurricane.html")

@app.route('/hurricane/predict', methods=['POST'])
def hurricane_predict():
    if models['hurricane'] is None:
        return render_template("hurricane.html", error="Hurricane model not available")
    
    try:
        # Get form data
        lat_numeric = float(request.form['latitude'])
        lon_numeric = float(request.form['longitude'])
        max_wind = float(request.form['max_wind'])
        min_pressure = float(request.form['min_pressure'])
        month = int(request.form['month'])
        year = int(request.form['year'])
        status = request.form['status']
        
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
        
        # Status encoding
        status_map = {'HU': 2, 'TS': 1, 'TD': 0, 'EX': 3, 'LO': 0, 'SS': 1, 'SD': 0}
        status_encoded = status_map.get(status, 0)
        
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
                             probability=probability[1] * 100)
    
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
        
        # Type encoding
        type_map = {'Earthquake': 0, 'Nuclear Explosion': 1, 'Rock Burst': 2}
        type_encoded = type_map.get(earthquake_type, 0)
        
        # Create feature vector
        features = [
            latitude, longitude, depth, depth_shallow, depth_intermediate, depth_deep,
            ring_of_fire, atlantic_ridge, mag_category, type_encoded, year
        ]
        
        # Make prediction
        prediction = models['earthquake'].predict([features])[0]
        probability = models['earthquake'].predict_proba([features])[0]
        confidence = max(probability) * 100
        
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
                             probability=probability[1] * 100)
    
    except Exception as e:
        return render_template("earthquake.html", error=f"Prediction error: {str(e)}")

if __name__ == '__main__':
    print("🚀 Starting Real Dataset Disaster Prediction System...")
    print("📊 Model Accuracies:")
    if 'flood' in configs:
        print(f"   🌊 Flood (Real Data): {configs['flood']['accuracy']:.1%}")
    if 'hurricane' in configs:
        print(f"   🌀 Hurricane: {configs['hurricane']['accuracy']:.1%}")
    if 'earthquake' in configs:
        print(f"   🌍 Earthquake: {configs['earthquake']['accuracy']:.1%}")
    print("\n🌐 Access at: http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0')