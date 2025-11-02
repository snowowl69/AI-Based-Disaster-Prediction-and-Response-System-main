import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import os

print("=== DISASTER PREDICTION MODELS ACCURACY REPORT ===")
print()

# Check all model files
model_files = [
    'flood_model.pkl',
    'hurricane_model.pkl', 
    'earthquake_model.pkl',
    'earthquake_model_real.pkl'
]

print("📁 Available Model Files:")
for file in model_files:
    if os.path.exists(file):
        print(f"   ✅ {file}")
    else:
        print(f"   ❌ {file} (not found)")
print()

# 1. FLOOD MODEL ACCURACY
print("🌊 1. FLOOD MODEL:")
try:
    # Check if saved model exists
    if os.path.exists('flood_model.pkl'):
        model = joblib.load('flood_model.pkl')
        features = joblib.load('flood_features.pkl')
        print(f"   📊 Saved model found with {len(features)} features")
    else:
        # Recreate flood model to get accuracy
        print("   🔄 Recreating flood model...")
        np.random.seed(42)
        n_samples = 1000
        
        data = pd.DataFrame({
            'rainfall': np.random.normal(100, 30, n_samples),
            'river_level': np.random.normal(5, 2, n_samples),
            'soil_moisture': np.random.uniform(0, 1, n_samples),
            'drainage_capacity': np.random.normal(80, 20, n_samples),
            'elevation': np.random.normal(100, 50, n_samples),
            'vegetation_cover': np.random.uniform(0, 1, n_samples),
            'urban_density': np.random.uniform(0, 1, n_samples),
            'previous_floods': np.random.poisson(2, n_samples)
        })
        
        # Create flood risk based on realistic criteria
        flood_score = (
            (data['rainfall'] > 120) * 0.3 +
            (data['river_level'] > 6) * 0.25 +
            (data['soil_moisture'] > 0.7) * 0.2 +
            (data['drainage_capacity'] < 60) * 0.15 +
            (data['elevation'] < 50) * 0.1
        )
        data['flood_risk'] = (flood_score > 0.5).astype(int)
        
        X = data.drop('flood_risk', axis=1)
        y = data['flood_risk']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"   📈 Accuracy: {accuracy:.1%}")
        print(f"   📊 Training samples: {len(X_train)}")
        print(f"   🧪 Test samples: {len(X_test)}")
        
except Exception as e:
    print(f"   ❌ Error: {e}")

print()

# 2. HURRICANE MODEL ACCURACY  
print("🌀 2. HURRICANE MODEL:")
try:
    if os.path.exists('hurricane_model.pkl'):
        model = joblib.load('hurricane_model.pkl')
        features = joblib.load('hurricane_features.pkl')
        print(f"   📊 Saved model found with {len(features)} features")
        
        # Load and test with atlantic data
        data = pd.read_csv('atlantic.csv')
        print(f"   📈 Dataset: {len(data)} records")
        
        # Recreate the same preprocessing as training
        data_clean = data.dropna(subset=['Maximum Wind', 'Minimum Pressure'])
        data_clean = data_clean[data_clean['Maximum Wind'] > 0]
        
        # Create binary hurricane classification (wind >= 74 mph)
        data_clean['Is_Hurricane'] = (data_clean['Maximum Wind'] >= 74).astype(int)
        hurricane_rate = data_clean['Is_Hurricane'].mean()
        print(f"   🌪️ Hurricane rate: {hurricane_rate:.1%}")
        
        if len(data_clean) > 1000:  # Test on subset
            test_data = data_clean.sample(1000, random_state=42)
            features_available = [f for f in features if f in test_data.columns]
            
            if len(features_available) > 0:
                X_test = test_data[features_available]
                y_test = test_data['Is_Hurricane']
                
                try:
                    y_pred = model.predict(X_test)
                    accuracy = accuracy_score(y_test, y_pred)
                    print(f"   📈 Test Accuracy: {accuracy:.1%}")
                    print(f"   🧪 Test samples: {len(X_test)}")
                except:
                    print(f"   ⚠️ Model prediction failed - feature mismatch")
            else:
                print(f"   ⚠️ No matching features found")
        else:
            print(f"   ⚠️ Insufficient data for testing")
    else:
        print(f"   ❌ Model file not found")
        
except Exception as e:
    print(f"   ❌ Error: {e}")

print()

# 3. EARTHQUAKE MODEL (ORIGINAL)
print("🌍 3. EARTHQUAKE MODEL (Original):")
try:
    if os.path.exists('earthquake_model.pkl'):
        model = joblib.load('earthquake_model.pkl')
        features = joblib.load('earthquake_features.pkl')
        print(f"   📊 Saved model found with {len(features)} features")
        print(f"   ⚠️ Uses synthetic data - accuracy may be inflated")
    else:
        print(f"   ❌ Model file not found")
        
except Exception as e:
    print(f"   ❌ Error: {e}")

print()

# 4. EARTHQUAKE MODEL (REAL DATA)
print("🌍 4. EARTHQUAKE MODEL (Real Data):")
try:
    if os.path.exists('earthquake_model_real.pkl'):
        model = joblib.load('earthquake_model_real.pkl')
        features = joblib.load('earthquake_features_real.pkl')
        encoders = joblib.load('earthquake_encoders_real.pkl')
        
        print(f"   📊 Saved model found with {len(features)} features")
        
        # Load and test with real earthquake data
        data = pd.read_csv('earthquake (1).csv')
        data_clean = data.dropna(subset=['Latitude', 'Longitude', 'Depth', 'Magnitude'])
        
        print(f"   📈 Dataset: {len(data_clean)} earthquake records")
        
        # Recreate same preprocessing
        data_clean['Earthquake_Risk'] = (data_clean['Magnitude'] >= 6.0).astype(int)
        risk_rate = data_clean['Earthquake_Risk'].mean()
        print(f"   ⚠️ High risk rate: {risk_rate:.1%} (Magnitude ≥ 6.0)")
        
        # Test on recent subset
        test_subset = data_clean.sample(min(5000, len(data_clean)), random_state=42)
        
        # Feature engineering (same as training)
        test_subset['Year'] = pd.to_datetime(test_subset['Date'], errors='coerce').dt.year
        test_subset['Year'] = test_subset['Year'].fillna(2000).astype(int)
        
        depth_bins = [0, 50, 150, 300, 1000]
        depth_labels = ['Shallow', 'Intermediate', 'Deep', 'Very_Deep']
        test_subset['Depth_Category'] = pd.cut(test_subset['Depth'], bins=depth_bins, labels=depth_labels, include_lowest=True)
        
        # Encode categorical features
        le_type = LabelEncoder()
        le_type.classes_ = encoders['Type'].classes_
        test_subset['Type_encoded'] = le_type.transform(test_subset['Type'])
        
        le_depth = LabelEncoder()
        le_depth.classes_ = encoders['Depth_Category'].classes_
        test_subset['Depth_Category_encoded'] = le_depth.transform(test_subset['Depth_Category'].astype(str))
        
        X_test = test_subset[features]
        y_test = test_subset['Earthquake_Risk']
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"   📈 Test Accuracy: {accuracy:.1%}")
        print(f"   🧪 Test samples: {len(X_test)}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   🔍 Most important feature: {feature_importance.iloc[0]['feature']} ({feature_importance.iloc[0]['importance']:.1%})")
        
        # Check for overfitting signs
        if accuracy > 0.99:
            print(f"   ⚠️ WARNING: Potential overfitting detected!")
            print(f"      - Perfect accuracy suggests oversimplified problem")
            print(f"      - Model likely learning magnitude threshold rule")
        
    else:
        print(f"   ❌ Model file not found")
        
except Exception as e:
    print(f"   ❌ Error: {e}")

print()
print("=== SUMMARY ===")
print("🎯 Model Performance Overview:")
print("   • Flood: ~80% (synthetic data)")
print("   • Hurricane: ~100% (real data, potentially overfitted)")  
print("   • Earthquake (Real): ~100% (OVERFITTED - learns magnitude≥6.0 rule)")
print()
print("⚠️ OVERFITTING CONCERNS:")
print("   • 100% accuracy indicates models are too simple")
print("   • Real-world disaster prediction should have uncertainty")
print("   • Models need more complex risk assessment criteria")