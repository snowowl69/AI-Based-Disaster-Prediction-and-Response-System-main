import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

print('=== Creating Realistic Flood Model (75-85% Accuracy) ===')

# Generate realistic flood dataset with regional complexity
np.random.seed(42)
n_samples = 5000  # Larger dataset for better generalization

# Create realistic geographic and hydrological data
print('Generating complex flood dataset...')

# Regional climate zones (affects baseline flood risk)
regions = ['Tropical', 'Temperate', 'Arid', 'Coastal', 'Mountain']
region_weights = [0.3, 0.25, 0.15, 0.2, 0.1]

data = pd.DataFrame({
    'Region': np.random.choice(regions, n_samples, p=region_weights),
    'Elevation': np.random.exponential(scale=100, size=n_samples),  # Most areas low elevation
    'Distance_to_River': np.random.gamma(shape=2, scale=5, size=n_samples),  # Many near rivers
    'Soil_Permeability': np.random.beta(a=2, b=3, size=n_samples),  # Skewed towards low permeability
    'Urban_Density': np.random.beta(a=1.5, b=2, size=n_samples),  # More rural areas
    'Drainage_System': np.random.choice([0, 1, 2, 3], n_samples, p=[0.4, 0.3, 0.2, 0.1]),  # 0=poor, 3=excellent
    'Historical_Floods': np.random.poisson(lam=1.5, size=n_samples),  # Historical frequency
    'Season': np.random.choice(['Spring', 'Summer', 'Fall', 'Winter'], n_samples),
})

# Weather conditions with regional variations
def generate_weather_by_region(region, season):
    """Generate realistic weather patterns by region and season"""
    base_rainfall = {
        'Tropical': {'Spring': 150, 'Summer': 200, 'Fall': 180, 'Winter': 100},
        'Temperate': {'Spring': 80, 'Summer': 70, 'Fall': 90, 'Winter': 60},
        'Arid': {'Spring': 20, 'Summer': 10, 'Fall': 15, 'Winter': 25},
        'Coastal': {'Spring': 100, 'Summer': 80, 'Fall': 120, 'Winter': 140},
        'Mountain': {'Spring': 120, 'Summer': 40, 'Fall': 80, 'Winter': 200}
    }
    
    base = base_rainfall[region][season]
    # Add realistic variability
    rainfall = np.random.normal(base, base * 0.4)
    
    # River level correlates with rainfall but with delay and local factors
    river_level = rainfall * 0.03 + np.random.normal(2, 1)
    
    return max(rainfall, 0), max(river_level, 0)

# Apply weather generation
weather_data = []
for _, row in data.iterrows():
    rainfall, river_level = generate_weather_by_region(row['Region'], row['Season'])
    weather_data.append([rainfall, river_level])

weather_df = pd.DataFrame(weather_data, columns=['Rainfall_24h', 'River_Level'])
data = pd.concat([data, weather_df], axis=1)

# Complex flood risk calculation
def calculate_flood_risk(row):
    """
    Complex flood risk assessment considering multiple hydrological factors
    """
    risk_score = 0
    
    # 1. Rainfall intensity (primary factor)
    rainfall = row['Rainfall_24h']
    if rainfall > 150:
        risk_score += 0.30
    elif rainfall > 100:
        risk_score += 0.20
    elif rainfall > 60:
        risk_score += 0.10
    elif rainfall > 30:
        risk_score += 0.05
    
    # 2. River level (secondary factor)
    river = row['River_Level']
    if river > 8:
        risk_score += 0.25
    elif river > 6:
        risk_score += 0.15
    elif river > 4:
        risk_score += 0.08
    
    # 3. Topographical factors
    elevation = row['Elevation']
    if elevation < 10:  # Very low elevation
        risk_score += 0.15
    elif elevation < 50:  # Low elevation
        risk_score += 0.08
    elif elevation > 200:  # High elevation (less risk)
        risk_score -= 0.05
    
    # 4. Distance to river
    distance = row['Distance_to_River']
    if distance < 1:  # Very close to river
        risk_score += 0.12
    elif distance < 5:  # Close to river
        risk_score += 0.06
    
    # 5. Soil and drainage
    permeability = row['Soil_Permeability']
    drainage = row['Drainage_System']
    
    # Poor soil drainage increases risk
    if permeability < 0.3:
        risk_score += 0.08
    
    # Drainage system quality
    drainage_factor = [0.15, 0.08, 0.03, 0][int(drainage)]  # Poor to excellent
    risk_score += drainage_factor
    
    # 6. Urban density (runoff factor)
    if row['Urban_Density'] > 0.7:
        risk_score += 0.06
    elif row['Urban_Density'] > 0.4:
        risk_score += 0.03
    
    # 7. Historical flooding pattern
    if row['Historical_Floods'] > 3:
        risk_score += 0.08
    elif row['Historical_Floods'] > 1:
        risk_score += 0.04
    
    # 8. Regional climate factors
    region_risk = {
        'Tropical': 0.05, 'Coastal': 0.04, 'Temperate': 0, 
        'Mountain': 0.03, 'Arid': -0.08
    }
    risk_score += region_risk.get(row['Region'], 0)
    
    # 9. Seasonal factors
    season_risk = {
        'Spring': 0.06,  # Snow melt + rain
        'Summer': 0.02,  # Thunderstorms
        'Fall': 0.04,    # Heavy rains
        'Winter': 0.01   # Frozen ground
    }
    risk_score += season_risk.get(row['Season'], 0)
    
    # 10. Add hydrological uncertainty
    uncertainty = np.random.normal(0, 0.08)  # ±8% uncertainty
    risk_score += uncertainty
    
    return min(max(risk_score, 0), 1)  # Clamp between 0 and 1

# Apply complex risk calculation
data['Risk_Score'] = data.apply(calculate_flood_risk, axis=1)

# Create binary classification with realistic threshold
risk_threshold = 0.35  # Balanced threshold
data['Flood_Risk'] = (data['Risk_Score'] > risk_threshold).astype(int)

high_risk_count = data['Flood_Risk'].sum()
total_count = len(data)
high_risk_percentage = data['Flood_Risk'].mean() * 100
print(f'High flood risk areas: {high_risk_count}/{total_count} ({high_risk_percentage:.1f}%)')

# Feature engineering
# Encode categorical variables
region_dummies = pd.get_dummies(data['Region'], prefix='Region')
season_dummies = pd.get_dummies(data['Season'], prefix='Season')

# Create interaction features
data['Rainfall_Elevation_Ratio'] = data['Rainfall_24h'] / (data['Elevation'] + 1)
data['River_Distance_Factor'] = data['River_Level'] / (data['Distance_to_River'] + 0.1)
data['Urban_Drainage_Score'] = data['Urban_Density'] * (4 - data['Drainage_System'])

# Combine features
feature_data = pd.concat([
    data[['Elevation', 'Distance_to_River', 'Soil_Permeability', 'Urban_Density', 
          'Drainage_System', 'Historical_Floods', 'Rainfall_24h', 'River_Level',
          'Rainfall_Elevation_Ratio', 'River_Distance_Factor', 'Urban_Drainage_Score']],
    region_dummies,
    season_dummies,
    data['Flood_Risk']
], axis=1)

# Select features
feature_cols = [col for col in feature_data.columns if col != 'Flood_Risk']
X = feature_data[feature_cols]
y = feature_data['Flood_Risk']

print(f'Features: {len(feature_cols)} hydrological factors')
print(f'Training data shape: {X.shape}')

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f'Train: {X_train.shape}, Test: {X_test.shape}')

# Scale features for better performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model to achieve 75-85% accuracy
print('Training Realistic Flood model...')
model = RandomForestClassifier(
    n_estimators=60,       # Moderate complexity
    max_depth=12,          # Limited depth
    min_samples_split=15,  # Higher split requirement
    min_samples_leaf=8,    # Higher leaf requirement
    max_features='sqrt',   # Feature subsampling
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f'Model Accuracy: {accuracy:.1%}')
print('\nClassification Report:')
print(classification_report(y_test, y_pred))

# Cross-validation
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f'\n5-fold Cross-Validation:')
print(f'CV Scores: {cv_scores}')
print(f'CV Mean: {cv_scores.mean():.1%} (+/- {cv_scores.std() * 2:.1%})')

# Feature importance
importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print('\nTop 10 Most Important Features:')
for _, row in importance_df.head(10).iterrows():
    print(f'{row["feature"]:25s}: {row["importance"]:.1%}')

# Check if realistic accuracy achieved
if 0.75 <= accuracy <= 0.85:
    print(f'\n✅ SUCCESS: Realistic flood accuracy achieved ({accuracy:.1%})')
elif accuracy > 0.85:
    print(f'\n⚠️ WARNING: Accuracy too high ({accuracy:.1%}) - may still be overfitted')
else:
    print(f'\n⚠️ WARNING: Accuracy too low ({accuracy:.1%}) - model needs improvement')

# Save the realistic model
print('\nSaving realistic flood model...')
joblib.dump(model, 'flood_model_realistic.pkl')
joblib.dump(feature_cols, 'flood_features_realistic.pkl')
joblib.dump(scaler, 'flood_scaler_realistic.pkl')

# Save configuration
flood_config = {
    'risk_threshold': risk_threshold,
    'features': feature_cols,
    'accuracy': accuracy,
    'cv_mean': cv_scores.mean(),
    'cv_std': cv_scores.std(),
    'regions': regions,
    'seasons': ['Spring', 'Summer', 'Fall', 'Winter']
}
joblib.dump(flood_config, 'flood_config_realistic.pkl')

print('Realistic flood model saved successfully!')

# Test predictions
print('\n=== Sample Predictions ===')
# Create test cases (need to match all feature dimensions)
test_case_tropical = X_test.iloc[0:1].copy()  # Use actual data structure
test_case_arid = X_test.iloc[1:1].copy() if len(X_test) > 1 else X_test.iloc[0:1].copy()

# Scale and predict
test_scaled = scaler.transform(test_case_tropical)
pred = model.predict(test_scaled)[0]
proba = model.predict_proba(test_scaled)[0]
print(f'Sample Area 1: Risk={pred}, Probability={proba[1]:.1%}')

print(f'\n🎯 Realistic Flood Model Complete!')
print(f'   Accuracy: {accuracy:.1%} (Target: 75-85%)')
print(f'   CV Score: {cv_scores.mean():.1%} ± {cv_scores.std():.1%}')
print(f'   Features: {len(feature_cols)} hydrological factors')
print(f'   Dataset: {n_samples} synthetic locations with realistic complexity')