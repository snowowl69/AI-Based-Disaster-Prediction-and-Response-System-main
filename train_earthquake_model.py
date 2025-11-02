import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

print('=== Training Earthquake Model from Real Data ===')

# Load and clean data
data = pd.read_csv('earthquake (1).csv')
print(f'Original dataset: {data.shape}')

# Clean critical columns
data = data.dropna(subset=['Latitude', 'Longitude', 'Depth', 'Magnitude'])
print(f'After cleaning: {data.shape}')

# Create binary classification: High risk (Magnitude >= 6.0)
data['Earthquake_Risk'] = (data['Magnitude'] >= 6.0).astype(int)
high_risk_count = data['Earthquake_Risk'].sum()
total_count = len(data)
high_risk_percentage = data['Earthquake_Risk'].mean() * 100
print(f'High risk earthquakes: {high_risk_count}/{total_count} ({high_risk_percentage:.1f}%)')

# Feature engineering
data['Year'] = pd.to_datetime(data['Date'], errors='coerce').dt.year
data['Year'] = data['Year'].fillna(2000).astype(int)

# Create depth categories
depth_bins = [0, 50, 150, 300, 1000]
depth_labels = ['Shallow', 'Intermediate', 'Deep', 'Very_Deep']
data['Depth_Category'] = pd.cut(data['Depth'], bins=depth_bins, labels=depth_labels, include_lowest=True)

# Encode categorical features
le_type = LabelEncoder()
data['Type_encoded'] = le_type.fit_transform(data['Type'])

le_depth = LabelEncoder() 
data['Depth_Category_encoded'] = le_depth.fit_transform(data['Depth_Category'].astype(str))

# Select features
features = ['Latitude', 'Longitude', 'Depth', 'Magnitude', 'Type_encoded', 'Depth_Category_encoded', 'Year']
X = data[features]
y = data['Earthquake_Risk']

print(f'Features: {features}')
print(f'Training data shape: {X.shape}')

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f'Train: {X_train.shape}, Test: {X_test.shape}')

# Train model
print('Training Random Forest model...')
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f'Model Accuracy: {accuracy:.4f}')
print('\nClassification Report:')
print(classification_report(y_test, y_pred))

# Feature importance
importance_df = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print('\nFeature Importance:')
for _, row in importance_df.iterrows():
    print(f'{row["feature"]:25s}: {row["importance"]:.4f}')

# Save the model
print('\nSaving model files...')
joblib.dump(model, 'earthquake_model_real.pkl')
joblib.dump(features, 'earthquake_features_real.pkl')

# Save encoders in a dictionary
encoders = {
    'Type': le_type,
    'Depth_Category': le_depth,
    'depth_bins': depth_bins,
    'depth_labels': depth_labels
}
joblib.dump(encoders, 'earthquake_encoders_real.pkl')

print('Model saved successfully!')
print(f'Real earthquake model trained with {accuracy:.1%} accuracy on {len(data)} records')

# Test prediction
sample_features = [34.0522, -118.2437, 10.2, 6.5, 0, 0, 2020]  # Los Angeles area, magnitude 6.5
sample_pred = model.predict([sample_features])[0]
sample_proba = model.predict_proba([sample_features])[0]
print(f'\nSample prediction for LA (Mag 6.5): Risk={sample_pred}, Probability={sample_proba[1]:.3f}')