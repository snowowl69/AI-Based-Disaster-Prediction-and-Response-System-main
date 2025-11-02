import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt

print('=== Analyzing Model for Overfitting ===')

# Load and prepare data (same as training script)
data = pd.read_csv('earthquake (1).csv')
data = data.dropna(subset=['Latitude', 'Longitude', 'Depth', 'Magnitude'])

# Create binary classification
data['Earthquake_Risk'] = (data['Magnitude'] >= 6.0).astype(int)
print(f'Class distribution:')
print(data['Earthquake_Risk'].value_counts())
print(f'Class balance: {data["Earthquake_Risk"].value_counts(normalize=True)}')

# Feature engineering
data['Year'] = pd.to_datetime(data['Date'], errors='coerce').dt.year
data['Year'] = data['Year'].fillna(2000).astype(int)

depth_bins = [0, 50, 150, 300, 1000]
depth_labels = ['Shallow', 'Intermediate', 'Deep', 'Very_Deep']
data['Depth_Category'] = pd.cut(data['Depth'], bins=depth_bins, labels=depth_labels, include_lowest=True)

le_type = LabelEncoder()
data['Type_encoded'] = le_type.fit_transform(data['Type'])

le_depth = LabelEncoder() 
data['Depth_Category_encoded'] = le_depth.fit_transform(data['Depth_Category'].astype(str))

features = ['Latitude', 'Longitude', 'Depth', 'Magnitude', 'Type_encoded', 'Depth_Category_encoded', 'Year']
X = data[features]
y = data['Earthquake_Risk']

print(f'\nDataset analysis:')
print(f'Total samples: {len(X)}')
print(f'Features: {len(features)}')
print(f'Magnitude range: {data["Magnitude"].min():.1f} - {data["Magnitude"].max():.1f}')

# Check if the problem is too easy (linearly separable)
print(f'\nAnalyzing class separation by magnitude:')
high_risk = data[data['Earthquake_Risk'] == 1]['Magnitude']
low_risk = data[data['Earthquake_Risk'] == 0]['Magnitude']
print(f'High risk magnitude range: {high_risk.min():.1f} - {high_risk.max():.1f}')
print(f'Low risk magnitude range: {low_risk.min():.1f} - {low_risk.max():.1f}')

# Check overlap
overlap = len(data[(data['Magnitude'] >= 6.0) & (data['Earthquake_Risk'] == 0)]) + \
          len(data[(data['Magnitude'] < 6.0) & (data['Earthquake_Risk'] == 1)])
print(f'Overlapping cases (should be 0 with our threshold): {overlap}')

# Train-test split for detailed analysis
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Test different model complexities
max_depths = [3, 5, 10, 15, 20, None]
train_scores = []
test_scores = []

print(f'\nTesting different model complexities:')
for depth in max_depths:
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=depth,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    train_scores.append(train_score)
    test_scores.append(test_score)
    
    print(f'Max depth {depth}: Train={train_score:.4f}, Test={test_score:.4f}, Gap={train_score-test_score:.4f}')

# Cross-validation analysis
print(f'\nCross-validation analysis:')
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f'5-fold CV scores: {cv_scores}')
print(f'CV mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})')

# Train final model and analyze predictions
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f'\nDetailed test results:')
print(f'Test accuracy: {accuracy_score(y_test, y_pred):.4f}')
print(f'\nConfusion Matrix:')
print(confusion_matrix(y_test, y_pred))

# Check if model is just memorizing the magnitude threshold
print(f'\nAnalyzing prediction patterns:')
test_data_with_pred = X_test.copy()
test_data_with_pred['actual'] = y_test
test_data_with_pred['predicted'] = y_pred
test_data_with_pred['magnitude'] = test_data_with_pred['Magnitude']

# Check predictions around the threshold
around_threshold = test_data_with_pred[
    (test_data_with_pred['magnitude'] >= 5.8) & 
    (test_data_with_pred['magnitude'] <= 6.2)
]
print(f'Predictions around magnitude 6.0 threshold:')
print(around_threshold[['magnitude', 'actual', 'predicted']].sort_values('magnitude'))

print(f'\n=== OVERFITTING ANALYSIS ===')
print(f'1. Perfect separation: Magnitude >= 6.0 creates perfect binary split')
print(f'2. No overlapping cases: {overlap} samples violate the rule')
print(f'3. Model is essentially learning: if magnitude >= 6.0 then high_risk else low_risk')
print(f'4. This explains 100% accuracy - the problem is linearly separable by design')
print(f'5. Cross-validation scores: {cv_scores.mean():.4f} - consistent high performance')

if cv_scores.std() < 0.01 and cv_scores.mean() > 0.99:
    print(f'\n⚠️  WARNING: Model appears to be overfitted or problem is too simple!')
    print(f'   - Perfect class separation by magnitude threshold')
    print(f'   - Consider using more complex risk assessment criteria')
    print(f'   - Real earthquake risk depends on many geological factors')
else:
    print(f'\n✅ Model shows good generalization')