# AI-Based Disaster Prediction and Response System

This project provides an AI-based system for predicting disasters, specifically flood risk prediction using machine learning models.

## Features

- **Flood Risk Prediction**: Uses a Random Forest model to predict flood occurrence based on various environmental and geographical factors
- **Web Interface**: Flask-based web application for easy interaction
- **Jupyter Notebooks**: Separate notebooks for different disaster types (Flood, Hurricane, Earthquake)
- **Real-time Predictions**: Input environmental parameters and get instant flood risk predictions

## Project Structure

```
├── app.py                          # Main Flask application
├── templates/
│   └── index.html                  # Web interface template
├── Floodmod.ipynb                  # Flood prediction model notebook
├── Hurricane (2).ipynb             # Hurricane prediction notebook
├── Eathquake (1).ipynb            # Earthquake prediction notebook
├── flood_risk_dataset_india.csv    # Training dataset for flood prediction
├── atlantic.csv                    # Hurricane data
├── earthquake (1).csv              # Earthquake data
├── random_forest_model.pkl         # Trained flood prediction model
├── model_features.pkl              # Model feature names
└── requirements.txt                # Python dependencies
```

## Installation and Setup

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model** (if needed):
   - Open `Floodmod.ipynb` in Jupyter Notebook or VS Code
   - Run all cells to train the model and generate the `.pkl` files

3. **Run the Flask Application**:
   ```bash
   python app.py
   ```

4. **Access the Web Interface**:
   - Open your browser and go to `http://127.0.0.1:5000`
   - Input the required parameters for flood risk prediction

## Input Parameters

The flood prediction model requires the following input parameters:

- **Latitude**: Geographic latitude
- **Longitude**: Geographic longitude  
- **Rainfall (mm)**: Amount of rainfall in millimeters
- **Temperature (°C)**: Temperature in Celsius
- **Humidity (%)**: Relative humidity percentage
- **River Discharge (m³/s)**: River discharge rate
- **Water Level (m)**: Current water level in meters
- **Elevation (m)**: Elevation above sea level
- **Land Cover**: Type of land cover (Urban, Rural, Agricultural, etc.)
- **Soil Type**: Type of soil (Clay, Sandy, Loamy, etc.)
- **Population Density**: Population density of the area
- **Infrastructure**: Infrastructure quality (Poor, Average, Good, Excellent)
- **Historical Floods**: Number of historical floods in the area

## Usage

1. Start the Flask application
2. Open the web interface in your browser
3. Fill in all the required parameters
4. Click "Predict Flood Risk"
5. View the prediction result

## Model Information

- **Algorithm**: Random Forest Classifier
- **Accuracy**: ~80% on test data
- **Features**: 13 input features with categorical encoding
- **Target**: Binary classification (Flood/No Flood)

## Jupyter Notebooks

### Floodmod.ipynb
Contains the complete workflow for flood prediction:
- Data loading and exploration
- Feature engineering
- Model training and evaluation
- Model persistence

### Hurricane (2).ipynb
Hurricane prediction and analysis notebook.

### Eathquake (1).ipynb
Earthquake prediction and analysis notebook.

## Troubleshooting

1. **Module Not Found Errors**: Ensure all dependencies are installed using `pip install -r requirements.txt`

2. **Model File Missing**: Run the `Floodmod.ipynb` notebook to generate the required `.pkl` files

3. **Template Not Found**: Ensure `index.html` is in the `templates/` folder

4. **Data File Missing**: Ensure `flood_risk_dataset_india.csv` exists in the root directory

## Future Enhancements

- Integration of real-time weather API data
- Support for more disaster types
- Enhanced visualization and reporting
- Mobile-responsive interface
- API endpoints for programmatic access



To start the project 

1.  cd "c:\Users\Raghav\Pictures\AI-Based-Disaster-Prediction-and-Response-System-main (1)\AI-Based-Disaster-Prediction-and-Response-System-main" ; C:/Users/Raghav/AppData/Local/Programs/Python/Python310/python.exe train_realistic_flood.py

2. cd "c:\Users\Raghav\Pictures\AI-Based-Disaster-Prediction-and-Response-System-main (1)\AI-Based-Disaster-Prediction-and-Response-System-main" ; C:/Users/Raghav/AppData/Local/Programs/Python/Python310/python.exe train_realistic_earthquake.py
   
3. cd "c:\Users\Raghav\Pictures\AI-Based-Disaster-Prediction-and-Response-System-main (1)\AI-Based-Disaster-Prediction-and-Response-System-main" ; C:/Users/Raghav/AppData/Local/Programs/Python/Python310/python.exe train_realistic_hurricane.py
 
4. cd "c:\Users\Raghav\Pictures\AI-Based-Disaster-Prediction-and-Response-System-main (1)\AI-Based-Disaster-Prediction-and-Response-System-main"; python app_realistic.py
