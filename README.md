# XAI-Based Bond Strength Predictor for SFCB and Concrete

## 📖 Overview
This repository contains the source code for predicting the bond strength between Steel-FRP Composite Bars (SFCB) and concrete using advanced Machine Learning (ML) techniques. The project incorporates **Genetic Algorithm (GA)** for hyperparameter optimization and integrates **Explainable AI (XAI)** using SHAP and 3D Partial Dependence Plots (PDP) to reveal the underlying physical mechanisms. 

Additionally, an interactive desktop application based on **PyQt6** is provided to facilitate engineering applications.

## ✨ Key Features
- **Data Preprocessing & Evaluation:** Includes correlation heatmaps, data distribution analysis, and comprehensive model evaluation metrics ($R^2$, RMSE, MAE, MAPE).
- **Multi-Model Comparison:** Evaluates 8 base algorithms (MLP, KNN, SVR, KRR, RF, AdaBoost, GBDT, XGBoost).
- **GA Optimization:** Implements a custom multi-core Genetic Algorithm to search for global optimal hyperparameters.
- **Explainable AI (XAI):** Generates SHAP global summary plots, SHAP dependence plots with data distributions, and enhanced 3D PDPs.
- **Robustness Analysis:** Tests the optimal model's stability against Gaussian noise.
- **Interactive GUI (`main_GUI.py`):** A user-friendly desktop application that validates inputs, generates real-time predictions, and displays SHAP interpretations.

## 🛠️ Project Structure
- `main.py`: The core pipeline for data processing, model training, GA optimization, robustness testing, XAI visualization, and exporting the `best_model.pkl` & `scaler.pkl`.
- `main_GUI.py`: The PyQt6-based graphical user interface for practical prediction.
- `Output_Figures_New/`: Directory where high-resolution figures (PNG, SVG, PDF) are automatically saved.
- `Output_Data_New/`: Directory where analyzed data (Excel format) is exported.

## ⚙️ Installation & Requirements
Ensure you have Python 3.8+ installed. Install the required dependencies using:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost shap joblib PyQt6
🚀 How to Use
Step 1: Train the Model
Run the training script to evaluate models, perform GA optimization, and generate visualizations. This will automatically save best_model.pkl and scaler.pkl.

code
Bash
python main.py
(Note: Please update the data_path in CONFIG within main.py to point to your actual dataset before running.)

Step 2: Run the Application
Once the model and scaler are saved, launch the desktop application:

code
Bash
python main_GUI.py
(Make sure to place your UI resource files like app_icon.ico, shap_chart.tif, and author photos in the same directory, or modify the paths in main_GUI.py.)

📚 Citation
If you utilize this software or code for your academic work, please kindly cite our related paper. (Update citation details here once published).
