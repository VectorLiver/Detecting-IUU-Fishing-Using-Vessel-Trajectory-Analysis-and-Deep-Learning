# 🚢 Maritime AI Guard: Detecting IUU Fishing Using Vessel Trajectory Analysis and Deep Learning

![Project Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Ensemble_Methods-orange)
![Frontend](https://img.shields.io/badge/Dashboard-Glassmorphism-purple)

## 📌 Project Overview
**Maritime AI Guard** is a robust, end-to-end data analytics and machine learning pipeline designed to detect illicit maritime activities—such as Illegal, Unreported, and Unregulated (IUU) fishing, dark vessel journeys, identity spoofing, and unauthorized transshipment. By leveraging AIS (Automatic Identification System) data from the Bay of Bengal, this system uses predictive behavioral modeling and advanced geospatial analytics to highlight suspicious vessel behavior.

## 🚀 Key Features

### 1. Machine Learning Anomaly Detection
- **Feature Engineering:** Extracts kinetic behaviors including speed, turning rate, loitering time, and distance from shore.
- **Handling Imbalanced Data:** Employs **SMOTE** (Synthetic Minority Over-sampling Technique) to balance normal traffic (~90%) and anomalous traffic (~10%).
- **Stacking Ensemble Model:** Combines Random Forest, XGBoost, Isolation Forest, SVM, and Naive Bayes for optimal accuracy and F1 scores.
- **Explainable AI (XAI):** Uses **SHAP** values to provide transparent reasons for anomaly flags (e.g., "Flagged because loitering > 20 hours").

### 2. Advanced Maritime Forensics
- **Dark Vessel Gap Analysis:** Detects vessels intentionally disabling their AIS trackers.
- **MPA Incursions:** Tracks and alerts unauthorized entries into Marine Protected Areas.
- **Coopering & Transshipment:** Identifies ship-to-ship rendezvous events linked to illegal transfers.
- **Behavioral Archetyping:** Analyzes seasonal anomalies (e.g., monsoon effects) on shipping lanes.

### 3. Interactive Web Dashboard
- **Glassmorphism UI:** A sleek, modern interface offering real-time intelligence for coast guards and maritime researchers.
- **Interactive Mapping:** Powered by Folium, displaying "dark" journeys and highlighting kinetic anomalies directly on geospatial maps.
- **Visual Data Storytelling:** Renders model comparisons, Correlation Matrices, Feature Distributions, SHAP plots, and ROC Curves.

---

## 🏗️ System Architecture

* **Backend / Data Pipeline:** Python (`marine.py`, `advanced_analytics.py`, `detect_spoofing.py`, `generate_charts.py`)
* **Machine Learning:** Scikit-Learn, XGBoost, SHAP, Imbalanced-Learn
* **Geospatial Analytics:** Folium
* **Frontend:** HTML5, CSS3 (Glassmorphism), Vanilla JavaScript (`index.html`, `style.css`, `script.js`)
* **Server:** Node.js / Express (`server.js`)

---

## 💻 Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/VectorLiver/Detecting-IUU-Fishing-Using-Vessel-Trajectory-Analysis-and-Deep-Learning.git
   cd Detecting-IUU-Fishing-Using-Vessel-Trajectory-Analysis-and-Deep-Learning
   ```

2. **Python Environment Setup:**
   Ensure you have Python 3.8+ installed. Install the required libraries:
   ```bash
   pip install pandas numpy scikit-learn xgboost imbalanced-learn shap folium matplotlib seaborn
   ```

3. **Node.js Environment Setup:**
   Ensure you have Node.js installed to run the dashboard server:
   ```bash
   npm install
   ```

4. **Running the Data Pipeline:**
   Generate models, charts, and maps:
   ```bash
   python marine.py
   python generate_charts.py
   python advanced_analytics.py
   ```

5. **Starting the Dashboard Server:**
   ```bash
   node server.js
   ```
   *The dashboard will be available at `http://localhost:3000` (or the port specified).*

---

## 📂 File Structure Highlights

* `marine.py` - Core ML pipeline (Data pre-processing, Model Training, SHAP analysis).
* `advanced_analytics.py` - Domain-specific forensics (Dark vessel analysis, MPA incursions).
* `generate_charts.py` - Script to generate analytical visualizations.
* `index.html`, `style.css`, `script.js` - Dashboard frontend files.
* `server.js` - Node server to host the dashboard data and UI.
* `context.md` / `Chapter_1_Introduction.md` - Complete project reports and presentation structuring info.

---

## 🤝 Contribution
Contributions are welcome! Please fork the repository and create a pull request with your suggested changes.

## 📄 License
This project is for educational and research purposes.
