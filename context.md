# Maritime AI Guard - Project Context for Presentation

This document provides a comprehensive overview of the **Maritime Anomaly Intelligence Dashboard**, designed specifically to help you structure a PowerPoint presentation.

## 1. Project Overview & Objective
* **Project Title:** Maritime AI Guard Dashboard / Maritime Anomaly Intelligence
* **Core Objective:** To develop a robust, end-to-end data analytics and machine learning pipeline that detects illicit maritime activities (e.g., illegal fishing, dark vessel journeys, identity spoofing, and unauthorized transshipment) using AIS (Automatic Identification System) data.
* **Geographic Focus:** Bay of Bengal (using a 15,000-record synthetic dataset representing complex maritime behaviors).

## 2. Key Challenges Addressed
* **"Dark Vessels":** Ships intentionally disabling their AIS trackers to avoid detection during illegal activities.
* **Class Imbalance:** Normal vessel traffic heavily outweighs suspicious traffic (approximately 90% normal vs. 10% suspicious), making it difficult for standard models to learn the anomaly patterns.
* **Complex Behavioral Patterns:** Differentiating between normal loitering (e.g., waiting for port entry) and illegal loitering (e.g., illegal fishing or ship-to-ship "coopering").

## 3. System Architecture & Components
The system is divided into three main components: Machine Learning Pipeline, Advanced Analytics Engine, and an Interactive Dashboard.

### A. Core Machine Learning Pipeline (`marine.py`)
* **Feature Engineering:** Extracts key kinetic behaviors such as `speed_knots`, `turning_rate_deg_min`, `loitering_time_hours`, and `distance_from_shore_km`.
* **Handling Class Imbalance:** Uses **SMOTE** (Synthetic Minority Over-sampling Technique) to synthetically balance the dataset for better anomaly detection.
* **Modeling:** Tests multiple algorithms including Random Forest, XGBoost, Isolation Forest (unsupervised), SVM, and Naive Bayes.
* **Ensemble Strategy:** Deploys a **Stacking Ensemble Model** to combine the strengths of the best-performing algorithms for maximum accuracy and F1 score.
* **Model Interpretability (Explainable AI):** Uses **SHAP (Shapley Additive Explanations)** to visually explain *why* the AI flagged a vessel (e.g., proving that excessive loitering time drove the anomaly score).

### B. Domain-Specific Analytics (`advanced_analytics.py`)
Provides maritime-specific forensics:
* **Dark Vessel Gap Analysis:** Cross-references SAR (Search and Rescue/Satellite) detections with disabled AIS records.
* **MPA Incursions:** Tracks unauthorized entries into Marine Protected Areas.
* **Coopering & Transshipment:** Identifies rendezvous events where cargo/fish might be illegally transferred at sea.
* **Seasonality & Archetyping:** Analyzes behaviors based on monsoon seasons and creates vessel behavioral profiles.

### C. Interactive Web Dashboard (`index.html`, `script.js`, `style.css`, `server.js`)
A "Glassmorphism" styled, dynamic web interface that presents the intelligence to the end-user (e.g., coast guards or maritime researchers).
* **Key Metrics:** Real-time counters for total vessels, normal traffic, and suspicious entities.
* **Visual Data Storytelling:** Displays Correlation Matrices, Feature Distributions, SHAP Interpretability plots, and ROC Curves.
* **Interactive Trajectory Map:** Uses Folium maps to reconstruct "dark" journeys and highlight kinetic anomalies (erratic turns, loitering signatures) directly on a geospatial map.

## 4. Suggested Slide Structure for PPT

1. **Title Slide:** Project Title, Your Name, and Subtitle (Synthetic AIS Dataset Forensic Analysis & Predictive Behavioral Modeling).
2. **Introduction/Problem Statement:** The threat of illegal maritime activities, dark vessels, and the challenge of monitoring vast oceanic regions.
3. **Dataset & Feature Engineering:** Overview of the Bay of Bengal dataset. Explain the key features (Speed, Loitering, Turning Rate, AIS disabling).
4. **Methodology - Machine Learning:** Explain the models tested, how SMOTE was used to fix class imbalance, and why the Stacking Ensemble approach was chosen.
5. **Model Interpretability (XAI):** Show the SHAP summary plot. Explain how the model doesn't just guess, but gives *reasons* (e.g., "Flagged because loitering > 20 hours").
6. **Advanced Maritime Forensics:** Discuss Dark Vessel Analysis, MPA Incursions, and Coopering detection.
7. **The Dashboard & Interactive Mapping:** Showcase the UI. Explain how the trajectory map highlights the exact geographical points where anomalous behavior occurred.
8. **Conclusion & Future Scope:** Summarize the high accuracy of the system and propose future integrations (like real-time satellite streaming).
