# Chapter 6

# SYSTEM DESIGN

## 6.1 BLOCK DIAGRAM
<<Add figure here>>
```mermaid
flowchart TB
    %% Styling
    classDef database fill:#f9f0ff,stroke:#d8b4e2,stroke-width:2px,color:#000
    classDef python fill:#e3f2fd,stroke:#90caf9,stroke-width:2px,color:#000
    classDef json fill:#fff3e0,stroke:#ffcc80,stroke-width:2px,color:#000
    classDef server fill:#e8f5e9,stroke:#a5d6a7,stroke-width:2px,color:#000
    classDef ui fill:#ffebee,stroke:#ef9a9a,stroke-width:2px,color:#000

    subgraph Layer1 [1. Data Layer]
        A[(Raw AIS Dataset\n15,000 Rows)]:::database
    end

    subgraph Layer2 [2. Python Analytics Engine]
        direction LR
        B[detect_spoofing.py\nPhysics & Speed Check]:::python
        C[marine.py\nCore ML & SMOTE Pipeline]:::python
        D[advanced_analytics.py\nDomain Intelligence]:::python
        E[generate_comprehensive_map.py\nGeospatial Tracking]:::python
    end

    subgraph Layer3 [3. Output Files & Artifacts]
        direction LR
        F[\dashboard_data.json\nModel Scores & Metrics/]:::json
        G[\advanced_analytics.json\nEvent Logs & Aggregations/]:::json
        H[\Static Plots\nROC, SHAP, Correlation/]:::json
        I[\trajectory_map.html\nInteractive Folium Map/]:::json
    end

    subgraph Layer4 [4. Presentation Layer]
        J{{Node.js Server\nREST APIs}}:::server
        K([Interactive Web Dashboard\nFrontend UI]):::ui
    end

    %% Connections
    A ==> Layer2
    
    B -.-> F
    C ==> F
    C ==> H
    D ==> G
    E ==> I

    F ==> J
    G ==> J
    
    J ==> K
    H ==> K
    I ==> K
```
**Explanation of Block Diagram Components:**
1. **Data Layer**: The system ingests synthetic AIS (Automatic Identification System) tracking data representing vessel movement.
2. **Python Analytics Engine**: Contains four distinct modules to process the data using physics constraints, machine learning models, geospatial mapping, and high-level domain analytics.
3. **Output Files**: The processing engine securely outputs calculated intelligence into JSON files, rendering ML static graphs and HTML map overlays.
4. **Presentation Layer**: A Node.js backend serves this generated JSON data dynamically to an HTML/CSS/JS frontend dashboard to alert naval operators.

## 6.2 MODULE DESCRIPTION

### 6.2.1 ALGORITHMS 

#### 6.2.1.1 THEORETICAL ANALYSIS
**Justification of Algorithm Selection:** 
Maritime anomaly detection on tabular data requires robust handling of non-linear relationships (e.g., loitering time vs. illegality) and extreme class imbalance (90% normal, 10% illegal). Tree-based ensembles and boosting algorithms inherently handle non-linearities and can be easily tuned using class weights to prioritize critical true-positive recall.

**Algorithms:**

**Algorithm 1: Random Forest Classifier**
Random Forest is an ensemble learning method that constructs a multitude of parallel decision trees during training. It utilizes Bootstrap Aggregating (bagging) to minimize overfitting and captures complex, non-linear feature interactions in tabular data effectively.

**Algorithm 2: eXtreme Gradient Boosting (XGBoost)**
XGBoost builds decision trees sequentially, where each new tree focuses strictly on minimizing the residual errors of the previous tree using gradient descent. It handles sparse data effectively and provides L1/L2 regularization to prevent overfitting on minority classes.

**Algorithm 3: Synthetic Minority Over-sampling Technique (SMOTE)**
SMOTE is an augmentation algorithm used during data preprocessing. Instead of duplicating data, it creates synthetic "Illegal" vessel profiles by mathematically interpolating between the feature spaces of K-Nearest Neighbors in the minority class.

**Algorithm 4: Stacking Ensemble**
A Stacking Ensemble aggregates the predictions of multiple base models (Random Forest, Decision Tree, XGBoost) and trains a Meta-Learner (Logistic Regression) on those predictions. It learns which base model to trust in specific edge cases.

**Justify Your Choice:**
The Stacking Ensemble, combined with SMOTE, was selected as the final production model because it blends the variance-reduction of Random Forests with the bias-reduction of XGBoost. This approach consistently yielded the highest True Positive Rate (Recall) for anomalous vessels, which is the primary operational objective for maritime security.

#### 6.2.1.2 ALGORITHMS USED
1. **Random Forest Classifier**: Utilized with `n_estimators=100` and `max_depth=10`. It divides the data space into orthogonal hyper-rectangles based on features like `speed_knots` and `loitering_time`.
2. **XGBoost**: Configured with a low `learning_rate` (0.05) to ensure steady convergence on the complex maritime feature space without overfitting the artificially generated SMOTE samples.
3. **Isolation Forest**: Used for completely unsupervised anomaly detection, isolating data points by randomly splitting features. Normal vessels require deep splits to be isolated, whereas anomalous vessels are isolated quickly.

### 6.2.2 DATABASE(S)
**Metadata about the Database Selected:**
- **Name:** `ais_bay_of_bengal_15k-1.csv`
- **Format:** CSV (Comma-Separated Values)
- **Rows:** 15,000 (representing AIS pings)
- **Columns:** 15 features including Geospatial (Lat/Lon), Kinetic (Speed, Turning Rate), Contextual (Vessel Class, MPA presence), and Sensor flags (SAR, AIS disabled).
- **Target Variable:** `illegal` (Binary: 0 for Normal, 1 for Suspicious)

**Snapshot of Database with Values:**
| vessel_id | speed_knots | turning_rate | ais_disabled | in_mpa | loitering_time_hours | distance_from_shore_km |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| V-102 | 14.5 | 2.1 | 0 | 0 | 0.0 | 45.2 |
| V-882 | 0.8 | 15.6 | 1 | 1 | 14.5 | 12.4 |
| V-305 | 18.0 | 0.5 | 0 | 0 | 0.0 | 110.8 |

### 6.2.3 UML DIAGRAM(S)

#### 6.2.3.1 Data Flow Diagram (Level 1)
```mermaid
graph LR
    A((User / AIS Sensor)) -->|Raw Data| B[Pre-Processor]
    B -->|Clean Data| C{SMOTE Balancer}
    C -->|Augmented Data| D[ML Classifier Models]
    D -->|Predictions| E[JSON Aggregator]
    E -->|JSON Data| F((Web Dashboard UI))
```

#### 6.2.3.2 Activity Diagram
```mermaid
stateDiagram-v2
    [*] --> IngestData
    IngestData --> FeatureEngineering
    FeatureEngineering --> CheckImbalance
    CheckImbalance --> ApplySMOTE: If Class Imbalance > 80%
    CheckImbalance --> TrainModels: If Balanced
    ApplySMOTE --> TrainModels
    TrainModels --> EvaluateMetrics
    EvaluateMetrics --> GenerateJSON
    GenerateJSON --> NodeServer
    NodeServer --> DisplayDashboard
    DisplayDashboard --> [*]
```

### 6.2.4 DATABASE DESIGN

The unified training dataset (`ais_bay_of_bengal_15k-1.csv`) uses the following schema after standardization across all maritime tracking and sensor data sources:

| Column | Type | Description |
| :--- | :--- | :--- |
| `vessel_id` | String | Unique vessel identifier (logical primary key) |
| `vessel_class_name` | String | Type/category of the vessel (e.g., Cargo, Fishing, Tanker) |
| `speed_knots` | Float | Measured kinetic velocity of the vessel in knots |
| `turning_rate_deg_min` | Float | Rate of turn indicating evasive maneuvering behavior |
| `loitering_time_hours` | Float | Consecutive hours spent at near-zero speeds in open water |
| `distance_from_shore_km` | Float | Proximity to national borders/coastlines |
| `in_mpa` | Integer | Binary flag {0, 1}: Indicates presence in a Marine Protected Area |
| `ais_disabled` | Integer | Binary flag {0, 1}: 1 indicates the AIS transponder was switched off |
| `sar_detected` | Integer | Binary flag {0, 1}: 1 indicates physical detection by satellite radar |
| `illegal` | Integer | Primary Target Label: Binary flag {0, 1} where 1 denotes illicit behavior |

### 6.2.5 UI DESIGN
The UI is a glassmorphic, single-page application dashboard designed for Naval Officers. 
- **Top Section**: KPI cards showing Total Vessels, Suspicious Entity Count, and Model AUC metrics.
- **Middle Section**: Dynamic Chart.js Bar Graphs displaying Model Accuracy and Model F1 Score Rankings.
- **Bottom Section**: The "Enforcement Hub" featuring the Interactive Trajectory Folium Map (`trajectory_map.html`), MPA violation leaderboards, and the Live Forensic Inference Simulation terminal.

*(<<Insert screenshots of index.html and trajectory_map.html here>>)*

### 6.2.6 SOFTWARE AND HARDWARE USED

| Category | Component | Version / Configuration | Justification |
| :--- | :--- | :--- | :--- |
| **OS** | Windows 10/11 | 64-bit OS | Standard development environment |
| **Backend** | Node.js | v18.x or above | Required for asynchronous JSON serving & API routes |
| **Language** | Python | 3.10.x | Unparalleled ecosystem for Data Science & Machine Learning |
| **ML Library** | Scikit-Learn | 1.2+ | Industry standard for Random Forest, SVM, and metrics |
| **ML Library** | XGBoost | 1.7+ | State-of-the-art gradient boosting for tabular data |
| **Frontend** | HTML/CSS/JS | HTML5, CSS3, ES6 | Native web technologies for UI dashboard implementation |
| **Hardware** | Processor | Intel Core i5 / AMD Ryzen 5 | Required for moderate CPU-bound ML training times |
| **Hardware** | RAM | 8GB Minimum (16GB Rec.) | Required to load 15k-row DataFrames & SMOTE arrays in memory |
