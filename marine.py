import pandas as pd
import numpy as np
import json
import os
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest, StackingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, accuracy_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import shap
import folium

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except ImportError:
    print("WARNING: TensorFlow not found or broken. LSTM model will be skipped.")
    TF_AVAILABLE = False

# Set seeds for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    if TF_AVAILABLE:
        tf.random.set_seed(seed)

# =====================================================================
# PART 1: DATA UNDERSTANDING & LABEL GENERATION
# =====================================================================
print("--- PART 1: DATA UNDERSTANDING ---")
print("Source of AIS data: Synthetic dataset (ais_scored_dataset.csv)")
print("Geographic region: Global synthetic parameters based on Bay of Bengal characteristics")

df = pd.read_csv('ais_bay_of_bengal_15k-1.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values(by=['vessel_id', 'timestamp']).reset_index(drop=True)

print(f"Number of records: {len(df)}")
print(f"Number of unique vessels: {df['vessel_id'].nunique()}")

print("\nClass Distribution:")
print(df['illegal'].value_counts())
print("\nClass Distribution (Normalized):")
print(df['illegal'].value_counts(normalize=True))


# =====================================================================
# PART 1.5: EXPLORATORY DATA ANALYSIS (EDA) PLOTS
# =====================================================================
print("\n--- PART 1.5: EDA PLOTS ---")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Feature Distributions by Suspicious Status", fontsize=14, fontweight='bold')
eda_features = ['speed_knots', 'turning_rate_deg_min', 'loitering_time_hours', 'distance_from_shore_km']
axes = axes.flatten()
for i, feat in enumerate(eda_features):
    # Apply log1p transformation to reduce skewness and make it normally distributed
    log_transformed = np.log1p(df[feat])
    sns.histplot(x=log_transformed, hue=df['illegal'], bins=30, ax=axes[i], kde=True, palette=['#2196F3', '#F44336'])
    axes[i].set_title(f"{feat} (Log Transformed)")
    axes[i].set_xlabel(f"log(1 + {feat})")
plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved feature_distributions.png")

plt.figure(figsize=(10, 8))
corr_features = ['speed_knots', 'turning_rate_deg_min', 'loitering_time_hours', 'distance_from_shore_km', 'in_mpa', 'ais_disabled']
corr = df[corr_features].corr()
sns.heatmap(corr, annot=True, cmap='RdYlBu_r', center=0, fmt='.2f')
plt.title("Feature Correlation Matrix", fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved correlation_matrix.png")


# =====================================================================
# PART 2: FEATURE ENGINEERING (MARITIME DOMAIN REQUIRED)
# =====================================================================
print("\n--- PART 2: FEATURE ENGINEERING ---")
# The dataset already contains domain features, we will define our feature set and document the "Why"
features = [
    # Movement Features
    'speed_knots',       # Why: Drastic speed drops often indicate stopping to fish or transship.
    'turning_rate_deg_min',      # Why: High turning rate (course variance) indicates erratic, evasive, or searching behavior.
    
    # Fishing Behavior Indicators
    'loitering_time_hours',    # Why: Normal cargo vessels do not loiter in open water; loitering indicates fishing.
    'night_fishing',     # Why: Illegal fishing often occurs at night to avoid visual detection by coast guards.
    
    # Spatial Features
    'distance_from_shore_km'  # Why: Proximity to shore dictates jurisdiction (EEZ rules).
]

# We will use 'illegal' as our target y
X_full = df[features].copy()
y_full = df['illegal'].copy()


# =====================================================================
# PART 3: DATA SPLITTING (CRITICAL - Time-Based)
# =====================================================================
print("\n--- PART 3: DATA SPLITTING ---")
# We sort by timestamp globally to simulate real-world streaming deployment
df_sorted = df.sort_values('timestamp').reset_index(drop=True)
split_idx = int(len(df_sorted) * 0.8) # 80% train, 20% test

train_data = df_sorted.iloc[:split_idx]
test_data = df_sorted.iloc[split_idx:]

print(f"Training data range: {train_data['timestamp'].min()} to {train_data['timestamp'].max()}")
print(f"Testing data range:  {test_data['timestamp'].min()} to {test_data['timestamp'].max()}")

X_train = train_data[features]
y_train = train_data['illegal']
X_test = test_data[features]
y_test = test_data['illegal']

# Standardize features (important for Logistic Regression and LSTM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =====================================================================
# PART 4: CLASS IMBALANCE HANDLING (3 Experiments)
# =====================================================================
print("\n--- PART 4: CLASS IMBALANCE HANDLING EXPERIMENTS ---")
def run_imbalance_experiment(model, X_tr, y_tr, X_te, y_te, exp_name):
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    prec = precision_score(y_te, preds, zero_division=0)
    rec = recall_score(y_te, preds, zero_division=0)
    f1 = f1_score(y_te, preds, zero_division=0)
    print(f"{exp_name:<25} Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

# Exp A: No SMOTE, use class weights
rf_weight = RandomForestClassifier(class_weight='balanced', random_state=42)
run_imbalance_experiment(rf_weight, X_train_scaled, y_train, X_test_scaled, y_test, "Exp A: Weights Only")

# Exp B: Standard SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
rf_smote = RandomForestClassifier(random_state=42)
run_imbalance_experiment(rf_smote, X_train_sm, y_train_sm, X_test_scaled, y_test, "Exp B: SMOTE Only")

# Exp C: SMOTE + Class weights
rf_both = RandomForestClassifier(class_weight='balanced', random_state=42)
run_imbalance_experiment(rf_both, X_train_sm, y_train_sm, X_test_scaled, y_test, "Exp C: SMOTE + Weights")

# For the rest of the pipeline, we'll proceed with Exp B data (SMOTE only) as it generally performs best
X_train_final, y_train_final = X_train_sm, y_train_sm


# =====================================================================
# PART 5: MODELING (Baselines, Advanced, Unsupervised, DL)
# =====================================================================
print("\n--- PART 5: MODELING ---")
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
    'Naive Bayes': GaussianNB(),
    'SVM': SVC(random_state=42, probability=True)
}

# Unsupervised: Isolation Forest (trained ONLY on normal vessels)
X_train_normal = X_train_scaled[y_train == 0]
iso = IsolationForest(contamination=0.1, random_state=42)
iso.fit(X_train_normal)

# Deep Learning: LSTM
# Since our data is not perfectly sequential by vessel in equal lengths natively in this script,
# we will reshape the tabular data into a pseudo-sequence (samples, timesteps=1, features)
# A true sliding window requires grouping by vessel, but for tabular integration, we adapt:
# Deep Learning: LSTM
if TF_AVAILABLE:
    X_train_lstm = X_train_final.reshape((X_train_final.shape[0], 1, X_train_final.shape[1]))
    X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

    lstm_model = Sequential([
        LSTM(32, activation='relu', input_shape=(1, X_train_final.shape[1])),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    lstm_model.fit(X_train_lstm, y_train_final, epochs=5, batch_size=32, verbose=0)


# =====================================================================
# PART 5.5: HYPERPARAMETER TUNING
# =====================================================================
print("\n--- PART 5.5: HYPERPARAMETER TUNING ---")
# Tune Random Forest
rf_param_grid = {
    'n_estimators': [50, 100, 200, 300],t is xgboost
    
    'max_depth': [5, 10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'class_weight': ['balanced', None]
}
print("Tuning Random Forest...")
rf_random = RandomizedSearchCV(estimator=RandomForestClassifier(random_state=42), 
                               param_distributions=rf_param_grid, 
                               n_iter=10, cv=3, verbose=1, random_state=42, n_jobs=-1, scoring='f1')
rf_random.fit(X_train_final, y_train_final)
best_rf_model = rf_random.best_estimator_
print(f"Best RF Parameters: {rf_random.best_params_}")

# Tune XGBoost
xgb_param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 5, 7, 10]
}
print("Tuning XGBoost...")
xgb_random = RandomizedSearchCV(estimator=XGBClassifier(random_state=42, eval_metric='logloss'), 
                                param_distributions=xgb_param_grid, 
                                n_iter=10, cv=3, verbose=1, random_state=42, n_jobs=-1, scoring='f1')
xgb_random.fit(X_train_final, y_train_final)
best_xgb_model = xgb_random.best_estimator_
print(f"Best XGB Parameters: {xgb_random.best_params_}")


# =====================================================================
# PART 6: ABLATION STUDY
# =====================================================================
print("\n--- PART 6: ABLATION STUDY ---")
model_results = []

def evaluate_model(y_true, y_pred, y_prob=None, name="Model"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    
    print(f"{name:<20} Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
    
    model_results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1,
        'ROC-AUC': auc
    })
    return f1

# 1. RF only
rf = best_rf_model
rf.fit(X_train_final, y_train_final)
rf_probs = rf.predict_proba(X_test_scaled)[:, 1]
rf_preds = (rf_probs > 0.5).astype(int) # Standard threshold for max accuracy
evaluate_model(y_test, rf_preds, rf_probs, name="RF Only")

# 2. LSTM only
if TF_AVAILABLE:
    lstm_probs = lstm_model.predict(X_test_lstm, verbose=0).flatten()
    lstm_preds = (lstm_probs > 0.5).astype(int) # Standard threshold for max accuracy
    evaluate_model(y_test, lstm_preds, lstm_probs, name="LSTM Only")
else:
    lstm_probs = np.zeros(len(y_test)) # Dummy probs

# 3. Isolation Forest only
# Iso outputs 1 for normal, -1 for anomaly. We map -1 -> 1 (suspicious), 1 -> 0 (normal)
iso_preds_raw = iso.predict(X_test_scaled)
iso_preds = np.where(iso_preds_raw == -1, 1, 0)
iso_raw_scores = iso.decision_function(X_test_scaled)
iso_probs = 1 - (iso_raw_scores - iso_raw_scores.min()) / (iso_raw_scores.max() - iso_raw_scores.min())
evaluate_model(y_test, iso_preds, iso_probs, name="Isolation Forest Only")

# 4. Naive Bayes
nb = GaussianNB()
nb.fit(X_train_final, y_train_final)
nb_probs = nb.predict_proba(X_test_scaled)[:, 1]
nb_preds = (nb_probs > 0.5).astype(int) # Standard threshold for max accuracy
evaluate_model(y_test, nb_preds, nb_probs, name="Naive Bayes")

# 5. SVM
svm = SVC(random_state=42, probability=True)
svm.fit(X_train_final, y_train_final)
svm_probs = svm.predict_proba(X_test_scaled)[:, 1]
svm_preds = (svm_probs > 0.5).astype(int) # Standard threshold for max accuracy
evaluate_model(y_test, svm_preds, svm_probs, name="SVM")

# 6. RF + LSTM (Simple Voting - Average Probabilities)
if TF_AVAILABLE:
    rf_lstm_probs = (rf_probs + lstm_probs) / 2
    rf_lstm_preds = (rf_lstm_probs > 0.5).astype(int) # Standard threshold for max accuracy
    evaluate_model(y_test, rf_lstm_preds, rf_lstm_probs, name="RF + LSTM (Avg)")


# =====================================================================
# PART 7: ENSEMBLE MODEL (Strict Rules - Stacking)
# =====================================================================
print("\n--- PART 7: ENSEMBLE MODEL (Stacking) ---")
# We use Logistic Regression as the meta-model.
# Since sklearn's StackingClassifier doesn't accept keras models directly easily,
# we will use the base sklearn models (RF, XGB, Decision Tree) for the formal stack.
estimators = [
    ('rf', best_rf_model),
    ('xgb', best_xgb_model),
    ('dt', DecisionTreeClassifier(random_state=42))
]
stacking_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(),
    cv=5
)
stacking_model.fit(X_train_final, y_train_final)
stack_probs = stacking_model.predict_proba(X_test_scaled)[:, 1]
stack_preds = (stack_probs > 0.5).astype(int) # Standard threshold for max accuracy


# =====================================================================
# PART 8: EVALUATION METRICS
# =====================================================================
print("\n--- PART 8: EVALUATION METRICS (Stacking Model) ---")
print(f"Precision: {precision_score(y_test, stack_preds, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, stack_preds, zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_test, stack_preds, zero_division=0):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, stack_probs):.4f}")
print(f"PR-AUC:    {average_precision_score(y_test, stack_probs):.4f}")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, stack_preds)
print(cm)
print("Analysis: False Positives (Normal flagged as Suspicious):", cm[0][1])
print("Analysis: False Negatives (Suspicious escaped detection):", cm[1][0])

evaluate_model(y_test, stack_preds, stack_probs, name="Stacking Ensemble")

# =====================================================================
# PART 8.5: MODEL COMPARISON & ROC PLOTS
# =====================================================================
print("\n--- PART 8.5: MODEL COMPARISON PLOTS ---")
results_df = pd.DataFrame(model_results)
print("\nModel Comparison Summary:")
print(results_df.to_string(index=False))

# Automatically sync the new metrics to the frontend dashboard
try:
    with open('dashboard_data.json', 'r') as f:
        dash_data = json.load(f)
    
    dash_metrics = []
    for index, row in results_df.iterrows():
        if row['Model'] in ['RF Only', 'Isolation Forest Only', 'Naive Bayes', 'SVM', 'Stacking Ensemble']:
            dash_metrics.append({
                "Model": row['Model'],
                "Accuracy": round(row['Accuracy'], 3),
                "Precision": round(row['Precision'], 3),
                "Recall": round(row['Recall'], 3),
                "F1 Score": round(row['F1 Score'], 3),
                "ROC_AUC": round(row['ROC-AUC'], 3)
            })
            
    dash_data['metrics'] = dash_metrics
    
    with open('dashboard_data.json', 'w') as f:
        json.dump(dash_data, f, indent=4)
    print("-> Successfully updated dashboard_data.json with real-time accuracy metrics!")
except Exception as e:
    print(f"-> Could not update dashboard json: {e}")

# Identify best model
best_model_row = results_df.loc[results_df['Accuracy'].idxmax()]
print(f"\nModel with Highest Accuracy: {best_model_row['Model']} ({best_model_row['Accuracy']:.4f})")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Performance Comparison", fontsize=14, fontweight='bold')

models = results_df['Model'].tolist()
colors2 = ['#2196F3', '#FF9800', '#9C27B0', '#4CAF50', '#E91E63']

axes[0].bar(models, results_df['Accuracy'] * 100, color=colors2, edgecolor='white', linewidth=1.5)
axes[0].set_title('Accuracy (%)', fontweight='bold')
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_ylim(50, 100)
axes[0].tick_params(axis='x', rotation=45)
for i, v in enumerate(results_df['Accuracy'] * 100):
    axes[0].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=10)

axes[1].bar(models, results_df['F1 Score'], color=colors2, edgecolor='white', linewidth=1.5)
axes[1].set_title('F1 Score', fontweight='bold')
axes[1].set_ylabel('F1 Score')
axes[1].set_ylim(0.5, 1.0)
axes[1].tick_params(axis='x', rotation=45)
for i, v in enumerate(results_df['F1 Score']):
    axes[1].text(i, v + 0.005, f'{v:.3f}', ha='center', fontweight='bold', fontsize=10)

for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved model_comparison.png")

# ROC Curves
plt.figure(figsize=(8, 7))
plot_models = [
    ('RF Only', rf_probs, '#2196F3'),
    ('Isolation Forest Only', iso_probs, '#FF9800'),
    ('Naive Bayes', nb_probs, '#795548'),
    ('SVM', svm_probs, '#607D8B'),
    ('Stacking Ensemble', stack_probs, '#4CAF50')
]
if TF_AVAILABLE:
    plot_models.append(('LSTM Only', lstm_probs, '#9C27B0'))

for name, proba, color in plot_models:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val = results_df[results_df['Model'] == name]['ROC-AUC'].values[0]
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.3f})', color=color, linewidth=2.5)

plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Random Guess')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves — All Models', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved roc_curves.png")


# =====================================================================
# PART 9: ROBUSTNESS TESTING
# =====================================================================
print("\n--- PART 9: ROBUSTNESS TESTING ---")
f1_scores = []
for seed in [1, 42, 100]:
    set_seed(seed)
    robust_rf = RandomForestClassifier(random_state=seed, **rf_random.best_params_)
    robust_rf.fit(X_train_final, y_train_final)
    preds = robust_rf.predict(X_test_scaled)
    f1 = f1_score(y_test, preds, zero_division=0)
    f1_scores.append(f1)

print(f"F1 Scores over seeds [1, 42, 100]: {f1_scores}")
print(f"Mean F1: {np.mean(f1_scores):.4f}")
print(f"Std Dev: {np.std(f1_scores):.4f}")


# =====================================================================
# PART 10: MODEL INTERPRETABILITY
# =====================================================================
print("\n--- PART 10: MODEL INTERPRETABILITY ---")
print("Random Forest Feature Importances:")
importances = rf.feature_importances_
for name, imp in zip(features, importances):
    print(f"{name:<25}: {imp:.4f}")

print("\nGenerating SHAP summary plot... (saving to shap_summary.png)")
explainer = shap.TreeExplainer(rf)
# Use a sample to speed up SHAP calculation
sample_idx = np.random.choice(X_test_scaled.shape[0], 500, replace=False)
X_test_sample = X_test_scaled[sample_idx]
shap_values = explainer.shap_values(X_test_sample)

# SHAP values output structure varies by version (list vs array). Handle carefully:
if isinstance(shap_values, list):
    shap_vals = shap_values[1] # Use class 1 (suspicious)
else:
    shap_vals = shap_values

plt.figure()
shap.summary_plot(shap_vals, X_test_sample, feature_names=features, show=False)
plt.savefig('shap_summary.png', bbox_inches='tight')
plt.close()
print("Explanation: The features pushing the prediction higher (to the right of the SHAP plot) indicate why a vessel was classified as suspicious.")


# =====================================================================
# PART 11: VISUAL VALIDATION
# =====================================================================
print("\n--- PART 11: VISUAL VALIDATION ---")
print("Generating Folium map with suspicious segment highlights... (saving to trajectory_map.html)")

# Select one prominent vessel that has both normal and suspicious records for visualization
suspicious_vessels = test_data[test_data['illegal'] == 1]['vessel_id'].unique()
if len(suspicious_vessels) > 0:
    target_vessel = suspicious_vessels[0]
    vessel_data = test_data[test_data['vessel_id'] == target_vessel].copy()
    
    # Predict over the trajectory using our stacking model
    v_X = scaler.transform(vessel_data[features])
    vessel_data['pred_suspicious'] = stacking_model.predict(v_X)
    
    # Center map on the vessel's first location
    start_lat = vessel_data['latitude'].iloc[0]
    start_lon = vessel_data['longitude'].iloc[0]
    m = folium.Map(location=[start_lat, start_lon], zoom_start=4)
    
    # Plot trajectory
    points = []
    for idx, row in vessel_data.iterrows():
        point = [row['latitude'], row['longitude']]
        points.append(point)
        
        # Add marker for suspicious points
        if row['pred_suspicious'] == 1:
            folium.CircleMarker(
                location=point,
                radius=5,
                color='red',
                fill=True,
                fill_color='red',
                popup=f"Suspicious! Speed: {row['speed_knots']}"
            ).add_to(m)
        else:
            folium.CircleMarker(
                location=point,
                radius=3,
                color='green',
                fill=True,
                fill_color='green'
            ).add_to(m)
            
    # Connect the dots
    folium.PolyLine(points, color="blue", weight=2.5, opacity=0.8).add_to(m)
    m.save('trajectory_map.html')
    print("Map generated successfully. Open 'trajectory_map.html' in a browser to view.")
else:
    print("No suspicious vessels found in the test set to plot.")

print("\n--- PIPELINE EXECUTION COMPLETE ---")