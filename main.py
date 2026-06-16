# Food Deficit and Surplus Prediction
# Main file - data cleaning, feature engineering and model training

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# Load the two datasets
food_data = pd.read_csv("data/food_data.csv")
population_data = pd.read_csv("data/population_data.csv")

print("Food data shape:", food_data.shape)
print("Population data shape:", population_data.shape)

print(food_data.head())
print(population_data.head())

# Check for missing values
print(food_data.isnull().sum())
print(population_data.isnull().sum())

# Fill missing values
# We are filling with the mean of each state because different states
# have very different population/food sizes, so using one overall mean
# was giving wrong results for small states like Lakshadweep
food_data["TOTAL_FOOD"] = food_data.groupby("STATE")["TOTAL_FOOD"].transform(lambda x: x.fillna(x.mean()))
food_data["FOOD_STORAGE_CAPACITY"] = food_data.groupby("STATE")["FOOD_STORAGE_CAPACITY"].transform(lambda x: x.fillna(x.mean()))

population_data["POPULATION"] = population_data.groupby("STATE")["POPULATION"].transform(lambda x: x.fillna(x.mean()))
population_data["FOOD_DEMAND"] = population_data.groupby("STATE")["FOOD_DEMAND"].transform(lambda x: x.fillna(x.mean()))

# Drop duplicate rows if any
food_data = food_data.drop_duplicates()
population_data = population_data.drop_duplicates()

# Merge both datasets on state, year and month
data = pd.merge(food_data, population_data, on=["STATE", "YEAR", "MONTH"])
print("After merging:", data.shape)
print(data.head())

# Feature engineering
# food_per_capita tells us how much food is available for each person
# storage_ratio tells us how much of the produced food can be stored
# demand_gap tells us if there is extra food or a shortage
data["food_per_capita"] = data["TOTAL_FOOD"] / data["POPULATION"]
data["storage_ratio"] = data["FOOD_STORAGE_CAPACITY"] / data["TOTAL_FOOD"]
data["demand_gap"] = data["TOTAL_FOOD"] - data["FOOD_DEMAND"]

print(data[["STATE", "food_per_capita", "storage_ratio", "demand_gap"]].head())

# Creating the target column based on food_per_capita
# these threshold values were decided after looking at the distribution
# of food_per_capita across all states
def get_category(value):
    if value < 0.012:
        return "Deficit"
    elif value < 0.018:
        return "Balanced"
    else:
        return "Surplus"

data["category"] = data["food_per_capita"].apply(get_category)

print(data["category"].value_counts())

# Plot 1 - distribution of categories
plt.figure(figsize=(8,5))
colors = {"Deficit":"#EF4444", "Balanced":"#F59E0B", "Surplus":"#22C55E"}
ax = sns.countplot(x="category", data=data, order=["Deficit","Balanced","Surplus"], palette=colors)
plt.title("Food Availability Categories")
plt.xlabel("Category")
plt.ylabel("Count")
for p in ax.patches:
    ax.annotate(str(int(p.get_height())), (p.get_x()+p.get_width()/2, p.get_height()),
                 ha='center', va='bottom')
plt.tight_layout()
plt.savefig("data/chart1_category_distribution.png", dpi=150)
plt.show()

# Encoding the target column to numbers because the model needs numeric input
le = LabelEncoder()
data["category_encoded"] = le.fit_transform(data["category"])
print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# Scaling the features so that all of them are on a similar range
features = ["food_per_capita","storage_ratio", "demand_gap"]
scaler = StandardScaler()
X = scaler.fit_transform(data[features])
y = data["category_encoded"]

# Splitting data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)
print("Train size:", len(X_train), "Test size:", len(X_test))

# Training the model
# Using Random Forest because it generally performs well for classification
# problems and is less likely to overfit compared to a single decision tree

# Hyperparameter tuning using GridSearchCV
param_grid = {
    "n_estimators": [10, 20, 30],
    "max_depth": [2, 3],
    "min_samples_split": [10, 15],
    "max_features": ["sqrt"]
}

rf = RandomForestClassifier(
    random_state=42,
    bootstrap=True
)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

# Finding best parameters
grid_search.fit(X_train, y_train)

# Print best hyperparameters
print("Best Hyperparameters:", grid_search.best_params_)

# Use the best model found
model = grid_search.best_estimator_

# Train final model
model.fit(X_train, y_train)

# Testing the model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Plot 2 - confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6,5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("data/chart2_confusion_matrix.png", dpi=150)
plt.show()

# Plot 3 - state wise food availability
state_avg = data.groupby(["STATE","category"])["food_per_capita"].mean().reset_index()
plt.figure(figsize=(18,7))
sns.barplot(x="STATE", y="food_per_capita", hue="category", data=state_avg, palette=colors)
plt.title("State wise Food Availability")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.savefig("data/chart3_statewise.png", dpi=150)
plt.show()

# Plot 4 - feature importance
importance = model.feature_importances_
feat_imp = pd.DataFrame({"feature":features, "importance":importance}).sort_values("importance")
plt.figure(figsize=(7,4))
plt.barh(feat_imp["feature"], feat_imp["importance"], color="#0EA5E9")
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("data/chart4_feature_importance.png", dpi=150)
plt.show()

# Save the trained model and other objects so they can be used in the app
os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))
pickle.dump(le, open("model/encoder.pkl", "wb"))

print("Model trained and saved successfully")
print("Final accuracy:", round(acc*100, 2), "%")