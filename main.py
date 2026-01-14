import numpy as np
import pandas as pd
import joblib as jb
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
data = pd.read_csv("archive (1)/heart.csv")
X = data.drop("target", axis = 1)
Y = data ["target"]
X_train, X_test, Y_train, Y_test = train_test_split (X,Y,test_size = 0.2, shuffle=True, stratify=Y)

scaler= StandardScaler()
X_train = scaler.fit_transform(X_train)
Y_test = scaler.transform(X_test)

rf_model = RandomForestClassifier(
    n_estimators=100, 
    max_depth=None,
    min_samples_split = 2,
    min_samples_leaf=1,
    random_state=42
)

rf_model.fit(X_train, Y_train)

jb.dump(rf_model, "random_forest_heart_model.pk1")
jb.dump(scaler, "scaler.pk1")

print("Model Training Completed...................")