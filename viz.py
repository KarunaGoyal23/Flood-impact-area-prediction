import tkinter as tk
from tkinter import messagebox
import joblib

# =========================
# LOAD MODEL
# =========================
model = joblib.load("C:/Users/shaks/project/flood_pred/a.pkl")

# =========================
# FEATURE LIST
# =========================
features = [
    "MonsoonIntensity","TopographyDrainage","RiverManagement","Deforestation",
    "Urbanization","ClimateChange","DamsQuality","Siltation",
    "AgriculturalPractices","Encroachments","IneffectiveDisasterPreparedness",
    "DrainageSystems","CoastalVulnerability","Landslides","Watersheds",
    "DeterioratingInfrastructure","PopulationScore","WetlandLoss",
    "InadequatePlanning","PoliticalFactors"
]

entries = {}

# =========================
# FEATURE ENGINEERING (SAME AS TRAINING)
# =========================
def feature_engineering(data):
    data = list(data)

    RiskScore = data[0] + data[3] + data[4] + data[5]
    InfraWeakness = data[6] + data[11] + data[15]
    EnvStress = data[7] + data[17] + data[8]
    HumanImpact = data[16] + data[9] + data[18]

    Monsoon_Urban = data[0] * data[4]
    Drainage_Rain = data[1] * data[0]
    Climate_Deforest = data[5] * data[3]

    return data + [
        RiskScore, InfraWeakness, EnvStress,
        HumanImpact, Monsoon_Urban,
        Drainage_Rain, Climate_Deforest
    ]

# =========================
# PREDICT FUNCTION
# =========================
def predict():
    try:
        input_data = []
        
        for f in features:
            val = float(entries[f].get())
            input_data.append(val)

        # Feature Engineering
        final_input = feature_engineering(input_data)

        # Predict (no scaling)
        prediction = model.predict([final_input])[0]

        # If regression
        result = f"Flood Probability: {round(prediction, 3)}"

        messagebox.showinfo("Result", result)

    except Exception as e:
        messagebox.showerror("Error", str(e))

# =========================
# GUI SETUP
# =========================
root = tk.Tk()
root.title("Flood Prediction System")
root.geometry("500x700")

title = tk.Label(root, text="Flood Prediction", font=("Arial", 18, "bold"))
title.pack(pady=10)

frame = tk.Frame(root)
frame.pack()

# Create input fields
for feature in features:
    row = tk.Frame(frame)
    row.pack(fill="x", pady=2)

    label = tk.Label(row, text=feature, width=30, anchor='w')
    label.pack(side="left")

    entry = tk.Entry(row)
    entry.pack(side="right", expand=True, fill="x")

    entries[feature] = entry

# Predict Button
btn = tk.Button(root, text="Predict", command=predict, bg="green", fg="white", font=("Arial", 12))
btn.pack(pady=20)

root.mainloop()