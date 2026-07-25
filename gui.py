import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib

# Load trained model
model = joblib.load("heart_model.pkl")

# Main Window
root = tk.Tk()
root.title("Heart Disease Classifier")
root.state("zoomed")
root.configure(bg="#EAF6FF")
root.resizable(False, False)

# Header
header = tk.Frame(root, bg="#0D47A1", height=90)
header.pack(fill="x")

title = tk.Label(
    header,
    text="❤️ Heart Disease Classifier",
    bg="#0D47A1",
    fg="white",
    font=("Segoe UI", 22, "bold")
)
title.pack(pady=(12,0))

subtitle = tk.Label(
    header,
    text="AI Powered Cardiac Risk Prediction",
    bg="#0D47A1",
    fg="#D6EAF8",
    font=("Segoe UI",10)
)
subtitle.pack()

# Patient Information Frame
frame = tk.Frame(root, bg="white", bd=3, relief="ridge")
frame.pack(padx=25, pady=20)

# Age
tk.Label(frame, text="Age", bg="white", font=("Segoe UI",11,"bold")).grid(row=0,column=0,padx=15,pady=12,sticky="w")
age_entry = tk.Entry(frame, width=28, font=("Segoe UI",11), justify="center", relief="groove")
age_entry.grid(row=0,column=1,padx=15)

# Blood Pressure
tk.Label(frame, text="Blood Pressure", bg="white", font=("Segoe UI",11,"bold")).grid(row=1,column=0,padx=15,pady=12,sticky="w")
bp_entry = tk.Entry(frame, width=28, font=("Segoe UI",11), justify="center", relief="groove")
bp_entry.grid(row=1,column=1,padx=15)

# Cholesterol
tk.Label(frame, text="Cholesterol", bg="white", font=("Segoe UI",11,"bold")).grid(row=2,column=0,padx=15,pady=12,sticky="w")
chol_entry = tk.Entry(frame, width=28, font=("Segoe UI",11), justify="center", relief="groove")
chol_entry.grid(row=2,column=1,padx=15)

# Heart Rate
tk.Label(frame, text="Heart Rate", bg="white", font=("Segoe UI",11,"bold")).grid(row=3,column=0,padx=15,pady=12,sticky="w")
hr_entry = tk.Entry(frame, width=28, font=("Segoe UI",11), justify="center", relief="groove")
hr_entry.grid(row=3,column=1,padx=15)

# Result Box
result = tk.Label(
    root,
    text="🩺 Enter patient details and click Predict",
    bg="white",
    fg="#2C3E50",
    width=48,
    height=11,
    relief="solid",
    bd=2,
    justify="left",
    anchor="nw",
    padx=15,
    pady=15,
    font=("Segoe UI",11,"bold")
)
result.pack(pady=15)
# -------------------------
# Predict Function
# -------------------------
def predict():
    try:
        age = int(age_entry.get())
        bp = int(bp_entry.get())
        chol = int(chol_entry.get())
        hr = int(hr_entry.get())

        # Create DataFrame
        data = pd.DataFrame({
            "Age": [age],
            "BP": [bp],
            "Cholesterol": [chol],
            "HeartRate": [hr]
        })

        # Predict
        prediction = model.predict(data)

        if prediction[0] == 1:
            result.config(
                text="""
🔴 HEART DISEASE RISK REPORT

Status : HIGH RISK

✔ Consult a Cardiologist
✔ Regular Exercise
✔ Healthy Diet
✔ Monitor Blood Pressure
✔ Routine Medical Checkups
""",
                fg="#C62828",
                bg="#FFF3F3"
            )

        else:
            result.config(
                text="""
🟢 HEART DISEASE RISK REPORT

Status : LOW RISK

✔ Healthy Lifestyle
✔ Balanced Diet
✔ Daily Exercise
✔ Annual Health Checkup
""",
                fg="#2E7D32",
                bg="#F1FFF1"
            )

    except ValueError:
        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numeric values."
        )

# -------------------------
# Clear Function
# -------------------------
def clear():
    age_entry.delete(0, tk.END)
    bp_entry.delete(0, tk.END)
    chol_entry.delete(0, tk.END)
    hr_entry.delete(0, tk.END)

    result.config(
        text="🩺 Enter patient details and click Predict",
        fg="#2C3E50",
        bg="white"
    )

# -------------------------
# Button Frame
# -------------------------
button_frame = tk.Frame(root, bg="#EAF6FF")
button_frame.pack(pady=15)

# Predict Button
predict_btn = tk.Button(
    button_frame,
    text="🩺 Predict",
    bg="#19D2A7",
    fg="white",
    font=("Segoe UI", 11, "bold"),
    width=12,
    cursor="hand2",
    command=predict
)
predict_btn.grid(row=0, column=0, padx=10)

# Clear Button
clear_btn = tk.Button(
    button_frame,
    text="🧹 Clear",
    bg="#25C4F9",
    fg="white",
    font=("Segoe UI", 11, "bold"),
    width=12,
    cursor="hand2",
    command=clear
)
clear_btn.grid(row=0, column=1, padx=10)

# Exit Button
exit_btn = tk.Button(
    button_frame,
    text="❌ Exit",
    bg="#D32F2F",
    fg="white",
    font=("Segoe UI", 11, "bold"),
    width=12,
    cursor="hand2",
    command=root.destroy
)
exit_btn.grid(row=0, column=2, padx=10)

# -------------------------
# Footer
# -------------------------
footer = tk.Label(
    root,
    text="Heart Disease Classifier | Random Forest | Python",
    bg="#EAF6FF",
    fg="gray",
    font=("Segoe UI", 10)
)
footer.pack(side="bottom", pady=15)

# -------------------------
# Run Application
# -------------------------
root.mainloop()