import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

data = {
    'CGPA': [8.5, 7.0, 6.5, 9.0, 5.5, 7.8, 8.2, 6.8, 9.2, 6.0],
    'Internships': [2, 1, 0, 3, 0, 1, 2, 1, 3, 0],
    'Projects': [3, 2, 1, 4, 1, 2, 3, 2, 4, 1],
    'AptitudeScore': [85, 70, 60, 90, 50, 75, 80, 65, 92, 55],
    'Communication': [8, 6, 5, 9, 4, 7, 8, 6, 9, 5],
    'Backlogs': [0, 1, 2, 0, 3, 1, 0, 2, 0, 3],
    'Placed': [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df.drop("Placed", axis=1)
y = df["Placed"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

def predict_placement():
    try:
        cgpa = float(entry_cgpa.get())
        internships = int(entry_intern.get())
        projects = int(entry_proj.get())
        aptitude = float(entry_apt.get())
        comm = float(entry_comm.get())
        backlogs = int(entry_back.get())

        input_data = np.array([[cgpa, internships, projects, aptitude, comm, backlogs]])
        input_scaled = scaler.transform(input_data)

        probability = model.predict_proba(input_scaled)[0][1] * 100
        probability = round(probability, 2)

        # Progress bar update
        progress['value'] = probability

        # Status Logic
        if probability >= 75:
            msg = " High Chance of Placement"
            color = "green"
        elif probability >= 50:
            msg = "⚠ Moderate Chance"
            color = "orange"
        else:
            msg = " Low Chance"
            color = "red"

        result_label.config(
            text=f"{probability}%\n{msg}",
            fg=color
        )

    except:
        messagebox.showerror("Error", "Please enter valid values")

root = tk.Tk()
root.title("AI Placement Predictor")
root.geometry("450x600")
root.configure(bg="#e6f2ff")

title = tk.Label(
    root,
    text=" Placement Predictor",
    font=("Arial", 18, "bold"),
    bg="#e6f2ff",
    fg="#003366"
)
title.pack(pady=15)

frame = tk.Frame(root, bg="#e6f2ff")
frame.pack()

def create_input(label_text):
    tk.Label(frame, text=label_text, font=("Arial", 10), bg="#e6f2ff").pack()
    entry = tk.Entry(frame, width=25, bd=2)
    entry.pack(pady=5)
    return entry

entry_cgpa = create_input("CGPA")
entry_intern = create_input("Internships")
entry_proj = create_input("Projects")
entry_apt = create_input("Aptitude Score")
entry_comm = create_input("Communication (1-10)")
entry_back = create_input("Backlogs")


tk.Button(
    root,
    text="Predict Placement",
    command=predict_placement,
    bg="#007acc",
    fg="white",
    font=("Arial", 12, "bold"),
    padx=10,
    pady=5
).pack(pady=20)

progress = ttk.Progressbar(root, length=300, mode='determinate')
progress.pack(pady=10)

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 14, "bold"),
    bg="#e6f2ff"
)
result_label.pack(pady=20)

root.mainloop()