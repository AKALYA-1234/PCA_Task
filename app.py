# app.py

import gradio as gr
import joblib
import pandas as pd

# 1. Load trained model (generated from trained_model.py)
model = joblib.load("model.pkl")

# 2. Top 10 PCA-selected features (must match trained_model.py)
top_features = [
    "whitePerCap",
    "PctBSorMore",
    "NumUnderPov",
    "agePct12t29",
    "OwnOccHiQuart",
    "MalePctDivorce",
    "NumIlleg",
    "TotalPctDiv",
    "PersPerRentOccHous",
    "PctOccupManu"
]

# 3. Prediction function
def predict_crime_rate(whitePerCap, PctBSorMore, NumUnderPov, agePct12t29,
                       OwnOccHiQuart, MalePctDivorce, NumIlleg, TotalPctDiv,
                       PersPerRentOccHous, PctOccupManu):

    # Put user inputs into DataFrame
    input_data = pd.DataFrame([[
        whitePerCap, PctBSorMore, NumUnderPov, agePct12t29,
        OwnOccHiQuart, MalePctDivorce, NumIlleg, TotalPctDiv,
        PersPerRentOccHous, PctOccupManu
    ]], columns=top_features)

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Return formatted output
    return f"Predicted Violent Crimes Per Pop: {prediction:.3f}"

# 4. Gradio UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("<h1 style='text-align:center;'>Crime Rate Prediction App</h1>")
    gr.Markdown("Enter values for the top 10 features. The trained model predicts **ViolentCrimesPerPop**.")

    with gr.Row():
        with gr.Column():
            whitePerCap = gr.Number(label="whitePerCap", value=0.40)
            PctBSorMore = gr.Number(label="PctBSorMore", value=0.31)
            NumUnderPov = gr.Number(label="NumUnderPov", value=0.01)
            agePct12t29 = gr.Number(label="agePct12t29", value=0.50)
            OwnOccHiQuart = gr.Number(label="OwnOccHiQuart", value=0.19)
            MalePctDivorce = gr.Number(label="MalePctDivorce", value=0.34)
            NumIlleg = gr.Number(label="NumIlleg", value=0.03)
            TotalPctDiv = gr.Number(label="TotalPctDiv", value=0.44)
            PersPerRentOccHous = gr.Number(label="PersPerRentOccHous", value=1.0)
            PctOccupManu = gr.Number(label="PctOccupManu", value=0.37)

            submit_btn = gr.Button("Submit", variant="primary")
            clear_btn = gr.Button("Clear")

        with gr.Column():
            output = gr.Textbox(label="Output")

    # 5. Link buttons to function
    submit_btn.click(
        fn=predict_crime_rate,
        inputs=[whitePerCap, PctBSorMore, NumUnderPov, agePct12t29,
                OwnOccHiQuart, MalePctDivorce, NumIlleg, TotalPctDiv,
                PersPerRentOccHous, PctOccupManu],
        outputs=output
    )

    clear_btn.click(
        fn=lambda: ("", "", "", "", "", "", "", "", "", ""),
        inputs=[],
        outputs=[whitePerCap, PctBSorMore, NumUnderPov, agePct12t29,
                 OwnOccHiQuart, MalePctDivorce, NumIlleg, TotalPctDiv,
                 PersPerRentOccHous, PctOccupManu]
    )

# 6. Launch app
demo.launch()
