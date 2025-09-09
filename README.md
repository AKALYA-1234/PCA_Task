🏙️ Crime Rate Prediction App

This project predicts the Violent Crimes Per Population (ViolentCrimesPerPop) for U.S. communities using socio-economic and demographic features.
It is built with Scikit-learn for training the model and Gradio for the interactive user interface. The app is deployed on Hugging Face Spaces.

App link:https://huggingface.co/spaces/AKALYAS/communities-crime-app

App screenshot:
<img width="1570" height="708" alt="Screenshot 2025-09-09 230014" src="https://github.com/user-attachments/assets/029dc1ef-1b41-48d5-9580-dd00cab4805f" />


📊 Dataset

The dataset used is Communities and Crime (merged from multiple sources).
It contains demographic, socio-economic, law enforcement, and crime data for U.S. communities.

Source: Communities and Crime dataset

Target Variable: ViolentCrimesPerPop (rate of violent crimes per population)

Top 10 Features Used (based on PCA / importance analysis):

whitePerCap – percentage of population that is White per capita

PctBSorMore – percent of population with Bachelor’s degree or more

NumUnderPov – number of people under poverty line

agePct12t29 – percentage of population aged 12–29

OwnOccHiQuart – percentage of households in the highest ownership quartile

MalePctDivorce – percent of divorced males

NumIlleg – number of children born to never-married women

TotalPctDiv – total percent of divorced population

PersPerRentOccHous – persons per rental-occupied housing unit

PctOccupManu – percent employed in manufacturing occupations




⚙️ Training

Training Script → trained_model.py

Loads dataset (communities_combined.csv)

Selects top 10 features

Splits data into training & testing sets

Trains a Random Forest Regressor inside a Pipeline (with scaling)

Saves the trained pipeline as model.pkl

Saved Model → model.pkl

Contains the preprocessing + trained model

Used by app.py for predictions



🎨 Gradio App

The interactive app is built with Gradio Blocks (app.py):

Users enter values for the 10 selected features.

The model predicts the Violent Crimes Per Population.

The UI has Submit and Clear buttons, styled for easy use.

Example Output:
Predicted Violent Crimes Per Pop: 0.199




📂 Project Structure:

communities-crime-app/
│── app.py               # Gradio frontend
│── trained_model.py     # Training script
│── model.pkl            # Saved trained model
│── requirements.txt     # Dependencies
│── README.md            # Project documentation


🚀 Running Locally

Install requirements:

pip install -r requirements.txt


Train the model (creates model.pkl):

python trained_model.py


Run the app:

python app.py


Open the browser at http://127.0.0.1:7860


🌐 Deployment

This app is deployed on Hugging Face Spaces.
Simply push updates to your repository — Spaces will rebuild automatically and update the hosted app.


✨ Enjoy exploring crime rate predictions with interactive ML!

Visualizations:

Distribution of Violent Crimes Per Population:

<img width="695" height="470" alt="image" src="https://github.com/user-attachments/assets/1ceb5ddd-44b0-4bb0-8811-7076fb817f5a" />


Top Correlated Features with ViolentCrimesPerPop:

<img width="813" height="528" alt="image" src="https://github.com/user-attachments/assets/b0420251-aaf7-4037-a41d-d0afdbeab5ae" />

Distrbution:

<img width="1790" height="1990" alt="image" src="https://github.com/user-attachments/assets/d069368e-8b6c-4819-a2a1-aa49f25b2c01" />


<img width="1790" height="1990" alt="image" src="https://github.com/user-attachments/assets/3bf13862-5626-4113-a0e6-1f5f3183db66" />

PCA (2 Components) - Top Features:

<img width="671" height="547" alt="image" src="https://github.com/user-attachments/assets/9f189a6b-f6f5-431e-ba90-664178dfdf80" />

PCA (3 Components) - Top Features:

<img width="756" height="666" alt="image" src="https://github.com/user-attachments/assets/409eac0c-cf3a-4abd-9e96-652c24d4f1ff" />

Cumulative Explained Variance (First 10 PCs):

<img width="691" height="470" alt="image" src="https://github.com/user-attachments/assets/fdead083-1072-4050-9370-58793061902a" />
