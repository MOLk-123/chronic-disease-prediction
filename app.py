import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import plotly.express as px
from streamlit_option_menu import option_menu

# Charger le modèle
model = pickle.load(open("diabetes_model.pkl", "rb"))

# Charger le dataset
df = pd.read_csv("diabetes.csv")
df = df.drop(columns=["Insulin"])  # Supprimer la colonne Insulin

# Configuration de la page
st.set_page_config(page_title="Détection de Diabète", layout="wide")

# Barre de navigation
with st.sidebar:
    selected = option_menu(
        "Menu Principal",
        ["Accueil", "Prédiction", "Dataset", "À propos"],
        icons=["house", "activity", "database", "info-circle"],
        menu_icon="cast",
        default_index=0,
    )

# 1. Page d'accueil
if selected == "Accueil":
    st.title("🩺 Détection de Diabète - Dataset Pima Indians")
    st.image("Diabeteicone.png", caption="Détection de Diabète", use_column_width=True)
    st.write(
        """
        Cette application utilise un modèle de machine learning pour prédire la probabilité 
        qu'un patient soit diabétique en se basant sur les données médicales fournies. 
        Naviguez via le menu latéral pour explorer.
        """
    )
    st.balloons()

# 2. Page de prédiction
elif selected == "Prédiction":
    st.header("Prédiction du Diabète")
    
    # Fonction pour recueillir les entrées utilisateur
    def user_input_features():
        pregnancies = st.number_input("Nombre de grossesses", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Concentration de glucose", min_value=0, max_value=200, value=120)
        blood_pressure = st.number_input("Pression sanguine (mm Hg)", min_value=0, max_value=122, value=70)
        skin_thickness = st.number_input("Épaisseur de la peau (mm)", min_value=0, max_value=100, value=20)
        bmi = st.number_input("Indice de masse corporelle (BMI)", min_value=0.0, max_value=70.0, value=25.0)
        dpf = st.number_input("Fonction d'hérédité du diabète (DPF)", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Âge", min_value=1, max_value=120, value=25)
        data = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
        }
        return pd.DataFrame([data])
    
    user_data = user_input_features()
    
    # Afficher les données utilisateur
    st.subheader("Données utilisateur")
    st.write(user_data)

    # Prédiction
    if st.button("Prédire"):
        prediction = model.predict(user_data)
        result = "Diabétique" if prediction[0] == 1 else "Non-Diabétique"
        st.subheader("Résultat")
        st.success(f"Le patient est : {result}")

# 3. Page du dataset
elif selected == "Dataset":
    st.header("Exploration du Dataset")
    
    # Afficher les données
    if st.checkbox("Afficher le dataset"):
        st.subheader("Dataset (sans la colonne Insulin)")
        st.write(df)
    
    # Ajouter un graphique interactif
    st.subheader("Visualisation des données")
    fig = px.histogram(df, x="Glucose", nbins=20, title="Distribution des Glucoses")
    st.plotly_chart(fig)
    
    # Afficher un autre graphique avec Matplotlib
    st.subheader("Distribution des Pressions Sanguines")
    fig, ax = plt.subplots()
    ax.hist(df["BloodPressure"], bins=20, color="skyblue", edgecolor="black")
    st.pyplot(fig)

# 4. Page "À propos"
elif selected == "À propos":
    st.header("À propos de l'Application")
    st.write(
        """
        Cette application a été développée pour détecter le diabète en se basant sur 
        un dataset médical appelé "Pima Indians Diabetes Dataset". L'application utilise :
        
        - **Streamlit** pour l'interface utilisateur.
        - **Scikit-learn** pour le modèle de machine learning.
        - **Plotly** et **Matplotlib** pour la visualisation des données.
        
        **Auteur** : [Votre Nom]
        """
    )
