import streamlit as st 
import pandas as pd
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

file = r"C:\Users\LENOVO\OneDrive\Desktop\PROJECT-ML\Breast_Cancer_Predictor\stream-lit\data (1).csv"

st.title("Breast Cancer Diagnosis")
st.write("Please connect this app to your cytology lab to help diagnose breast cancer from your tissue sample. This app predicts using a machinelearning model whether a breast mass is benign or malignant based on the " \
"measurements it receives from your cytosis lab . You can also update the measurements by hand using the slider in the sidebar.")


try:
    df= pd.read_csv(file)
    df=df.drop(['id','Unnamed: 32'],axis=1)
    df['diagnosis']=df["diagnosis"].map({"M":1,"B":0})
    df.fillna(df.select_dtypes(include=['number']).median(), inplace=True)
    

    st.sidebar.title("Maesurements:")
    slider_labels = [
        ("Radius (mean)", "radius_mean"),
        ("Texture (mean)", "texture_mean"),
        ("Perimeter (mean)", "perimeter_mean"),
        ("Area (mean)", "area_mean"),
        ("Smoothness (mean)", "smoothness_mean"),
        ("Compactness (mean)", "compactness_mean"),
        ("Concavity (mean)", "concavity_mean"),
        ("Concave points (mean)", "concave points_mean"),
        ("Symmetry (mean)", "symmetry_mean"),
        ("Fractal dimension (mean)", "fractal_dimension_mean"),
        ("Radius (se)", "radius_se"),
        ("Texture (se)", "texture_se"),
        ("Perimeter (se)", "perimeter_se"),
        ("Area (se)", "area_se"),
        ("Smoothness (se)", "smoothness_se"),
        ("Compactness (se)", "compactness_se"),
        ("Concavity (se)", "concavity_se"),
        ("Concave points (se)", "concave points_se"),
        ("Symmetry (se)", "symmetry_se"),
        ("Fractal dimension (se)", "fractal_dimension_se"),
        ("Radius (worst)", "radius_worst"),
        ("Texture (worst)", "texture_worst"),
        ("Perimeter (worst)", "perimeter_worst"),
        ("Area (worst)", "area_worst"),
        ("Smoothness (worst)", "smoothness_worst"),
        ("Compactness (worst)", "compactness_worst"),
        ("Concavity (worst)", "concavity_worst"),
        ("Concave points (worst)", "concave points_worst"),
        ("Symmetry (worst)", "symmetry_worst"),
        ("Fractal dimension (worst)", "fractal_dimension_worst"),
    ]

    input_dict={}

    for label,key in slider_labels:
        input_dict[key]=st.sidebar.slider(
            label,min_value=float(0),
            max_value=float(df[key].max()),
            value=float(df[key].mean())
        )

    col1,col2 = st.columns([4,1])

    scaler=StandardScaler()
    
    X=df.drop(['diagnosis'],axis=1)
    y=df['diagnosis']

    X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.1)

    model=LogisticRegression(max_iter=1000)
    model.fit(X_train,y_train)

    def get_scaled_values(input_dict):
        data=df
        X=data.drop(['diagnosis'],axis=1)
        scaled_dict={}

        for key,value in input_dict.items():
            max_val = X[key].max()
            min_val = X[key].min()
            scaled_value=(value-min_val)/(max_val - min_val)
            scaled_dict[key]=scaled_value
        return scaled_dict
    
    def get_radar_chart(input_data):
        input_data=get_scaled_values(input_data)

        categories=['Radius', 'Texture', 'Perimeter', 'Area', 
                'Smoothness', 'Compactness', 
                'Concavity', 'Concave Points',
                'Symmetry', 'Fractal Dimension']
        fig=go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=[
               input_data['radius_mean'], input_data['texture_mean'], input_data['perimeter_mean'],
          input_data['area_mean'], input_data['smoothness_mean'], input_data['compactness_mean'],
          input_data['concavity_mean'], input_data['concave points_mean'], input_data['symmetry_mean'],
          input_data['fractal_dimension_mean']  
            ],
            theta=categories,
            fill='toself',
            name='Mean Value'
        ))
        fig.add_trace(go.Scatterpolar(
            r=[
          input_data['radius_se'], input_data['texture_se'], input_data['perimeter_se'], input_data['area_se'],
          input_data['smoothness_se'], input_data['compactness_se'], input_data['concavity_se'],
          input_data['concave points_se'], input_data['symmetry_se'],input_data['fractal_dimension_se']
        ],
        theta=categories,
        fill='toself',
        name='Standard Error'
        ))
        fig.add_trace(go.Scatterpolar(
        r=[
          input_data['radius_worst'], input_data['texture_worst'], input_data['perimeter_worst'],
          input_data['area_worst'], input_data['smoothness_worst'], input_data['compactness_worst'],
          input_data['concavity_worst'], input_data['concave points_worst'], input_data['symmetry_worst'],
          input_data['fractal_dimension_worst']
        ],
        theta=categories,
        fill='toself',
        name='Worst Value'
        ))
        fig.update_layout(
        polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 1]
        )),
        showlegend=True
        )
    
        return fig
    def add_prediction(input_data):
        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]  

        benign_proba=probabilities[0]
        malignant_proba=probabilities[1]
       
        return prediction,benign_proba,malignant_proba


    with col1:
        st.subheader("The Overall Dimensions of the Breast")
        input_data=get_scaled_values(input_dict)
        radar_chart=get_radar_chart(input_data)
        st.plotly_chart(radar_chart)
    with col2:
        st.subheader("Cell Cluster Prediction")
       
        prediction, benign_proba, malignant_proba=add_prediction(input_dict)

        if(malignant_proba > benign_proba):
            st.button("Malignant")
        else:
            st.button("Benign")

        if prediction == 0:
            st.success("🟢 Benign")
        else:
            st.error("🔴 Malignant")
        
        st.write(f"Benign Probability: {benign_proba:.2f}")
        st.write(f"Malignant Probability: {malignant_proba:.2f}")

except Exception as e:
    st.error(f"An error occurred: {e}")

