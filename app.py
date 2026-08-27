
import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import PolynomialFeatures

def main():
    st.set_page_config(page_title="Predicción de Precios de Viviendas en California", layout="centered")
    st.title("🏘️ Predicción de Precios de Viviendas en California")
    st.write("Ingrese las características de la casa para predecir su valor.")

    try:
        scaler = joblib.load('minmax_scaler.joblib')
        poly_model_3 = joblib.load('poly_model_3.joblib')

        # Recreate PolynomialFeatures with the same degree (3)
        # It's important that the transformer is initialized with the same parameters as during training.
        poly_features_3_transformer = PolynomialFeatures(degree=3, include_bias=False)

        # To properly transform new data, the transformer needs to know the original feature set.
        # We'll use a dummy DataFrame with the expected column names to fit the transformer.
        feature_columns = ['MedInc', 'AveRooms', 'AveBedrms', 'AveOccup', 'Latitude']
        dummy_df = pd.DataFrame(columns=feature_columns)
        poly_features_3_transformer.fit(dummy_df)

        with st.form("prediction_form"):
            st.subheader("Características de la Vivienda")
            med_inc = st.slider("Ingreso Medio (MedInc)", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
            ave_rooms = st.slider("Promedio de Habitaciones (AveRooms)", min_value=0.0, max_value=15.0, value=5.0, step=0.1)
            ave_bedrms = st.slider("Promedio de Dormitorios (AveBedrms)", min_value=0.0, max_value=5.0, value=1.0, step=0.01)
            ave_occup = st.slider("Ocupación Promedio (AveOccup)", min_value=0.0, max_value=10.0, value=2.5, step=0.1)
            latitude = st.slider("Latitud (Latitude)", min_value=32.0, max_value=42.0, value=34.0, step=0.1)

            submitted = st.form_submit_button("Predecir Valor")

            if submitted:
                new_house_features = pd.DataFrame({
                    'MedInc': [med_inc],
                    'AveRooms': [ave_rooms],
                    'AveBedrms': [ave_bedrms],
                    'AveOccup': [ave_occup],
                    'Latitude': [latitude],
                })

                new_house_scaled = scaler.transform(new_house_features)
                new_house_scaled_df = pd.DataFrame(new_house_scaled, columns=feature_columns)

                new_house_poly_3 = poly_features_3_transformer.transform(new_house_scaled_df)

                predicted_value = poly_model_3.predict(new_house_poly_3)[0]
                predicted_value_usd = predicted_value * 100000

                st.success(f"El valor medio de vivienda predicho es: ${predicted_value_usd:,.2f}")

    except FileNotFoundError:
        st.error("Error: Los archivos del modelo ('minmax_scaler.joblib' o 'poly_model_3.joblib') no se encontraron.")
        st.info("Asegúrate de haber ejecutado los pasos de entrenamiento del modelo y serialización.")
    except Exception as e:
        st.error(f"Ocurrió un error: {e}")

if __name__ == "__main__":
    main()
