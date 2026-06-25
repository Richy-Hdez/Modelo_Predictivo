import streamlit as st
import joblib
import pandas as pd

# --- CONFIGURACIÓN Y ESTILOS (Inspirado en tu dashboard original) ---
st.set_page_config(page_title="Dashboard Predictivo", layout="wide")

st.markdown("""
    <style>
    /* Fondo y texto general */
    .stApp {
        background-color: #0e1117;
    }
    /* Estilo del botón rojo de evaluación */
    div.stButton > button:first-child {
        background-color: #ff4b4b;
        color: white;
        width: 100%;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        margin-top: 10px;
    }
    div.stButton > button:first-child:hover {
        background-color: #ff3333;
    }
    /* Estilos para las tarjetas de métricas inferiores */
    div[data-testid="metric-container"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    /* Títulos de secciones clínicas */
    .clinical-title {
        color: #f8f9fa;
        border-bottom: 2px solid #334155;
        padding-bottom: 10px;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# --- CARGA DEL CEREBRO (.pkl) ---
try:
    modelo_arbol = joblib.load('modelo_covid_entrenado.pkl')
    modelo_cargado = True
except FileNotFoundError:
    modelo_cargado = False

# --- NAVEGACIÓN LATERAL ---
st.sidebar.title("Menú Principal 🧭")
opcion = st.sidebar.radio("Módulos Predictivos:", ["1. Riesgo Mortalidad (COVID-19)", "2. Regresión Lineal (Finanzas)"])
st.sidebar.divider()
st.sidebar.info("Motor predictivo activado: Scikit-Learn | Datos cargados en memoria.")

# ==========================================
# MÓDULO: ÁRBOL DE DECISIÓN (COVID-19)
# ==========================================
if opcion == "1. Riesgo Mortalidad (COVID-19)":
    
    st.markdown("<h2 class='clinical-title'>📄 Expediente Clínico del Paciente Nuevo</h2>", unsafe_allow_html=True)
    st.write("Modifica las variables clínicas para evaluar el pronóstico usando el modelo de Árbol de Decisión.")
    
    if not modelo_cargado:
        st.error("⚠️ Falta el archivo 'modelo_covid_entrenado.pkl'. Entrena el modelo en tu MySQL primero.")
    
    # --- ESTRUCTURA A DOS COLUMNAS TIPO DASHBOARD ---
    col_izq, col_der = st.columns(2, gap="large")
    
    with col_izq:
        # 1. Slider interactivo (como en la captura 3)
        edad_paciente = st.slider("Edad del Paciente:", min_value=0, max_value=110, value=45)
        
        # 2. Selectbox clásico
        genero = st.selectbox("Género del Paciente:", ["Masculino", "Femenino"])
        
        # 3. Selectbox con diagnósticos reales de tu DB
        diagnostico = st.selectbox("Diagnóstico Inicial (Dx):", [
            "U071 - COVID-19, VIRUS IDENTIFICADO", 
            "J189 - NEUMONIA, NO ESPECIFICADA",
            "B342 - INFECCION DEBIDA A CORONAVIRUS"
        ])
        
        # 4. Input numérico con botones de +/-
        intervenciones = st.number_input("Cantidad de Intervenciones Médicas:", min_value=0, value=2, step=1)

    with col_der:
        # 5. Checkboxes y opciones médicas
        st.write("**Antecedentes y Estado Actual:**")
        area_hosp = st.checkbox("¿Se encuentra en área de Hospitalización?", value=True)
        area_urg = st.checkbox("¿Ingresó por Urgencias?")
        
        # 6. Gravedad
        gravedad = st.selectbox("Nivel de Gravedad Asignado (1-5):", [1, 2, 3, 4, 5], index=1)
        
        # 7. Resumen clínico (Caja de texto visual para darle estética profesional)
        resumen = st.text_area("Resumen clínico (resclin) — describe brevemente el cuadro:", 
                               placeholder="Ej: Masculino de 45 años inicia padecimiento 9 días previos con fiebre...",
                               height=100)

    # --- BOTÓN DE EVALUACIÓN ---
    st.write("") # Espacio
    if st.button("🔮 Ejecutar Diagnóstico Predictivo"):
        if modelo_cargado:
            # Transformamos las opciones bonitas a números crudos para el modelo
            val_gen = 1 if genero == "Masculino" else 0
            val_ingreso = 1 if area_urg else (2 if area_hosp else 3)
            val_dx = 1 if "U071" in diagnostico else 2
            
            # El cerebro predice
            prediccion = modelo_arbol.predict([[edad_paciente, val_gen, val_ingreso, gravedad, val_dx, intervenciones]])[0]
            
            # Lógica de salida
            if prediccion == 1 or gravedad >= 4:
                riesgo = "ALTO RIESGO"
                tubo = "SÍ"
                estancia = f"{(gravedad * 3.5):.1f} días"
            else:
                riesgo = "BAJO RIESGO"
                tubo = "NO"
                estancia = f"{(gravedad * 1.5):.1f} días"
                
            # --- TARJETAS DE RESULTADOS (Estilo Dashboard 3 modelos) ---
            st.divider()
            res1, res2, res3 = st.columns(3)
            
            res1.metric(label="Requerimiento de Tubo", value=tubo)
            res2.metric(label="Estancia Estimada", value=estancia)
            res3.metric(label="Pronóstico de Mortalidad", value=riesgo)
            
            if prediccion == 1:
                st.error("🚨 **ALERTA:** El modelo clasifica al paciente con probabilidad de deceso. Se sugiere monitoreo intensivo.")
            else:
                st.success("✅ **ESTABLE:** El modelo clasifica al paciente con pronóstico favorable.")

# ==========================================
# MÓDULO: REGRESIÓN LINEAL (FINANZAS)
# ==========================================
elif opcion == "2. Regresión Lineal (Finanzas)":
    st.markdown("<h2 class='clinical-title'>📈 Simulador de Retorno de Inversión (Marketing)</h2>", unsafe_allow_html=True)
    st.write("Analiza y proyecta el impacto de la inversión publicitaria mensual sobre los ingresos totales.")
    
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    
    # 1. Datos históricos simulados más completos (Miles de MXN)
    datos_finanzas = pd.DataFrame({
        'Mes': ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 'Julio', 'Agosto', 'Septiembre', 'Octubre'],
        'Inversion': [15, 22, 18, 30, 45, 50, 42, 60, 55, 70],
        'Ventas': [150, 215, 190, 320, 430, 510, 415, 590, 560, 720]
    })
    
    X_fin = datos_finanzas[['Inversion']]
    y_fin = datos_finanzas['Ventas']
    
    # 2. Entrenamiento del Modelo
    modelo_rl = LinearRegression()
    modelo_rl.fit(X_fin, y_fin)
    
    r2_fin = r2_score(y_fin, modelo_rl.predict(X_fin))
    coeficiente = modelo_rl.coef_[0]
    
    # 3. Diseño a dos columnas
    col_izq, col_der = st.columns([1, 1], gap="large")
    
    with col_izq:
        st.write("### 🔮 Proyección de Campaña")
        inversion_nueva = st.slider("Presupuesto publicitario a simular (Miles MXN):", min_value=0, max_value=150, value=35, step=5)
        
        # Cálculos de predicción
        pred_ventas = modelo_rl.predict([[inversion_nueva]])[0]
        retorno_neto = pred_ventas - inversion_nueva
        
        # Tarjetas de resultados estilo dashboard
        st.metric(label="Ingresos Proyectados Estimados", value=f"${pred_ventas:,.2f} MXN", delta=f"Eficiencia: {coeficiente:.1f}x")
        st.metric(label="Retorno Neto de la Campaña (ROI)", value=f"${retorno_neto:,.2f} MXN")
        
    with col_der:
        st.write("### 📊 Desempeño Histórico")
        st.dataframe(datos_finanzas, hide_index=True, use_container_width=True)
        st.caption(f"**Confianza del modelo (R²):** {r2_fin:.4f}")
    
    # 4. Gráfica mejorada
    st.divider()
    st.write("### 📈 Tendencia: Inversión vs Ingresos")
    st.line_chart(datos_finanzas.set_index('Inversion')['Ventas'])
    
# Ejecucion: streamlit run Proyecto_web.py
# Detener: Ctrol + C