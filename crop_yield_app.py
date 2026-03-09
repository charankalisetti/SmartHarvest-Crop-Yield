import streamlit as st
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

from PIL import Image
try:
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
    from tensorflow.keras.models import Model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="SmartHarvest", page_icon="🌾", layout="wide")

# Custom UI styling (Olive Green & White Professional Theme)
st.markdown("""
<style>
    /* Global Background and Text */
    .stApp {
        background-color: #f7f9f2;
        color: #2c3e1e;
    }
    
    /* Headings and Titles */
    h1, h2, h3, .st-emotion-cache-10trblm {
        color: #4a5d23 !important; 
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif, 'Inter';
    }
    
    /* Button enhancements */
    div.stButton > button {
        background-color: #556b2f !important;
        color: #f7f9f2 !important;
        border-radius: 6px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    div.stButton > button:hover {
        background-color: #6b8e23 !important;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2) !important;
        transform: translateY(-1px) !important;
    }
    
    /* Input field styling */
    div[data-testid="stNumberInput"] input, 
    div[data-testid="stTextInput"] input, 
    div[data-baseweb="select"] > div {
        border-radius: 6px !important;
        border: 1px solid #c8d3c5 !important;
        background-color: #ffffff !important;
    }
    
    div[data-testid="stNumberInput"] input:focus, 
    div[data-testid="stTextInput"] input:focus, 
    div[data-baseweb="select"] > div:focus-within {
        border: 1px solid #556b2f !important;
        box-shadow: 0 0 0 1px #556b2f !important;
    }

    /* DataFrame styling overrides */
    div[data-testid="stDataFrame"] {
        border: 1px solid #c8d3c5;
        border-radius: 8px;
        overflow: hidden;
        background-color: #ffffff;
    }
    
    /* File uploader */
    div[data-testid="stFileUploader"] > section {
        border-radius: 8px !important;
        border: 2px dashed #aabfa5 !important;
        background-color: #eef2e6 !important;
    }
    
    div[data-testid="stFileUploader"] > section:hover {
        border-color: #556b2f !important;
        background-color: #e3efdb !important;
    }

    /* Adjust main padding */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🌾 Smart Agriculture Assistant")


# --------------------------------------------------
# CACHE DATASET
# --------------------------------------------------
@st.cache_data
def generate_dataset():

    crops = [
        "Rice","Wheat","Maize","Bajra","Jowar","Ragi","Barley",
        "Chickpea","Soybean","Groundnut","Mustard","Cotton",
        "Sugarcane","Mango","Banana","Potato","Tomato"
    ]

    soils = ["Clay","Sandy","Loamy","Black","Red","Alluvial"]

    data = []

    for _ in range(3000):

        crop = random.choice(crops)
        soil = random.choice(soils)

        K = random.randint(80,300)
        Ca = random.randint(500,40000)
        Mg = random.randint(1000,16000)
        Na = random.uniform(0,8)
        P = random.randint(50,2500)
        S = random.randint(50,2500)
        Fe = random.randint(4000,60000)
        Zn = random.randint(5,300)
        Mn = random.randint(100,12000)
        B = random.randint(2,200)

        base = 4
        if crop=="Sugarcane": base=6

        yld = (
            base +
            0.015*K +
            0.0004*Ca +
            0.001*Mg -
            0.4*Na +
            0.008*P +
            0.004*S +
            0.00005*Fe +
            0.015*Zn
        )/10

        yld = max(1, min(yld,12))

        data.append([crop,soil,K,Ca,Mg,Na,P,S,Fe,Zn,Mn,B,yld])


    cols = ["Crop","Soil","K","Ca","Mg","Na","P","S","Fe","Zn","Mn","B","Yield"]

    return pd.DataFrame(data, columns=cols)


# --------------------------------------------------
# CACHE MODEL TRAINING
# --------------------------------------------------
@st.cache_resource
def train_models():

    df = generate_dataset()

    crop_enc = LabelEncoder()
    soil_enc = LabelEncoder()

    df["Crop"] = crop_enc.fit_transform(df["Crop"])
    df["Soil"] = soil_enc.fit_transform(df["Soil"])

    X = df.drop("Yield",axis=1)
    y = df["Yield"]

    Xtr,Xte,ytr,yte = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    models = {
        "Linear":LinearRegression(),
        "Tree":DecisionTreeRegressor(random_state=42),
        "Forest":RandomForestRegressor(n_estimators=200,random_state=42)
    }

    scores = {}
    metrics = []

    for name,m in models.items():

        m.fit(Xtr,ytr)
        pred = m.predict(Xte)

        mae = mean_absolute_error(yte,pred)
        rmse = np.sqrt(mean_squared_error(yte,pred))
        r2 = r2_score(yte,pred)

        cv = cross_val_score(m,X,y,cv=5).mean()

        scores[name]=r2
        metrics.append([name,mae,rmse,r2,cv])


    best = max(scores,key=scores.get)

    return models[best], best, metrics, crop_enc, soil_enc, X


# --------------------------------------------------
# CACHE LEAF MODEL
# --------------------------------------------------
@st.cache_resource
def load_leaf_model():

    classes = ["Healthy","Leaf Blight","Powdery Mildew","Leaf Spot"]

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224,224,3)
    )

    x = base.output
    x = GlobalAveragePooling2D()(x)
    out = Dense(len(classes),activation="softmax")(x)

    model = Model(base.input,out)

    for layer in base.layers:
        layer.trainable=False

    return model, classes


def predict_leaf(img,model,classes):

    img = Image.open(img).resize((224,224))
    arr = np.array(img)
    arr = np.expand_dims(arr,0)

    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)

    pred = model.predict(arr)

    return classes[np.argmax(pred)], np.max(pred)*100


# --------------------------------------------------
# LOAD TRAINED MODEL (ONCE)
# --------------------------------------------------
best_model, best_name, metrics, crop_enc, soil_enc, X = train_models()


# ==================================================
# MAIN LAYOUT (Horizontal Input Panel -> Full width Analysis Panel)
# ==================================================

st.header("📥 Input Panel")

# Row 1: Location & Crop Details
col1, col2, col3, col4 = st.columns(4)

with col1:
    state = st.text_input("State")
with col2:
    city = st.text_input("City")
with col3:
    crop = st.selectbox("Crop", crop_enc.classes_)
with col4:
    soil = st.selectbox("Soil Type", soil_enc.classes_)

# Row 2: Nutrients (10 Nutrients -> 2 rows of 5)
st.subheader("🧪 Nutrients")
n_col1, n_col2, n_col3, n_col4, n_col5 = st.columns(5)

with n_col1:
    K = st.number_input("Potassium (K)", 80, 300, 80)
    S = st.number_input("Sulfur (S)", 50, 2500, 50)
with n_col2:
    Ca = st.number_input("Calcium (Ca)", 500, 40000, 500)
    Fe = st.number_input("Iron (Fe)", 4000, 60000, 4000)
with n_col3:
    Mg = st.number_input("Magnesium (Mg)", 1000, 16000, 1000)
    Zn = st.number_input("Zinc (Zn)", 5, 300, 5)
with n_col4:
    Na = st.number_input("Sodium (Na)", 0.01, 8.0, 0.01)
    Mn = st.number_input("Manganese (Mn)", 100, 12000, 100)
with n_col5:
    P = st.number_input("Phosphorus (P)", 50, 2500, 50)
    B = st.number_input("Boron (B)", 2, 200, 2)


# Row 3: Leaf Image & Predict Button
st.subheader("🌿 Leaf Image Analysis")
img_col, btn_col = st.columns([3, 1])

with img_col:
    image = st.file_uploader(
        "Upload Leaf Image (Optional)",
        type=["jpg", "png", "jpeg"]
    )

with btn_col:
    st.markdown("<br><br>", unsafe_allow_html=True) # Spacer to align button
    predict_btn = st.button("🚀 Predict & Analyze", use_container_width=True)


st.markdown("---") # Visual separator between inputs and analysis


# ==================================================
# ANALYSIS PANEL (Full Width)
# ==================================================
st.header("📊 Analysis Panel")

if predict_btn:

    enc_crop = crop_enc.transform([crop])[0]
    enc_soil = soil_enc.transform([soil])[0]

    input_data = {
        "Crop":enc_crop,
        "Soil":enc_soil,
        "K":K,"Ca":Ca,"Mg":Mg,"Na":Na,
        "P":P,"S":S,"Fe":Fe,"Zn":Zn,
        "Mn":Mn,"B":B
    }

    df_in = pd.DataFrame([input_data])

    before = best_model.predict(df_in)[0]


    # ---------------- Performance ----------------
    st.subheader("📈 Model Performance")

    met_df = pd.DataFrame(
        metrics,
        columns=["Model","MAE","RMSE","R2","CV"]
    )

    st.dataframe(met_df, use_container_width=True)

    st.success(f"Best Model: {best_name}")


    # ---------------- Advisory ----------------
    means = X.mean()

    fixes=[]
    new_data=input_data.copy()

    for n in ["K","Ca","Mg","P","S","Zn","B"]:

        if input_data[n] < means[n]:

            fixes.append(
                f"{n} LOW → Increase to {round(means[n],1)}"
            )

            new_data[n]=means[n]


    df_new = pd.DataFrame([new_data])

    after = best_model.predict(df_new)[0]

    improve = ((after-before)/max(before,0.1))*100


    # ---------------- Report ----------------
    st.subheader("📋 Advisory Report")

    st.write("State:",state)
    st.write("City:",city)

    st.write("Crop:",crop)
    st.write("Soil:",soil)

    st.markdown("<br>", unsafe_allow_html=True)
    if fixes:
        st.markdown("### ⚠️ Action Required:")
        
        # Create columns for a grid layout of actionable items
        cols = st.columns(3)
        col_idx = 0
        
        for f in fixes:
            nutrient = f.split(" LOW")[0]
            target = f.split("Increase to ")[1]
            
            with cols[col_idx % 3]:
                st.markdown(
                    f"""
                    <div style="
                        background-color: #fff1f0;
                        border-left: 5px solid #ff4b4b;
                        padding: 15px;
                        border-radius: 6px;
                        margin-bottom: 10px;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                    ">
                        <h4 style="color:#ff4b4b; margin-top:0; margin-bottom:5px;">{nutrient} is Low</h4>
                        <p style="margin:0; font-size:14px; color:#333;">Recommended target: <b>{target}</b></p>
                        <p style="margin:0; font-size:12px; color:#666; margin-top:5px;">Status: <span style="color:#e23636;">Critical Action Required</span></p>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )
            col_idx += 1
            
    else:
        st.markdown(
            """
            <div style="
                background-color: #f0faf0;
                border-left: 5px solid #556b2f;
                padding: 20px;
                border-radius: 6px;
                margin-bottom: 15px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.05);
            ">
                <h3 style="color:#556b2f; margin-top:0; margin-bottom:5px;">✅ Optimal Conditions!</h3>
                <p style="margin:0; color:#4a5d23;">All nutrient levels are within the perfect range for {crop} in {soil} soil.</p>
            </div>
            """, 
            unsafe_allow_html=True
        )

    st.markdown("<br><hr>", unsafe_allow_html=True)
    
    # Display Yield impact in an attractive Metric row instead of plain text
    st.subheader("🌾 Expected Yield Impact")
    
    ym1, ym2, ym3 = st.columns(3)
    ym1.metric(label="Current Estimated Yield", value=f"{round(before, 2)} t/ha")
    ym2.metric(label="Potential Yield After Fixes", value=f"{round(after, 2)} t/ha", delta=f"+{round(after - before, 2)} t/ha")
    
    color = "normal" if improve > 0 else "off"
    ym3.metric(label="Percent Improvement", value=f"{round(improve, 2)}%", delta=f"{round(improve, 2)}%", delta_color=color)


    # ---------------- Graph ----------------
    st.subheader("📊 Yield Comparison")

    fig,ax = plt.subplots(figsize=(8,4)) # Adjusted figure size for wide layout

    ax.bar(
        ["Before","After"],
        [before,after],
        color=["#c8d3c5", "#556b2f"] # Colored bars to match theme
    )

    ax.set_ylabel("Tons/Hectare", color="#2c3e1e")
    ax.tick_params(axis='x', colors='#2c3e1e')
    ax.tick_params(axis='y', colors='#2c3e1e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#c8d3c5')
    
    fig.patch.set_facecolor('#f7f9f2') # Match app background
    ax.set_facecolor('#f7f9f2')

    st.pyplot(fig)


    # ---------------- Leaf Detection ----------------
    if image:

        st.subheader("🌿 Leaf Disease Report")

        if not TF_AVAILABLE:
            st.error("TensorFlow is not installed in this environment. Leaf disease detection cannot run. Please downgrade to Python 3.12 or earlier to install TensorFlow.")
        else:
            model,classes = load_leaf_model()
            
            l_col1, l_col2 = st.columns([1,2]) # Use columns to display image beside results
            
            with l_col1:
                st.image(image,width=250)
            
            with l_col2:
                disease,conf = predict_leaf(image,model,classes)

                st.write("Disease:",disease)
                st.write("Confidence:",round(conf,2),"%")


                if disease!="Healthy":
                    st.error("⚠ Disease Detected")
                    st.write("Suggested Fungicide: Carbendazim")
                else:
                    st.success("Healthy Leaf")


    else:
        st.info("Upload leaf image for disease detection")


else:
    st.info("👈 Enter details above and click Predict")