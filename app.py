import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
)

st.set_page_config(page_title="Student Performance Prediction", layout="wide")

st.title("Student Performance Prediction System")
st.markdown("تطبيق تنبؤ بأداء الطلاب ومقارنة موديلات التعلم الآلي (Classification & Regression)")

@st.cache_resource
def load_and_train():
    # 1. Load original datasets directly
    mat_df = pd.read_csv("student-mat.csv", sep=";")
    por_df = pd.read_csv("student-por.csv", sep=";")
    mat_df["subject"] = "Math"
    por_df["subject"] = "Portuguese"
    df = pd.concat([mat_df, por_df], ignore_index=True)

    # 2. Clean text/categorical columns and create target
    cat_cols_all = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols_all:
        df[col] = df[col].str.strip().str.lower()

    def grade_to_level(g):
        if g < 10:
            return "low"
        elif g <= 13:
            return "medium"
        else:
            return "high"

    df["performance_level"] = df["G3"].apply(grade_to_level)

    # 3. Preprocessing
    feature_df = df.drop(columns=["G3", "performance_level"])
    cat_cols = feature_df.select_dtypes(include=["object"]).columns.tolist()
    X = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True)
    y_clf = df["performance_level"]
    y_reg = df["G3"]

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    scaler_c = StandardScaler()
    X_train_c_scaled = scaler_c.fit_transform(X_train_c)
    X_test_c_scaled = scaler_c.transform(X_test_c)

    scaler_r = StandardScaler()
    X_train_r_scaled = scaler_r.fit_transform(X_train_r)
    X_test_r_scaled = scaler_r.transform(X_test_r)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    X_all_scaled = StandardScaler().fit_transform(X)

    # 4. Classification models
    clf_models = {
        "KNN": (KNeighborsClassifier(n_neighbors=7), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, random_state=42), False),
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
        "SVM": (SVC(kernel="rbf", random_state=42), True),
    }
    clf_results = []
    for name, (model, use_scaled) in clf_models.items():
        X_tr = X_train_c_scaled if use_scaled else X_train_c
        X_te = X_test_c_scaled if use_scaled else X_test_c
        model.fit(X_tr, y_train_c)
        y_pred = model.predict(X_te)
        cv_scores = cross_val_score(model, X_all_scaled if use_scaled else X, y_clf, cv=kf, scoring="f1_weighted")
        clf_results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test_c, y_pred),
            "Precision": precision_score(y_test_c, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test_c, y_pred, average="weighted", zero_division=0),
            "F1 Score": f1_score(y_test_c, y_pred, average="weighted", zero_division=0),
            "CV F1 Mean": cv_scores.mean(),
        })
    clf_comp = pd.DataFrame(clf_results).sort_values(by="F1 Score", ascending=False).reset_index(drop=True)

    # 5. Regression models
    reg_models = {
        "Linear Regression": (LinearRegression(), True),
        "Decision Tree Regressor": (DecisionTreeRegressor(max_depth=5, random_state=42), False),
    }
    reg_results = []
    for name, (model, use_scaled) in reg_models.items():
        X_tr = X_train_r_scaled if use_scaled else X_train_r
        X_te = X_test_r_scaled if use_scaled else X_test_r
        model.fit(X_tr, y_train_r)
        y_pred = model.predict(X_te)
        mse = mean_squared_error(y_test_r, y_pred)
        cv_scores = cross_val_score(model, X_all_scaled if use_scaled else X, y_reg, cv=kf, scoring="r2")
        reg_results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test_r, y_pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "MAPE": mean_absolute_percentage_error(np.where(y_test_r == 0, 1, y_test_r), y_pred),
            "R2": r2_score(y_test_r, y_pred),
            "CV R2 Mean": cv_scores.mean(),
        })
    reg_comp = pd.DataFrame(reg_results).sort_values(by="R2", ascending=False).reset_index(drop=True)

    best_clf_name = clf_comp.loc[0, "Model"]
    best_clf_model, clf_needs_scale = clf_models[best_clf_name]
    best_clf_model.fit(X_train_c_scaled if clf_needs_scale else X_train_c, y_train_c)

    best_reg_name = reg_comp.loc[0, "Model"]
    best_reg_model, reg_needs_scale = reg_models[best_reg_name]
    best_reg_model.fit(X_train_r_scaled if reg_needs_scale else X_train_r, y_train_r)

    return (
        df, clf_comp, reg_comp,
        best_clf_name, best_clf_model, (scaler_c if clf_needs_scale else None),
        best_reg_name, best_reg_model, (scaler_r if reg_needs_scale else None),
        X.columns.tolist(), cat_cols, feature_df
    )

(
    df, clf_comp, reg_comp,
    best_clf_name, clf_model, scaler_c,
    best_reg_name, reg_model, scaler_r,
    feature_cols, cat_cols, template_df
) = load_and_train()

tab1, tab2, tab3 = st.tabs(["توقع طالب جديد", "مقارنة الموديلات", "استكشاف البيانات (EDA)"])

with tab1:
    st.subheader(f"إدخال بيانات الطالب للتوقع (أفضل موديل تصنيف: {best_clf_name} | انحدار: {best_reg_name})")
    col1, col2, col3 = st.columns(3)
    with col1:
        subject = st.selectbox("المادة (subject)", ["math", "portuguese"])
        sex = st.selectbox("النوع (sex)", ["f", "m"])
        age = st.slider("العمر (age)", 15, 22, 17)
        address = st.selectbox("السكن (address)", ["u", "r"])
        studytime = st.slider("ساعات المذاكرة الأسبوعية (1-4)", 1, 4, 2)
    with col2:
        failures = st.slider("عدد مرات الرسوب السابقة (failures)", 0, 4, 0)
        absences = st.slider("عدد الغيابات (absences)", 0, 75, 4)
        schoolsup = st.selectbox("دعم مدرسي (schoolsup)", ["yes", "no"])
        famsup = st.selectbox("دعم أسري (famsup)", ["yes", "no"])
        higher = st.selectbox("رغبة في التعليم العالي (higher)", ["yes", "no"])
    with col3:
        internet = st.selectbox("توفر الإنترنت (internet)", ["yes", "no"])
        medu = st.slider("تعليم الأم (Medu 0-4)", 0, 4, 2)
        fedu = st.slider("تعليم الأب (Fedu 0-4)", 0, 4, 2)
        g1 = st.slider("درجة الفترة الأولى (G1)", 0, 20, 12)
        g2 = st.slider("درجة الفترة الثانية (G2)", 0, 20, 13)

    if st.button("توقع النتيجة"):
        new_row = template_df.iloc[[0]].copy()
        new_row["subject"] = subject
        new_row["sex"] = sex
        new_row["age"] = age
        new_row["address"] = address
        new_row["studytime"] = studytime
        new_row["failures"] = failures
        new_row["absences"] = absences
        new_row["schoolsup"] = schoolsup
        new_row["famsup"] = famsup
        new_row["higher"] = higher
        new_row["internet"] = internet
        new_row["Medu"] = medu
        new_row["Fedu"] = fedu
        new_row["G1"] = g1
        new_row["G2"] = g2

        new_enc = pd.get_dummies(new_row, columns=cat_cols, drop_first=True)
        new_enc = new_enc.reindex(columns=feature_cols, fill_value=0)

        pred_level = clf_model.predict(scaler_c.transform(new_enc) if scaler_c else new_enc)[0]
        pred_g3 = reg_model.predict(scaler_r.transform(new_enc) if scaler_r else new_enc)[0]
        pred_g3 = float(np.clip(pred_g3, 0, 20))

        c1, c2 = st.columns(2)
        c1.metric("المستوى المتوقع (Classification)", pred_level.upper())
        c2.metric("الدرجة النهائية المتوقعة G3 (Regression)", f"{pred_g3:.2f} / 20")

with tab2:
    st.subheader("مقارنة موديلات التصنيف (Classification)")
    st.dataframe(clf_comp, use_container_width=True)
    fig_c, ax_c = plt.subplots(figsize=(7, 3.5))
    sns.barplot(data=clf_comp, x="F1 Score", y="Model", palette="viridis", ax=ax_c)
    ax_c.set_xlim(0, 1)
    st.pyplot(fig_c)

    st.subheader("مقارنة موديلات الانحدار (Regression)")
    st.dataframe(reg_comp, use_container_width=True)
    fig_r, ax_r = plt.subplots(figsize=(7, 3))
    sns.barplot(data=reg_comp, x="R2", y="Model", palette="magma", ax=ax_r)
    ax_r.set_xlim(0, 1)
    st.pyplot(fig_r)

with tab3:
    st.subheader("توزيع الدرجة النهائية (G3)")
    fig_eda, ax_eda = plt.subplots(figsize=(7, 3.5))
    sns.histplot(df["G3"], kde=True, bins=21, ax=ax_eda)
    st.pyplot(fig_eda)