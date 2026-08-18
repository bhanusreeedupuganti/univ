"""
Healthcare Disease Risk Factor Correlation Analysis
Covariance & Correlation Analyzer for Stroke Risk Factors

A Streamlit dashboard built on the Healthcare Dataset Stroke Data (Kaggle),
following the methodology in the accompanying project report:
  - Data cleaning (median BMI imputation, drop unrepresentative gender record)
  - Feature engineering (bmi_category, age_group, glucose_category)
  - Descriptive statistics, variance analysis
  - Basic (marginal) and conditional probability of stroke
  - Covariance and correlation analysis
  - Three-page interactive dashboard: Overview / Statistical Analysis / Probability Analysis

Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Stroke Risk Correlation Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_style("whitegrid")
PALETTE = {"teal": "#2F6F6B", "brick": "#AE4A3A", "gold": "#B8923C", "muted": "#8FB4B0"}

# ----------------------------------------------------------------------
# 5.1 / 5.2 — Data loading, cleaning and preparation
# ----------------------------------------------------------------------
@st.cache_data
def load_data(path="healthcare-dataset-stroke-data.csv"):
    df = pd.read_csv(path)

    # Standardize column names to code-friendly names
    df = df.rename(columns={
        "Residence_type": "residence_type",
        "avg_glucose_level": "glucose_level",
    })

    # Remove the single unrepresentative gender record (report: 1 removed)
    df = df[df["gender"] != "Other"].copy()

    # bmi arrives as "N/A" strings in the raw Kaggle file in some exports;
    # coerce to numeric first so missing values are real NaNs
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")

    # Impute missing BMI with the median BMI (report: 201 values imputed)
    median_bmi = df["bmi"].median()
    df["bmi"] = df["bmi"].fillna(median_bmi)

    # ------------------------------------------------------------------
    # 7.2 Feature Engineering — bmi_category, age_group, glucose_category
    # ------------------------------------------------------------------
    def bmi_cat(b):
        if b < 18.5:
            return "Underweight"
        elif b < 25:
            return "Normal"
        elif b < 30:
            return "Overweight"
        else:
            return "Obese"

    def age_grp(a):
        if a < 30:
            return "0-29"
        elif a < 45:
            return "30-44"
        elif a < 60:
            return "45-59"
        else:
            return "60+"

    def glucose_cat(g):
        if g < 140:
            return "Normal (<140)"
        elif g < 200:
            return "Prediabetic (140-199)"
        else:
            return "Diabetic (>=200)"

    df["bmi_category"] = df["bmi"].apply(bmi_cat)
    df["age_group"] = df["age"].apply(age_grp)
    df["glucose_category"] = df["glucose_level"].apply(glucose_cat)

    # Preserve category order for consistent chart/table ordering
    df["bmi_category"] = pd.Categorical(
        df["bmi_category"], categories=["Underweight", "Normal", "Overweight", "Obese"], ordered=True
    )
    df["age_group"] = pd.Categorical(
        df["age_group"], categories=["0-29", "30-44", "45-59", "60+"], ordered=True
    )
    df["glucose_category"] = pd.Categorical(
        df["glucose_category"],
        categories=["Normal (<140)", "Prediabetic (140-199)", "Diabetic (>=200)"],
        ordered=True,
    )

    return df, median_bmi


df_raw, median_bmi_value = load_data()

# ----------------------------------------------------------------------
# Sidebar — filters (5.9 / 6.3 Dashboard Structure)
# ----------------------------------------------------------------------
st.sidebar.markdown("## 🩺 Stroke Risk\nCorrelation Analyzer")
st.sidebar.caption("Prototype · Streamlit")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Pages",
    ["Overview", "Statistical Analysis", "Probability Analysis"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Cohort Filters**")

gender_opt = ["All"] + sorted(df_raw["gender"].unique().tolist())
work_opt = ["All"] + sorted(df_raw["work_type"].unique().tolist())
res_opt = ["All"] + sorted(df_raw["residence_type"].unique().tolist())
smoke_opt = ["All"] + sorted(df_raw["smoking_status"].unique().tolist())

f_gender = st.sidebar.selectbox("Gender", gender_opt)
f_work = st.sidebar.selectbox("Work Type", work_opt)
f_res = st.sidebar.selectbox("Residence Type", res_opt)
f_smoke = st.sidebar.selectbox("Smoking Status", smoke_opt)

df = df_raw.copy()
if f_gender != "All":
    df = df[df["gender"] == f_gender]
if f_work != "All":
    df = df[df["work_type"] == f_work]
if f_res != "All":
    df = df[df["residence_type"] == f_res]
if f_smoke != "All":
    df = df[df["smoking_status"] == f_smoke]

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Source: Healthcare Dataset Stroke Data (Kaggle) · "
    f"{len(df_raw):,} cleaned records · median BMI = {median_bmi_value:.2f}"
)

if len(df) == 0:
    st.warning("No patients match the selected filters. Adjust the filters in the sidebar.")
    st.stop()

RISK_COLS = ["age", "bmi", "glucose_level", "hypertension", "heart_disease", "stroke"]
RISK_LABELS = {
    "age": "Age", "bmi": "BMI", "glucose_level": "Glucose",
    "hypertension": "Hypertens.", "heart_disease": "Heart Dis.", "stroke": "Stroke",
}

# ========================================================================
# PAGE 1 — OVERVIEW
# ========================================================================
if page == "Overview":
    st.markdown("#### OVERVIEW")
    st.title("Cohort Summary")
    st.caption(
        "Dataset shape, cleaning outcome, and the distribution of the three "
        "primary numerical risk factors."
    )
    st.markdown(f"Showing **{len(df):,}** of {len(df_raw):,} patients (post-filter)")
    st.markdown("---")

    n_total = len(df)
    n_stroke = int(df["stroke"].sum())
    n_no_stroke = n_total - n_stroke

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", f"{n_total:,}")
    c2.metric("BMI Values Imputed (full cohort)", f"{(df_raw['bmi'] == median_bmi_value).sum():,}")
    c3.metric("Stroke Cases", f"{n_stroke:,}", f"{n_stroke/n_total*100:.2f}% of cohort")
    c4.metric("Mean Age", f"{df['age'].mean():.2f} yrs", f"Median {df['age'].median():.2f}")

    st.markdown("### Risk Factor Distributions")
    st.caption("Univariate histograms with kernel density estimate (KDE) overlay — Figures 1-3")

    col1, col2, col3 = st.columns(3)
    for col, feature, color, title in [
        (col1, "age", PALETTE["teal"], "Age"),
        (col2, "bmi", PALETTE["gold"], "BMI"),
        (col3, "glucose_level", PALETTE["brick"], "Average Glucose Level"),
    ]:
        with col:
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.histplot(df[feature], kde=True, color=color, ax=ax)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel(title)
            st.pyplot(fig)
            plt.close(fig)

    skew = df[["age", "bmi", "glucose_level"]].skew()
    st.info(
        f"**Age** skew = {skew['age']:.2f} (close to symmetric). "
        f"**BMI** skew = {skew['bmi']:.2f} and **Glucose Level** skew = {skew['glucose_level']:.2f} "
        f"— both right-skewed, meaning most patients cluster at lower values while a smaller "
        f"group of patients pulls the distribution toward higher readings."
    )

    st.markdown("### Stroke vs. No-Stroke Split")
    st.caption("Figure 7")
    colA, colB = st.columns([1, 1.4])
    with colA:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie(
            [n_no_stroke, n_stroke],
            labels=[f"No Stroke\n{n_no_stroke/n_total*100:.2f}%", f"Stroke\n{n_stroke/n_total*100:.2f}%"],
            colors=[PALETTE["teal"], PALETTE["brick"]],
            wedgeprops=dict(width=0.4),
            startangle=90,
        )
        st.pyplot(fig)
        plt.close(fig)
    with colB:
        st.markdown("**Notebook → Dashboard workflow**")
        st.code(
            "Load CSV → Clean & impute → Engineer categories → Descriptive stats\n"
            "→ Variance → Probability → Covariance / Correlation → Dashboard",
            language=None,
        )
        st.write(
            "Three pages compose the dashboard: **Overview** (this page), "
            "**Statistical Analysis**, and **Probability Analysis** — each "
            "recalculating live from the sidebar filters above."
        )

# ========================================================================
# PAGE 2 — STATISTICAL ANALYSIS
# ========================================================================
elif page == "Statistical Analysis":
    st.markdown("#### STATISTICAL ANALYSIS")
    st.title("Spread & Relationships")
    st.caption(
        "Descriptive statistics, variance comparison, and the covariance/correlation "
        "structure across all six risk factors."
    )
    st.markdown(f"Showing **{len(df):,}** of {len(df_raw):,} patients (post-filter)")
    st.markdown("---")

    # ---- 5.3 Descriptive statistics (Table 1) ----
    st.markdown("### Descriptive Statistics")
    st.caption("Table 1")
    desc_cols = ["age", "bmi", "glucose_level"]
    desc = pd.DataFrame({
        "Mean": df[desc_cols].mean(),
        "Median": df[desc_cols].median(),
        "Mode": df[desc_cols].apply(lambda s: s.mode().iloc[0]),
        "Variance": df[desc_cols].var(),
        "Std. Deviation": df[desc_cols].std(),
        "Minimum": df[desc_cols].min(),
        "Maximum": df[desc_cols].max(),
        "Skewness": df[desc_cols].skew(),
    }).T
    desc.columns = ["Age", "BMI", "Glucose Level"]
    st.dataframe(desc.style.format("{:.2f}"), use_container_width=True)

    col1, col2 = st.columns(2)

    # ---- 5.5 Variance analysis (Table 2 / Fig 6) ----
    with col1:
        st.markdown("### Variance Comparison")
        st.caption("Table 2 / Figure 6")
        var_df = df[desc_cols].var().rename({
            "age": "Age", "bmi": "BMI", "glucose_level": "Glucose Level"
        })
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.barh(var_df.index, var_df.values, color=[PALETTE["teal"], PALETTE["gold"], PALETTE["brick"]])
        ax.set_xlabel("Variance")
        for i, v in enumerate(var_df.values):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=9)
        st.pyplot(fig)
        plt.close(fig)

    # ---- Spread comparison (Fig 5 — boxplot) ----
    with col2:
        st.markdown("### Spread Comparison")
        st.caption("Figure 5 · Boxplot")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        sns.boxplot(
            data=df[desc_cols].rename(columns={
                "age": "Age", "bmi": "BMI", "glucose_level": "Glucose"
            }),
            ax=ax,
            palette=[PALETTE["teal"], PALETTE["gold"], PALETTE["brick"]],
        )
        st.pyplot(fig)
        plt.close(fig)

    # ---- 5.8 Covariance & correlation analysis (Table 8/9, Fig 11) ----
    st.markdown("### Covariance Matrix")
    st.caption("Table 8")
    cov_matrix = df[RISK_COLS].cov().rename(index=RISK_LABELS, columns=RISK_LABELS)
    st.dataframe(cov_matrix.style.format("{:.3f}"), use_container_width=True)

    st.markdown("### Correlation Matrix")
    st.caption("Table 9 / Figure 11 · Heatmap")
    corr_matrix = df[RISK_COLS].corr().rename(index=RISK_LABELS, columns=RISK_LABELS)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="BuGn",
        vmin=0, vmax=1, square=True, linewidths=1, ax=ax,
    )
    st.pyplot(fig)
    plt.close(fig)

    stroke_corr = corr_matrix["Stroke"].drop("Stroke").sort_values(ascending=False)
    st.info(
        f"**{stroke_corr.index[0]}** shows the strongest correlation with Stroke "
        f"({stroke_corr.iloc[0]:.3f}), followed by **{stroke_corr.index[1]}** "
        f"({stroke_corr.iloc[1]:.3f}) and **{stroke_corr.index[2]}** ({stroke_corr.iloc[2]:.3f})."
    )

    # ---- 8.10 Average risk factors by stroke status (Table 10 / Fig 12) ----
    st.markdown("### Average Risk Factors by Stroke Status")
    st.caption("Table 10 / Figure 12")
    avg_by_status = df.groupby("stroke")[desc_cols].mean().rename(
        index={0: "No Stroke", 1: "Stroke"},
        columns={"age": "Age", "bmi": "BMI", "glucose_level": "Glucose Level"},
    )
    fig, ax = plt.subplots(figsize=(6, 3.2))
    avg_by_status.T.plot(kind="bar", ax=ax, color=[PALETTE["teal"], PALETTE["brick"]])
    ax.set_ylabel("Mean value")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend(title=None)
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(avg_by_status.style.format("{:.2f}"), use_container_width=True)

# ========================================================================
# PAGE 3 — PROBABILITY ANALYSIS
# ========================================================================
else:
    st.markdown("#### PROBABILITY ANALYSIS")
    st.title("Stroke Likelihood by Group")
    st.caption(
        "Marginal and conditional probability of stroke across clinical flags, "
        "age, BMI, and glucose category."
    )
    st.markdown(f"Showing **{len(df):,}** of {len(df_raw):,} patients (post-filter)")
    st.markdown("---")

    # ---- 5.6 Basic (marginal) probability (Table 3) ----
    n_total = len(df)
    n_stroke = int(df["stroke"].sum())
    n_no_stroke = n_total - n_stroke
    p_stroke = n_stroke / n_total
    p_no_stroke = 1 - p_stroke

    c1, c2, c3 = st.columns(3)
    c1.metric("P(Stroke)", f"{p_stroke*100:.2f}%", f"{n_stroke:,} of {n_total:,} patients")
    c2.metric("P(No Stroke)", f"{p_no_stroke*100:.2f}%", f"{n_no_stroke:,} of {n_total:,} patients")

    # ---- 5.7 Conditional probability ----
    def cond_prob(dfin, col, group_val):
        sub = dfin[dfin[col] == group_val]
        if len(sub) == 0:
            return np.nan, 0, 0
        return sub["stroke"].mean(), len(sub), int(sub["stroke"].sum())

    p_hyper_yes, n_hyper_yes, s_hyper_yes = cond_prob(df, "hypertension", 1)
    p_hyper_no, n_hyper_no, s_hyper_no = cond_prob(df, "hypertension", 0)
    p_heart_yes, n_heart_yes, s_heart_yes = cond_prob(df, "heart_disease", 1)
    p_heart_no, n_heart_no, s_heart_no = cond_prob(df, "heart_disease", 0)

    age_group_stats = df.groupby("age_group", observed=True)["stroke"].agg(["count", "sum", "mean"])
    bmi_cat_stats = df.groupby("bmi_category", observed=True)["stroke"].agg(["count", "sum", "mean"])
    glucose_cat_stats = df.groupby("glucose_category", observed=True)["stroke"].agg(["count", "sum", "mean"])

    highest_row = age_group_stats["mean"].idxmax()
    c3.metric("Highest-Risk Group", f"{age_group_stats['mean'].max()*100:.2f}%", f"Age {highest_row} cohort")

    col1, col2 = st.columns(2)

    # ---- Table 4 / Fig 8 ----
    with col1:
        st.markdown("### Hypertension & Heart Disease")
        st.caption("Table 4 / Figure 8")
        labels = ["Hyper. Yes", "Hyper. No", "Heart Dis. Yes", "Heart Dis. No"]
        vals = [p_hyper_yes*100, p_hyper_no*100, p_heart_yes*100, p_heart_no*100]
        colors = [PALETTE["brick"], PALETTE["teal"], PALETTE["brick"], PALETTE["teal"]]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar(labels, vals, color=colors)
        ax.set_ylabel("P(Stroke) %")
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
        plt.xticks(rotation=15)
        st.pyplot(fig)
        plt.close(fig)

    # ---- Table 5 / Fig 9 ----
    with col2:
        st.markdown("### By Age Group")
        st.caption("Table 5 / Figure 9")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        vals = age_group_stats["mean"] * 100
        ax.bar(vals.index.astype(str), vals.values, color=PALETTE["brick"])
        ax.set_ylabel("P(Stroke) %")
        for i, v in enumerate(vals.values):
            ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
        st.pyplot(fig)
        plt.close(fig)

    col3, col4 = st.columns(2)

    # ---- Table 6 / Fig 10 ----
    with col3:
        st.markdown("### By BMI Category")
        st.caption("Table 6 / Figure 10")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        vals = bmi_cat_stats["mean"] * 100
        ax.bar(vals.index.astype(str), vals.values, color=PALETTE["gold"])
        ax.set_ylabel("P(Stroke) %")
        for i, v in enumerate(vals.values):
            ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
        plt.xticks(rotation=15)
        st.pyplot(fig)
        plt.close(fig)

    # ---- Table 7 ----
    with col4:
        st.markdown("### By Glucose Category")
        st.caption("Table 7")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        vals = glucose_cat_stats["mean"] * 100
        ax.bar(vals.index.astype(str), vals.values, color=PALETTE["muted"])
        ax.set_ylabel("P(Stroke) %")
        for i, v in enumerate(vals.values):
            ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
        plt.xticks(rotation=15)
        st.pyplot(fig)
        plt.close(fig)

    # ---- Full breakdown table (Tables 4-7 combined) ----
    st.markdown("### Conditional Probability — Full Breakdown")
    st.caption("Tables 4-7")

    rows = [
        ["Hypertension", "Yes", n_hyper_yes, s_hyper_yes, p_hyper_yes],
        ["Hypertension", "No", n_hyper_no, s_hyper_no, p_hyper_no],
        ["Heart Disease", "Yes", n_heart_yes, s_heart_yes, p_heart_yes],
        ["Heart Disease", "No", n_heart_no, s_heart_no, p_heart_no],
    ]
    for grp, row in age_group_stats.iterrows():
        rows.append(["Age Group", str(grp), int(row["count"]), int(row["sum"]), row["mean"]])
    for grp, row in bmi_cat_stats.iterrows():
        rows.append(["BMI Category", str(grp), int(row["count"]), int(row["sum"]), row["mean"]])
    for grp, row in glucose_cat_stats.iterrows():
        rows.append(["Glucose Category", str(grp), int(row["count"]), int(row["sum"]), row["mean"]])

    breakdown = pd.DataFrame(rows, columns=["Factor", "Group", "Patients", "Stroke Cases", "P(Stroke | Group)"])
    breakdown["P(Stroke | Group)"] = (breakdown["P(Stroke | Group)"] * 100).round(2).astype(str) + "%"
    st.dataframe(breakdown, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption(
    "Healthcare Disease Risk Factor Correlation Analysis · "
    "Data: Healthcare Dataset Stroke Data (Kaggle) · "
    "Built with Python, Pandas, Seaborn, Matplotlib & Streamlit"
)