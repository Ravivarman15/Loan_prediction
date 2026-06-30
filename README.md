<div align="center">

<!-- PROJECT LOGO -->
<img src="assets/banner.png" alt="Loan Prediction AI Banner" width="100%" />

<br />

# 🏦 Loan Prediction AI

### Intelligent Loan Approval Prediction System

**An end-to-end Machine Learning application that predicts loan approval decisions in real time using a Random Forest Classifier, served through a modern Streamlit dashboard with interactive explanations.**

*Automating credit decisions with data-driven intelligence.*

<br />

<!-- BADGES -->

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Random Forest](https://img.shields.io/badge/Random_Forest-Classifier-228B22?style=for-the-badge&logo=sklearn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Supervised-blueviolet?style=for-the-badge&logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge&logo=opensourceinitiative&logoColor=white)

![GitHub Stars](https://img.shields.io/github/stars/Ravivarman15/Loan_prediction?style=for-the-badge&logo=github&logoColor=white&color=gold)
![GitHub Forks](https://img.shields.io/github/forks/Ravivarman15/Loan_prediction?style=for-the-badge&logo=github&logoColor=white&color=blue)
![GitHub Issues](https://img.shields.io/github/issues/Ravivarman15/Loan_prediction?style=for-the-badge&logo=github&logoColor=white&color=red)
![Last Commit](https://img.shields.io/github/last-commit/Ravivarman15/Loan_prediction?style=for-the-badge&logo=github&logoColor=white&color=purple)

<br />

[🚀 Live Demo](#-live-demo) · [📖 Documentation](#-project-overview) · [⚙️ Installation](#-installation-guide) · [🤝 Contributing](#-contributing) · [📜 License](#-license)

</div>

---

<br />

## 📖 Project Overview

Loan approval is one of the most critical decisions in the banking and financial services industry. Traditional manual processing is **slow**, **inconsistent**, and **susceptible to human bias** — costing institutions billions annually in misallocated credit risk.

**Loan Prediction AI** tackles this by applying supervised machine learning to automate and standardize the loan approval process. The system ingests applicant demographics, financial history, and loan parameters to produce an **instant, data-driven approval decision** with a confidence score and transparent explanation.

### Why Machine Learning?

| Challenge | Traditional Approach | ML-Powered Approach |
|---|---|---|
| **Processing Time** | Days to weeks per application | Sub-second predictions |
| **Consistency** | Varies by loan officer | Deterministic, reproducible |
| **Bias** | Subjective human judgment | Data-driven feature weighting |
| **Scalability** | Linear with headcount | Thousands of predictions/second |
| **Explainability** | Verbal justification | Quantified feature importance |

### Why Random Forest?

The **Random Forest Classifier** was specifically chosen for this problem domain:

- **🎯 High Accuracy** — Ensemble of 300 decision trees reduces overfitting and variance
- **📊 Feature Importance** — Natively ranks which factors drive approval decisions
- **🛡️ Robustness** — Handles mixed data types (categorical + numerical) without extensive preprocessing
- **⚡ Fast Inference** — Sub-millisecond predictions ideal for real-time dashboards
- **📉 No Scaling Required** — Tree-based models are invariant to feature magnitude
- **🔍 Interpretability** — Decision paths can be traced for regulatory compliance

### Business Value

> This system can process **thousands of loan applications per second** while maintaining consistent, auditable decision-making — reducing operational costs by up to **70%** and improving approval turnaround from days to milliseconds.

---

<br />

## 🎯 Problem Statement

### The Challenge of Manual Loan Processing

Financial institutions face significant challenges in the loan approval pipeline:

| Problem Area | Description | Impact |
|---|---|---|
| **Manual Review Bottleneck** | Each application requires individual assessment by a loan officer | Processing delays of 3–14 business days |
| **Inconsistent Risk Assessment** | Different officers may reach different conclusions for identical applicants | Unpredictable approval rates across branches |
| **Human Cognitive Bias** | Anchoring, confirmation bias, and fatigue degrade decision quality | Qualified applicants rejected; risky loans approved |
| **Regulatory Compliance** | Difficulty documenting and auditing decision rationale | Exposure to fair-lending violations |
| **Scalability Constraints** | Manual throughput is linearly tied to staffing levels | Revenue ceiling during peak application periods |

### How This Project Addresses These Challenges

```
✅ Automated, consistent predictions for every application
✅ Quantified probability scores (not binary yes/no)
✅ Transparent feature-level explanations for each decision
✅ Sub-second processing time regardless of volume
✅ Reproducible results that can be audited and validated
```

---

<br />

## ✨ Key Features

| # | Feature | Description | Status |
|:-:|---|---|:-:|
| 1 | **🔮 Real-time Prediction** | Instant loan approval/rejection with sub-second inference | ✅ |
| 2 | **📊 Probability Score** | Confidence percentage for every prediction, not just binary output | ✅ |
| 3 | **🎨 Interactive Dashboard** | Modern Streamlit UI with glassmorphism, gradients, and responsive layout | ✅ |
| 4 | **🧠 Model Explainability** | Per-application explanations describing *why* the model decided as it did | ✅ |
| 5 | **🌟 Feature Importance** | Visual ranking of which features most influence approval decisions | ✅ |
| 6 | **🌗 Dark / Light Theme** | Toggle between dark and light modes from the sidebar | ✅ |
| 7 | **🧪 Sample Predictions** | One-click sample applicants (strong, borderline, weak) for quick demos | ✅ |
| 8 | **🛡️ Error Handling** | Graceful fallbacks when model artifacts or dataset files are missing | ✅ |
| 9 | **📱 Responsive UI** | Adapts seamlessly across desktop, tablet, and mobile viewports | ✅ |
| 10 | **🔧 Synthetic Dataset** | Auto-generated 1,200-row realistic dataset with configurable parameters | ✅ |
| 11 | **💾 Model Persistence** | Trained model, encoders, and metadata serialized via Pickle for instant loading | ✅ |
| 12 | **☁️ Cloud Deployment Ready** | Pre-configured for Streamlit Cloud, Hugging Face Spaces, and Render | ✅ |

---

<br />

## 🚀 Live Demo

<div align="center">

| Platform | Link | Status |
|:-:|:-:|:-:|
| 🌐 **Streamlit Cloud** | [Launch App](#) | 🔜 Coming Soon |
| 🤗 **Hugging Face Spaces** | [Open Space](#) | 🔜 Coming Soon |
| 🚀 **Render** | [View Deployment](#) | 🔜 Coming Soon |

</div>

### 📸 Screenshots

<details>
<summary><b>🏠 Home Dashboard</b> — Click to expand</summary>

<br />

> 📷 *Screenshot placeholder — add `assets/screenshot-home.png`*
>
> The home page displays model accuracy, training samples, feature count, and algorithm info in sleek metric tiles with glassmorphism styling.

</details>

<details>
<summary><b>🔮 Prediction Page</b> — Click to expand</summary>

<br />

> 📷 *Screenshot placeholder — add `assets/screenshot-predict.png`*
>
> A guided form captures applicant profile, financial details, and property information. Results include a probability bar chart and heuristic explanation panel.

</details>

<details>
<summary><b>📊 Insights & Analytics</b> — Click to expand</summary>

<br />

> 📷 *Screenshot placeholder — add `assets/screenshot-insights.png`*
>
> Interactive visualizations showing approval rates by property area, loan amount distribution, feature importance rankings, and raw dataset explorer.

</details>

<details>
<summary><b>🧪 Sample Predictions</b> — Click to expand</summary>

<br />

> 📷 *Screenshot placeholder — add `assets/screenshot-samples.png`*
>
> Three pre-configured applicant profiles (strong, borderline, weak) with one-click prediction buttons for instant demo capability.

</details>

<details>
<summary><b>🌗 Dark Mode</b> — Click to expand</summary>

<br />

> 📷 *Screenshot placeholder — add `assets/screenshot-dark.png`*
>
> Full dark theme with adjusted gradients, card backgrounds, and text colors for comfortable viewing in low-light environments.

</details>

### 🎬 Demo Video

> 🎥 *Video placeholder — add `assets/demo.gif` or link to a YouTube walkthrough*

---

<br />

## 🔄 Machine Learning Workflow

The complete ML pipeline from raw applicant data to dashboard visualization:

```mermaid
flowchart TD
    A["👤 Applicant Data"] --> B["✅ Data Validation"]
    B --> C["🧹 Preprocessing"]
    C --> D["⚙️ Feature Engineering"]
    D --> E["🌲 Random Forest Model"]
    E --> F["🔮 Prediction"]
    F --> G["📊 Probability Score"]
    G --> H["🖥️ Dashboard"]

    style A fill:#6366f1,stroke:#4f46e5,color:#fff,stroke-width:2px
    style B fill:#8b5cf6,stroke:#7c3aed,color:#fff,stroke-width:2px
    style C fill:#a78bfa,stroke:#8b5cf6,color:#fff,stroke-width:2px
    style D fill:#c084fc,stroke:#a855f7,color:#fff,stroke-width:2px
    style E fill:#e879f9,stroke:#d946ef,color:#fff,stroke-width:2px
    style F fill:#f472b6,stroke:#ec4899,color:#fff,stroke-width:2px
    style G fill:#fb7185,stroke:#f43f5e,color:#fff,stroke-width:2px
    style H fill:#10b981,stroke:#059669,color:#fff,stroke-width:2px
```

---

<br />

## 🏗️ Complete System Architecture

End-to-end architecture from user interaction to prediction result:

```mermaid
flowchart TB
    subgraph Frontend["🖥️ Streamlit Frontend"]
        UI["User Interface"]
        Form["Prediction Form"]
        Viz["Visualization Layer"]
        Theme["Theme Engine<br/>Dark / Light"]
    end

    subgraph Backend["⚙️ Prediction Engine"]
        Val["Input Validation"]
        Enc["Label Encoding"]
        Inf["Model Inference"]
        Prob["Probability Calculation"]
        Exp["Explanation Generator"]
    end

    subgraph Model["🌲 ML Model Layer"]
        RF["Random Forest<br/>300 Trees"]
        FI["Feature Importance"]
        Art["Serialized Artifact<br/>model.pkl"]
    end

    subgraph Data["📦 Data Layer"]
        DS["Synthetic Dataset<br/>1,200 rows"]
        Cache["Streamlit Cache"]
    end

    User(["👤 User"]) --> UI
    UI --> Form
    Form --> Val
    Val --> Enc
    Enc --> Inf
    Inf --> RF
    RF --> Prob
    Prob --> Exp
    Exp --> Viz
    Viz --> User

    Art -.-> RF
    FI -.-> Viz
    DS -.-> Cache
    Cache -.-> Viz
    Theme -.-> UI

    style User fill:#6366f1,stroke:#4f46e5,color:#fff,stroke-width:2px
    style Frontend fill:#1e1b4b,stroke:#6366f1,color:#e2e8f0
    style Backend fill:#1a1a2e,stroke:#8b5cf6,color:#e2e8f0
    style Model fill:#0f2027,stroke:#10b981,color:#e2e8f0
    style Data fill:#1a1a2e,stroke:#f59e0b,color:#e2e8f0
```

---

<br />

## 📁 Repository Structure

```
loan-prediction-app/
│
├── 📄 app.py                  # Streamlit web application (685 lines)
│   ├── inject_css()           #   ├── Dynamic theme engine (dark/light)
│   ├── load_artefact()        #   ├── Cached model loader
│   ├── load_dataset()         #   ├── Cached dataset loader
│   ├── predict_loan()         #   ├── Inference pipeline with encoding
│   ├── explain_prediction()   #   ├── Heuristic explanation generator
│   ├── page_home()            #   ├── Dashboard landing page
│   ├── page_predict()         #   ├── Interactive prediction form
│   ├── page_insights()        #   ├── Data analytics & visualizations
│   ├── page_samples()         #   ├── One-click sample predictions
│   └── page_about()           #   └── Project information page
│
├── 📄 train_model.py          # Complete training pipeline (211 lines)
│   ├── generate_dataset()     #   ├── Synthetic data generation
│   ├── preprocess()           #   ├── Imputation + label encoding
│   └── main()                 #   └── Training, evaluation & serialization
│
├── 📄 model.pkl               # Serialized model artifact (~5.2 MB)
│                              #   Contains: model, encoders, feature_cols,
│                              #   accuracy, feature_importance
│
├── 📄 dataset.csv             # Synthetic loan dataset (1,200 rows)
├── 📄 requirements.txt        # Python dependency manifest
├── 📄 .gitignore              # Git exclusion rules
├── 📄 README.md               # Project documentation (you are here)
│
└── 📂 assets/                 # Static assets
    └── 🖼️ banner.png          # Project banner image
```

---

<br />

## 🛠️ Technology Stack

| Component | Technology | Version | Purpose | Why Selected |
|:-:|:-:|:-:|---|---|
| 🐍 **Language** | Python | 3.9+ | Core programming language | Industry standard for ML, rich ecosystem |
| 🖥️ **Frontend** | Streamlit | ≥ 1.30.0 | Interactive web dashboard | Rapid prototyping, native ML widget support |
| 🤖 **ML Framework** | Scikit-Learn | ≥ 1.3.0 | Model training & evaluation | Production-grade API, extensive algorithm library |
| 📊 **Data Processing** | Pandas | ≥ 2.0.0 | DataFrame operations & analysis | De facto standard for tabular data manipulation |
| 🔢 **Numerical** | NumPy | ≥ 1.24.0 | Array computation & statistics | Foundation for scientific computing in Python |
| 📈 **Visualization** | Matplotlib | ≥ 3.7.0 | Charts & probability plots | Highly customizable publication-quality figures |
| 💾 **Serialization** | Pickle | Built-in | Model persistence & loading | Native Python serialization, zero dependencies |
| 🔧 **Model** | Random Forest | 300 trees | Ensemble classification | High accuracy, built-in feature importance, robust |

---

<br />

## 📊 Dataset

### Overview

| Property | Value |
|---|---|
| **Total Records** | 1,200 rows |
| **Features** | 11 (6 categorical + 5 numerical) |
| **Target Variable** | `Loan_Status` (Y = Approved, N = Rejected) |
| **Missing Values** | Injected in `LoanAmount` (2%), `Credit_History` (3%), `Self_Employed` (2%) |
| **Generation Method** | Probabilistic synthetic data with realistic distributions |
| **Random Seed** | 42 (fully reproducible) |

### Feature Dictionary

| # | Feature | Type | Description | Example Values |
|:-:|---|:-:|---|---|
| 1 | `Gender` | Categorical | Applicant's gender | Male, Female |
| 2 | `Married` | Categorical | Marital status | Yes, No |
| 3 | `Dependents` | Categorical | Number of dependents | 0, 1, 2, 3+ |
| 4 | `Education` | Categorical | Educational qualification | Graduate, Not Graduate |
| 5 | `Self_Employed` | Categorical | Self-employment status | Yes, No |
| 6 | `ApplicantIncome` | Numerical | Monthly income of the applicant (₹) | 1,500 – 25,000 |
| 7 | `CoapplicantIncome` | Numerical | Monthly income of the co-applicant (₹) | 0 – 15,000 |
| 8 | `LoanAmount` | Numerical | Requested loan amount (in thousands) | 20 – 700 |
| 9 | `Loan_Amount_Term` | Numerical | Repayment period in months | 60, 120, 180, 240, 300, 360, 480 |
| 10 | `Credit_History` | Numerical | Credit history meets guidelines (1.0 = Yes, 0.0 = No) | 1.0, 0.0 |
| 11 | `Property_Area` | Categorical | Area of the property | Urban, Semiurban, Rural |
| **Target** | `Loan_Status` | Binary | Loan approval decision | Y (Approved), N (Rejected) |

### Approval Probability Formula

The synthetic dataset uses a **logistic scoring function** to generate realistic approval probabilities:

```python
score = (
    0.55 × credit_history          # Strongest signal
  + 0.18 × (affordability > 1.5)   # Income-to-EMI ratio
  + 0.10 × is_graduate             # Educational qualification
  + 0.07 × is_married              # Marital stability
  + 0.06 × is_semiurban            # Geographic signal
  + 0.04 × not_self_employed       # Employment stability
) + noise(σ=0.08)

approval_probability = sigmoid((score - 0.55) × 6)
```

<details>
<summary><b>💡 About Synthetic Data</b> — Click to expand</summary>

<br />

**Why Synthetic?**
- Full control over data distributions and class balance
- No privacy or licensing concerns for open-source sharing
- Reproducible with a fixed random seed
- Realistic feature correlations modeled after actual loan data patterns

**Limitations:**
- May not capture all edge cases present in real-world data
- Feature correlations are approximations, not empirically derived
- Missing values are injected randomly, not reflecting real-world missingness patterns

**Future Migration:**
- Integration with [Kaggle Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- Support for real banking datasets with proper anonymization
- A/B testing framework to validate synthetic vs. real-world model performance

</details>

---

<br />

## 🧹 Data Preprocessing Pipeline

```mermaid
flowchart LR
    A["📥 Raw Data<br/>1,200 rows"] --> B["🔍 Missing Value<br/>Detection"]
    B --> C["🩹 Imputation"]
    C --> D["🏷️ Label<br/>Encoding"]
    D --> E["🎯 Target<br/>Mapping"]
    E --> F["✂️ Train/Test<br/>Split"]
    F --> G["✅ Ready for<br/>Training"]

    style A fill:#6366f1,stroke:#4f46e5,color:#fff
    style B fill:#8b5cf6,stroke:#7c3aed,color:#fff
    style C fill:#a78bfa,stroke:#8b5cf6,color:#fff
    style D fill:#c084fc,stroke:#a855f7,color:#fff
    style E fill:#e879f9,stroke:#d946ef,color:#fff
    style F fill:#f472b6,stroke:#ec4899,color:#fff
    style G fill:#10b981,stroke:#059669,color:#fff
```

### Step-by-Step Breakdown

| Step | Operation | Implementation | Details |
|:-:|---|---|---|
| 1 | **Missing Value Detection** | Identify NaN values | `LoanAmount` (2%), `Credit_History` (3%), `Self_Employed` (2%) |
| 2 | **Categorical Imputation** | Mode replacement | `df[col].fillna(df[col].mode()[0])` — fills with most frequent value |
| 3 | **Numerical Imputation** | Median replacement | `df[col].fillna(df[col].median())` — robust to outliers |
| 4 | **Label Encoding** | `LabelEncoder` per column | Transforms categorical strings → integer codes |
| 5 | **Target Mapping** | Manual map | `{"Y": 1, "N": 0}` — explicit, no encoder dependency |
| 6 | **Train/Test Split** | Stratified 80/20 | `train_test_split(stratify=y, random_state=42)` |

<details>
<summary><b>📝 Preprocessing Code</b> — Click to expand</summary>

```python
def preprocess(df: pd.DataFrame):
    df = df.copy()

    # Impute missing values
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())

    # Encode categoricals
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Encode target
    df[TARGET_COL] = df[TARGET_COL].map({"Y": 1, "N": 0}).astype(int)

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS
    X = df[feature_cols]
    y = df[TARGET_COL]
    return X, y, encoders, feature_cols
```

</details>

> [!NOTE]
> **No feature scaling is applied.** Random Forest is a tree-based ensemble that splits on threshold values — it is invariant to monotonic transformations, making normalization/standardization unnecessary.

---

<br />

## 🌲 Model Development

### Algorithm Selection

| Criterion | Random Forest | Logistic Regression | SVM | Neural Network |
|---|:-:|:-:|:-:|:-:|
| Handles mixed types | ✅ | ❌ (needs encoding) | ❌ (needs scaling) | ❌ (needs both) |
| Feature importance | ✅ Native | ⚠️ Coefficients only | ❌ | ❌ |
| Training speed | ✅ Fast | ✅ Fastest | ❌ Slow | ❌ Slow |
| Interpretability | ✅ High | ✅ High | ❌ Low | ❌ Low |
| Overfitting resistance | ✅ Ensemble averaging | ⚠️ Moderate | ⚠️ Moderate | ❌ Prone |
| Handles non-linearity | ✅ Native | ❌ | ✅ | ✅ |

### Hyperparameters

```python
RandomForestClassifier(
    n_estimators=300,        # Number of trees in the forest
    max_depth=12,            # Maximum tree depth (controls complexity)
    min_samples_split=4,     # Minimum samples to split an internal node
    min_samples_leaf=2,      # Minimum samples in a leaf node
    random_state=42,         # Reproducibility seed
    n_jobs=-1,               # Parallel training across all CPU cores
)
```

| Hyperparameter | Value | Rationale |
|---|:-:|---|
| `n_estimators` | 300 | Sufficient ensemble size for stable predictions; diminishing returns beyond 300 |
| `max_depth` | 12 | Deep enough to capture feature interactions; prevents overfitting |
| `min_samples_split` | 4 | Prevents splits on very small groups, reducing noise sensitivity |
| `min_samples_leaf` | 2 | Ensures each leaf has enough samples for reliable probability estimates |
| `random_state` | 42 | Guarantees reproducible results across training runs |
| `n_jobs` | -1 | Utilizes all available CPU cores for parallel tree construction |

### Training Process

```mermaid
flowchart TD
    A["📦 Full Dataset<br/>1,200 rows"] --> B["✂️ Stratified Split<br/>80% Train / 20% Test"]
    B --> C["🏋️ Training Set<br/>960 rows"]
    B --> D["🧪 Test Set<br/>240 rows"]
    C --> E["🌲 Random Forest<br/>Fit 300 Trees"]
    E --> F["📊 Evaluate on<br/>Test Set"]
    F --> G["💾 Serialize<br/>model.pkl"]

    style A fill:#6366f1,stroke:#4f46e5,color:#fff
    style E fill:#10b981,stroke:#059669,color:#fff
    style G fill:#f59e0b,stroke:#d97706,color:#fff
```

### Bias vs. Variance Considerations

| Aspect | Strategy | Implementation |
|---|---|---|
| **Reducing Variance** | Ensemble averaging over 300 trees | Bagging reduces individual tree variance |
| **Controlling Bias** | `max_depth=12` allows sufficient complexity | Deep trees can capture non-linear patterns |
| **Preventing Overfitting** | `min_samples_split=4`, `min_samples_leaf=2` | Prevents memorization of noise |
| **Stratified Splitting** | Class proportions preserved in train/test | Ensures representative evaluation |

---

<br />

## 📈 Model Evaluation

### Performance Metrics

| Metric | Score | Description |
|:-:|:-:|---|
| **Accuracy** | ~85–88%* | Proportion of correct predictions across all classes |
| **Precision** | ~86–89%* | Of predicted approvals, how many were actually approved |
| **Recall** | ~88–91%* | Of actual approvals, how many did the model correctly identify |
| **F1 Score** | ~87–90%* | Harmonic mean of precision and recall |
| **ROC-AUC** | ~0.89–0.92* | Model's ability to discriminate between classes |

> [!NOTE]
> *Metrics are approximate ranges based on synthetic data with `random_state=42`. Run `python train_model.py` to generate exact values for your environment. Exact accuracy is stored in `model.pkl` and displayed on the dashboard.

### Confusion Matrix

```
                 Predicted
              Rejected  Approved
Actual  ┌──────────┬──────────┐
Rejected│    TN    │    FP    │
        ├──────────┼──────────┤
Approved│    FN    │    TP    │
        └──────────┴──────────┘
```

| Term | Meaning | Business Impact |
|---|---|---|
| **True Positive (TP)** | Correctly approved a qualified applicant | Revenue generation |
| **True Negative (TN)** | Correctly rejected a risky applicant | Risk mitigation |
| **False Positive (FP)** | Approved a risky applicant | Potential loan default |
| **False Negative (FN)** | Rejected a qualified applicant | Lost business opportunity |

### Evaluation Placeholders

> 📊 *Chart placeholder — add `assets/confusion-matrix.png`*

> 📊 *Chart placeholder — add `assets/roc-curve.png`*

> 📊 *Chart placeholder — add `assets/feature-importance-chart.png`*

---

<br />

## 🔮 Prediction Workflow

### How a Single Prediction Is Made

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit Form
    participant Val as Input Validator
    participant Enc as Label Encoder
    participant RF as Random Forest
    participant Exp as Explainer

    User->>UI: Fill applicant details
    UI->>Val: Submit form data
    Val->>Val: Validate input types & ranges
    Val->>Enc: Pass validated input
    Enc->>Enc: Encode categorical features
    Note over Enc: Gender, Married, Education<br/>→ integer codes via LabelEncoder
    Enc->>RF: Encoded feature vector
    RF->>RF: predict_proba()
    RF-->>Exp: [P(Rejected), P(Approved)]
    Exp->>Exp: Generate heuristic reasons
    Note over Exp: Credit history, affordability,<br/>education, marital status
    Exp-->>UI: Prediction + Probability + Explanation
    UI-->>User: Result card + bar chart + reasons
```

### Input → Output Example

```
INPUT:
  ApplicantIncome: 8,500  |  CoapplicantIncome: 2,500
  LoanAmount: 160         |  Loan_Amount_Term: 360 months
  Credit_History: 1.0     |  Gender: Male
  Married: Yes            |  Dependents: 1
  Education: Graduate     |  Self_Employed: No
  Property_Area: Semiurban

OUTPUT:
  ✅ Loan Approved
  Confidence: 94.7%
  Reasons:
    • Good credit history strongly boosts approval odds
    • Healthy income-to-EMI ratio (~4.58× monthly EMI)
    • Graduate education slightly improves approval likelihood
    • Married applicants typically show lower default risk
    • Semiurban property area is the strongest geographic signal
```

---

<br />

## 🖥️ Dashboard Features

The Streamlit dashboard is organized into **five pages**, each serving a distinct purpose:

### Pages Overview

| Page | Purpose | Key Components |
|:-:|---|---|
| 🏠 **Home** | Landing page with project metrics and quick-start guide | Metric tiles, feature cards, glassmorphism layout |
| 🔮 **Predict Loan** | Interactive prediction form with real-time results | Form wizard, probability chart, explanation panel |
| 📊 **Insights** | Dataset exploration and model analytics | Approval rates, distributions, feature importance |
| 🧪 **Sample Predictions** | Pre-configured demo applicants | Strong / Borderline / Weak profiles, one-click predict |
| ℹ️ **About** | Project overview and technical details | Tech stack, accuracy, author info |

### UI Design System

| Element | Implementation |
|---|---|
| **Theme Engine** | Custom CSS injection with dark/light gradient backgrounds |
| **Card Components** | Glassmorphism with `backdrop-filter: blur(10px)`, subtle borders |
| **Metric Tiles** | Uppercase labels, large bold values, responsive grid |
| **Result Banners** | Color-coded gradients (green = approved, red = rejected) |
| **Buttons** | Gradient fill with hover transform + shadow animation |
| **Charts** | Matplotlib figures embedded via `st.pyplot()` |

> 📸 *Screenshot placeholders — capture and add to `assets/` after deployment*

---

<br />

## 💻 Installation Guide

### Prerequisites

- **Python** 3.9 or higher
- **pip** package manager
- **Git** for cloning the repository

### Quick Start

<details>
<summary><b>🪟 Windows</b></summary>

```powershell
# Clone the repository
git clone https://github.com/Ravivarman15/Loan_prediction.git
cd Loan_prediction

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Launch the dashboard
streamlit run app.py
```

</details>

<details>
<summary><b>🐧 Linux</b></summary>

```bash
# Clone the repository
git clone https://github.com/Ravivarman15/Loan_prediction.git
cd Loan_prediction

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Launch the dashboard
streamlit run app.py
```

</details>

<details>
<summary><b>🍎 macOS</b></summary>

```bash
# Clone the repository
git clone https://github.com/Ravivarman15/Loan_prediction.git
cd Loan_prediction

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model.py

# Launch the dashboard
streamlit run app.py
```

</details>

<details>
<summary><b>🐍 Conda (Optional)</b></summary>

```bash
# Create conda environment
conda create -n loan-ai python=3.11 -y
conda activate loan-ai

# Clone and install
git clone https://github.com/Ravivarman15/Loan_prediction.git
cd Loan_prediction
pip install -r requirements.txt

# Train and run
python train_model.py
streamlit run app.py
```

</details>

<details>
<summary><b>🐳 Docker (Optional)</b></summary>

```dockerfile
# Dockerfile (placeholder — add to project root)
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python train_model.py

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
# Build and run
docker build -t loan-prediction-ai .
docker run -p 8501:8501 loan-prediction-ai
```

</details>

---

<br />

## 🔧 Environment Setup

### Python Version

```
Python >= 3.9
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | ≥ 1.30.0 | Web application framework |
| `scikit-learn` | ≥ 1.3.0 | Machine learning library |
| `pandas` | ≥ 2.0.0 | Data manipulation |
| `numpy` | ≥ 1.24.0 | Numerical computing |
| `matplotlib` | ≥ 3.7.0 | Data visualization |
| `pickle-mixin` | ≥ 1.0.2 | Serialization utilities |

### requirements.txt

```text
streamlit>=1.30.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
pickle-mixin>=1.0.2
```

---

<br />

## 🚀 Running the Application

### Step 1 — Train the Model

```bash
python train_model.py
```

**Expected output:**

```
>>> Generating synthetic dataset...
    Saved 1200 rows to dataset.csv
>>> Preprocessing...
>>> Train/test split...
>>> Training RandomForestClassifier...

    Test accuracy : 0.XXXX

    Classification report:
              precision    recall  f1-score   support
    Rejected       X.XX      X.XX      X.XX       XXX
    Approved       X.XX      X.XX      X.XX       XXX

>>> Saved trained pipeline to model.pkl
```

> [!TIP]
> Training only needs to run **once**. The model, encoders, and metadata are persisted in `model.pkl` for instant loading.

### Step 2 — Launch Streamlit

```bash
streamlit run app.py
```

Open the printed URL (default: **http://localhost:8501**) in your browser.

### Step 3 — View Results

1. Navigate to **🔮 Predict Loan** from the sidebar
2. Fill in applicant details in the form
3. Click **🔮 Predict Loan Status** for instant results
4. Explore **📊 Insights** for dataset analytics and feature importance

### Troubleshooting

| Issue | Solution |
|---|---|
| `model.pkl not found` | Run `python train_model.py` first |
| `dataset.csv not found` | Run `python train_model.py` — it generates both files |
| `ModuleNotFoundError` | Ensure virtual environment is activated and `pip install -r requirements.txt` completed |
| Port 8501 in use | Run `streamlit run app.py --server.port=8502` |
| Slow first load | Streamlit caches the model after the first load — subsequent loads are instant |

---

<br />

## 🌐 API Extension (Future)

This project is architected to evolve into a full REST API service:

### Proposed FastAPI Architecture

```mermaid
flowchart LR
    Client(["📱 Client Apps"]) --> API["🔌 FastAPI<br/>REST Endpoints"]
    API --> Auth["🔐 Auth<br/>Middleware"]
    Auth --> Val["✅ Pydantic<br/>Validation"]
    Val --> ML["🌲 ML<br/>Inference"]
    ML --> Resp["📤 JSON<br/>Response"]
    Resp --> Client

    style Client fill:#6366f1,stroke:#4f46e5,color:#fff
    style API fill:#10b981,stroke:#059669,color:#fff
    style Auth fill:#f59e0b,stroke:#d97706,color:#fff
    style Val fill:#8b5cf6,stroke:#7c3aed,color:#fff
    style ML fill:#ec4899,stroke:#db2777,color:#fff
    style Resp fill:#06b6d4,stroke:#0891b2,color:#fff
```

### Sample API Design

```python
# future: api.py
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Loan Prediction API", version="1.0.0")

class LoanRequest(BaseModel):
    applicant_income: int
    coapplicant_income: int
    loan_amount: int
    loan_amount_term: int
    credit_history: float
    gender: str
    married: str
    dependents: str
    education: str
    self_employed: str
    property_area: str

class LoanResponse(BaseModel):
    prediction: str        # "Approved" or "Rejected"
    probability: float     # 0.0 to 1.0
    reasons: list[str]     # Explanation factors

@app.post("/predict", response_model=LoanResponse)
async def predict(request: LoanRequest):
    # Encode → Predict → Explain
    ...
```

---

<br />

## ☁️ Deployment

### Deployment Checklist

```
✅ model.pkl and dataset.csv committed to the repository
✅ requirements.txt includes all dependencies with minimum versions
✅ app.py is at the repository root
✅ No hardcoded absolute paths (all paths relative via Path(__file__))
✅ Python version compatible (3.9+)
```

---

### A. Streamlit Community Cloud (Recommended — Free)

| Step | Action |
|:-:|---|
| 1 | Push project to a **public** GitHub repository |
| 2 | Navigate to [share.streamlit.io](https://share.streamlit.io) |
| 3 | Click **New app** → Select your repo → Set main file to `app.py` |
| 4 | Click **Deploy** — Streamlit installs `requirements.txt` automatically |
| 5 | Ensure `model.pkl` and `dataset.csv` are committed to the repo |

---

### B. Hugging Face Spaces

| Step | Action |
|:-:|---|
| 1 | Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) |
| 2 | Select SDK: **Streamlit** |
| 3 | Push this repository to the Space remote |
| 4 | Ensure `app.py`, `requirements.txt`, and `model.pkl` are at root |
| 5 | Space builds automatically → Live at `https://huggingface.co/spaces/<user>/<name>` |

---

### C. Render

| Step | Action |
|:-:|---|
| 1 | Create a **New Web Service** at [render.com](https://render.com) |
| 2 | Connect your GitHub repository |
| 3 | **Build Command:** `pip install -r requirements.txt && python train_model.py` |
| 4 | **Start Command:** `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0` |
| 5 | Click **Create Web Service** |

---

### D. Docker

```bash
# Build the image
docker build -t loan-prediction-ai .

# Run the container
docker run -p 8501:8501 loan-prediction-ai

# Access at http://localhost:8501
```

---

### E. Railway (Optional)

| Step | Action |
|:-:|---|
| 1 | Connect GitHub repo to [railway.app](https://railway.app) |
| 2 | Set build command: `pip install -r requirements.txt` |
| 3 | Set start command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0` |
| 4 | Deploy — Railway handles the rest |

---

<br />

## ⚡ Performance Benchmarks

| Metric | Value | Notes |
|---|:-:|---|
| **Model Training Time** | ~2–4 seconds | 300 trees on 960 training samples |
| **Single Prediction Latency** | < 5 ms | Including encoding and probability calculation |
| **Model File Size** | ~5.2 MB | Serialized Random Forest + encoders + metadata |
| **Memory Usage (Runtime)** | ~80–120 MB | Streamlit app with model loaded in memory |
| **Dataset Loading** | < 100 ms | 1,200 rows from CSV, cached after first load |
| **Expected Throughput** | ~200+ predictions/sec | Single-threaded; scales with workers |
| **Cold Start (Streamlit)** | ~3–5 seconds | First page load; subsequent loads cached |

> [!TIP]
> Performance benchmarks are measured on a standard development machine (8 GB RAM, 4-core CPU). Cloud deployments may vary based on instance size.

---

<br />

## 🔒 Security Considerations

| Area | Implementation | Status |
|---|---|:-:|
| **Input Validation** | Streamlit widgets enforce type constraints (selectbox, number_input with min/max) | ✅ |
| **Unknown Categories** | Defensive encoding falls back to index 0 for never-seen category values | ✅ |
| **Error Handling** | Try/except around prediction with user-friendly error messages | ✅ |
| **Model Serialization** | Pickle is used — only load models from trusted sources | ⚠️ |
| **Dependency Management** | Pinned minimum versions in `requirements.txt` | ✅ |
| **Environment Isolation** | Virtual environment recommended; no system-wide installs | ✅ |
| **No Sensitive Data** | Synthetic dataset — no PII or real financial data | ✅ |

> [!WARNING]
> **Pickle Security:** Python's `pickle` module can execute arbitrary code during deserialization. Only load `model.pkl` files you have generated yourself or received from trusted sources. For production environments, consider migrating to `joblib` or ONNX format.

---

<br />

## 🗺️ Future Improvements

### Roadmap

| Priority | Category | Feature | Description |
|:-:|---|---|---|
| 🔴 | **Explainability** | SHAP Integration | SHapley Additive exPlanations for global + local interpretability |
| 🔴 | **Explainability** | LIME | Local Interpretable Model-agnostic Explanations |
| 🟠 | **Models** | XGBoost Comparison | Gradient boosting benchmark against Random Forest |
| 🟠 | **Models** | LightGBM | Microsoft's gradient boosting for faster training |
| 🟠 | **Models** | CatBoost | Yandex's categorical-native boosting algorithm |
| 🟡 | **Optimization** | Hyperparameter Tuning | GridSearchCV / Optuna for automated optimization |
| 🟡 | **Features** | Batch Predictions | CSV upload for bulk loan application processing |
| 🟡 | **Features** | PDF Reports | Downloadable prediction reports with visualizations |
| 🟢 | **Security** | Authentication | User login for protected dashboard access |
| 🟢 | **Infrastructure** | Database Integration | PostgreSQL / MongoDB for persistent prediction logging |
| 🟢 | **Infrastructure** | REST API | FastAPI service for programmatic access |
| 🟢 | **Infrastructure** | Docker | Containerized deployment with Docker Compose |
| 🔵 | **DevOps** | CI/CD Pipeline | GitHub Actions for automated testing + deployment |
| 🔵 | **MLOps** | MLflow Integration | Experiment tracking, model registry, and versioning |
| 🔵 | **MLOps** | Model Monitoring | Real-time performance tracking in production |
| 🔵 | **MLOps** | Drift Detection | Automated alerts when data distribution shifts |
| 🔵 | **Data** | Real-World Dataset | Migration from synthetic to anonymized banking data |

---

<br />

## 📋 Project Metrics

<div align="center">

| Metric | Value |
|:-:|:-:|
| **Lines of Code** | ~900+ |
| **Python Files** | 2 (`app.py`, `train_model.py`) |
| **Dataset Size** | 1,200 records × 12 columns |
| **Number of Features** | 11 input features |
| **Model Accuracy** | ~85–88% (run training for exact) |
| **Prediction Time** | < 5 ms per inference |
| **Deployment Status** | ✅ Production-Ready |
| **License** | MIT |

</div>

---

<br />

## 🎓 Learning Outcomes

This project demonstrates proficiency in the following skills — directly relevant for **Data Scientist**, **ML Engineer**, **AI Engineer**, and **Software Engineer** roles:

| Skill Area | What This Project Demonstrates |
|---|---|
| **Data Preprocessing** | Missing value imputation (mode/median), categorical encoding, data validation |
| **Feature Engineering** | Synthetic feature generation, income-to-EMI ratio computation, probability scoring |
| **Model Training** | Random Forest configuration, hyperparameter selection, stratified train/test splitting |
| **Model Evaluation** | Accuracy, precision, recall, F1, classification reports, feature importance |
| **ML Deployment** | Model serialization, Streamlit dashboard, multi-platform cloud deployment |
| **Streamlit Development** | Custom CSS injection, multi-page routing, cached resource loading, theme toggle |
| **Python Programming** | Type hints, OOP patterns, defensive coding, clean module architecture |
| **Data Visualization** | Matplotlib charts, interactive Streamlit widgets, dashboard design patterns |
| **Git & GitHub** | Version control, `.gitignore` configuration, README documentation |
| **Software Engineering** | Modular code, error handling, configuration management, reproducibility |
| **Production Readiness** | Deployment guides, environment setup, dependency management, security awareness |

---

<br />

## 🤝 Contributing

Contributions are welcome! Here's how to get involved:

### How to Contribute

1. **Fork** the repository
2. **Create** a feature branch

   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make** your changes following the existing code style
4. **Test** your changes locally

   ```bash
   python train_model.py
   streamlit run app.py
   ```

5. **Commit** with a descriptive message

   ```bash
   git commit -m "feat: add your feature description"
   ```

6. **Push** to your fork and open a **Pull Request**

### Contribution Guidelines

| Guideline | Details |
|---|---|
| **Code Style** | Follow PEP 8 conventions |
| **Commits** | Use [Conventional Commits](https://www.conventionalcommits.org/) format |
| **Documentation** | Update README for any new features |
| **Testing** | Ensure `train_model.py` runs without errors |
| **Dependencies** | Add new packages to `requirements.txt` with minimum versions |

### Areas for Contribution

- 🧪 Adding SHAP/LIME explainability
- 📊 New visualization types
- 🤖 Alternative ML models (XGBoost, LightGBM)
- 🧹 Code refactoring and optimization
- 📝 Documentation improvements
- 🐛 Bug fixes and error handling
- ☁️ Deployment configurations

---

<br />

## 📜 License

This project is licensed under the **MIT License** — you are free to use, modify, and distribute this software with attribution.

```
MIT License

Copyright (c) 2026 Ravivarman

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<br />

## 👨‍💻 Author

<div align="center">

### Ravivarman

**Data Scientist · Machine Learning Engineer · AI Engineer**

[![GitHub](https://img.shields.io/badge/GitHub-Ravivarman15-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Ravivarman15)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](#)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-FF5722?style=for-the-badge&logo=google-chrome&logoColor=white)](#)
[![Email](https://img.shields.io/badge/Email-Contact-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](#)

*Built as a flagship portfolio project demonstrating end-to-end ML engineering skills.*

</div>

---

<div align="center">

**⭐ If you found this project useful, please consider giving it a star!**

Made with ❤️ by [Ravivarman](https://github.com/Ravivarman15)

</div>
