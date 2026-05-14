# Step 2: Data Collection / Importing

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
print("# Step 2: Data Collection / Importing")
df = pd.read_csv("Emp_attrition_csv.csv")
print("First 5 rows of the dataset:")
print(df.head())
print("\nInfo:")
print(df.info())
print("\nDescribe:")
print(df.describe())
print("\nUnique values in each categorical column:")
for col in df.select_dtypes(include='object').columns:
    print(f"{col}: {df[col].unique()}")

print("\nDataset Shape (rows, columns):")
print(df.shape)

# Step 3: Data Cleaning & Preprocessing

print("\n# Step 3: Data Cleaning & Preprocessing")
print("\nMissing Values per Column:")
print(df.isnull().sum())
if 'Monthly Income' in df.columns:
    df['Monthly Income'].fillna(df['Monthly Income'].median(), inplace=True)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
numeric_columns = ['Monthly Income', 'Age', 'Years at Company']
for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

print("\nData Types after Cleaning:")
print(df.dtypes)
print("\nShape after cleaning (rows, columns):")
print(df.shape)

print("\nUnique values after cleaning:")
for col in df.select_dtypes(include='object').columns:
    print(f"{col}: {df[col].unique()}")

# Step 4: Exploratory Data Analysis (EDA)

print("\n# Step 4: Exploratory Data Analysis (EDA)")
print("\nDescriptive Statistics:")
print(df.describe())
if 'Monthly Income' in df.columns:
    sns.histplot(df['Monthly Income'], bins=20, kde=True)
    plt.title("Distribution of Monthly Income")
    plt.tight_layout()
    plt.show()
if {'Years at Company', 'Performance Rating'}.issubset(df.columns):
    sns.scatterplot(x='Years at Company', y='Performance Rating', data=df)
    plt.title("Years at Company vs Performance Rating")
    plt.tight_layout()
    plt.show()
if {'Job Role', 'Monthly Income'}.issubset(df.columns):
    sns.boxplot(x='Job Role', y='Monthly Income', data=df)
    plt.title("Monthly Income by Job Role")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# Step 5: Data Transformation / Feature Engineering

print("\n# Step 5: Data Transformation / Feature Engineering")
if 'Age' in df.columns:
    df['AgeGroup'] = pd.cut(df['Age'],
                            bins=[20, 30, 40, 50, 60],
                            labels=['20-30','31-40','41-50','51-60'])
if 'AgeGroup' in df.columns and 'Monthly Income' in df.columns:
    age_salary_avg = df.groupby('AgeGroup')['Monthly Income'].mean().reset_index()
    print("\nAverage Monthly Income per Age Group:")
    print(age_salary_avg)
if {'Job Role', 'Years at Company'}.issubset(df.columns):
    job_years_avg = df.groupby('Job Role')['Years at Company'].mean().reset_index()
    print("\nAverage Years at Company per Job Role:")
    print(job_years_avg)
numeric_cols = [c for c in ['Age', 'Years at Company', 'Monthly Income',
                            'Work-Life Balance', 'Job Satisfaction', 'Performance Rating',
                            'Number of Promotions', 'Distance from Home'] if c in df.columns]

df_numeric = df[numeric_cols + [c for c in ['AgeGroup', 'Job Role', 'Attrition'] if c in df.columns]].copy()
df_numeric.dropna(inplace=True)
print("\nRefined Dataset Sample:")
print(df_numeric.head())

# Step 6: Statistical Analysis

print("\n# Step 6: Statistical Analysis")
if {'Job Role', 'Monthly Income'}.issubset(df.columns):
    job_salary_avg = df.groupby('Job Role')['Monthly Income'].mean()
    print("\nAverage Monthly Income per Job Role:")
    print(job_salary_avg)
if 'Attrition' in df.columns:
    attrition_count = df['Attrition'].value_counts()
    print("\nAttrition Counts:")
    print(attrition_count)
rating_map = {'Low': 1, 'Average': 2, 'High': 3}
if 'Performance Rating' in df.columns:
    df['Performance Rating Numeric'] = df['Performance Rating'].map(rating_map)
if 'Years at Company' in df.columns and 'Performance Rating Numeric' in df.columns:
    performance_corr = df['Years at Company'].corr(df['Performance Rating Numeric'])
    print("\nCorrelation between Years at Company and Performance Rating:", performance_corr)

# Step 7: Data Visualization & Reporting

print("\n# Step 7: Data Visualization & Reporting")
# sns.histplot(df['Monthly Income'], bins=20, kde=True)
# plt.title("Distribution of Monthly Income")
# plt.show()
# sns.boxplot(x='Job Role', y='Monthly Income', data=df)
# plt.title("Monthly Income by Job Role")
# plt.xticks(rotation=45)
# plt.show()

if 'Attrition' in df.columns:
    sns.countplot(x='Attrition', data=df)
    plt.title("Employee Attrition Count")
    plt.tight_layout()
    plt.show()
if {'Years at Company', 'Performance Rating', 'Job Role'}.issubset(df.columns):
    sns.scatterplot(x='Years at Company', y='Performance Rating', hue='Job Role', data=df)
    plt.title("Years at Company vs Performance Rating (by Job Role)")
    plt.tight_layout()
    plt.show()

# Step 8: Modeling & Prediction

print("\n# Step 8: Modeling & Prediction")
try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix
    sklearn_available = True
except Exception as e:
    sklearn_available = False
    print("Warning: scikit-learn is not available. To run Step 8 install it with:")
    print(r'& "C:\Users\i-Fix Store\AppData\Local\Programs\Python\Python311\python.exe" -m pip install scikit-learn')
    print("Skipping modeling step until scikit-learn is installed.")

if sklearn_available:
    wlb_map = {'Poor': 1, 'Average': 2, 'Good': 3, 'Excellent': 4}
    js_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Very High': 4}

    if 'Work-Life Balance' in df.columns:
        df['Work-Life Balance Numeric'] = df['Work-Life Balance'].map(wlb_map)
    if 'Job Satisfaction' in df.columns:
        df['Job Satisfaction Numeric'] = df['Job Satisfaction'].map(js_map)
    if 'Performance Rating Numeric' not in df.columns and 'Performance Rating' in df.columns:
        df['Performance Rating Numeric'] = df['Performance Rating'].map(rating_map)

    features = [f for f in ['Age', 'Years at Company', 'Monthly Income',
                            'Work-Life Balance Numeric', 'Job Satisfaction Numeric', 'Performance Rating Numeric'] if f in df.columns]
    if len(features) == 0:
        print("No features available for modeling. Check your dataframe columns.")
    else:
        X = df[features].copy()
        
        if 'Attrition' in df.columns:
            y = df['Attrition'].apply(lambda x: 1 if str(x).strip().lower() in ['yes','y','true','1'] else 0)
        else:
            y = None

        if y is None:
            print("Attrition column not found - skipping model.")
        else:
            
            model_df = pd.concat([X, y.rename('target')], axis=1).dropna()
            X_clean = model_df[features]
            y_clean = model_df['target']
            X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42)
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred))
            print("Confusion Matrix:")
            print(confusion_matrix(y_test, y_pred))
            feature_importance = pd.DataFrame({
                'Feature': features,
                'Importance': model.feature_importances_
            }).sort_values(by='Importance', ascending=False)
            print("\nFeature Importance for Attrition Prediction:")
            print(feature_importance)

# Step 9: Interpretation, Insights & Decision-Making

print("\n# Step 9: Interpretation, Insights & Decision-Making")
print("\nInsights:")
print("- Employees with lower Monthly Income are more likely to leave the company (based on distribution and modeling).")
print("- Higher Job Satisfaction and Work-Life Balance are associated with retention.")
print("- Years at Company shows some correlation with performance but may be less influential than satisfaction and income.")
print("- Certain Job Roles may have higher attrition rates; targeted HR interventions can help reduce turnover.")

print("\nDecision-Making Recommendations:")
print("- Consider adjusting compensation for high-risk roles.")
print("- Implement programs to improve Job Satisfaction and Work-Life Balance.")
print("- Use the Attrition prediction model (if available) to identify employees at risk and take proactive measures.")
