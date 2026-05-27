"""
Student Performance Prediction System - Model Training Script
Author: Antigravity AI
Description:
1. Generates a synthetic dataset of student details (600 records) with realistic distributions.
2. Injects random missing values and shows how to handle them (imputation).
3. Conducts feature selection (correlation analysis).
4. Splits dataset into train & test sets and normalizes features using StandardScaler.
5. Trains a Linear Regression model.
6. Evaluates using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R2 Score.
7. Generates Matplotlib & Seaborn charts for static visualization.
8. Saves the trained model, scaler, and metadata to model.pkl using pickle.
"""

import os
import pickle
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set style for high quality plots
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.family'] = 'sans-serif'

# 1. Dataset Generation
def generate_synthetic_data(num_samples=600, random_seed=42):
    np.random.seed(random_seed)
    
    print(f"Generating synthetic dataset of {num_samples} student records...")
    
    # Feature distributions
    study_hours = np.random.uniform(1.0, 10.0, num_samples) # 1 to 10 hours per day
    attendance = np.random.uniform(60.0, 100.0, num_samples) # 60% to 100% attendance
    assignment_completion = np.random.uniform(50.0, 100.0, num_samples) # 50% to 100% assignment completion
    internal_marks = np.random.uniform(10.0, 30.0, num_samples) # 10 to 30 marks
    prev_sem_marks = np.random.uniform(40.0, 100.0, num_samples) # 40 to 100 marks
    
    # Calculate final exam marks based on a realistic linear formula with random noise
    # Target: 0 to 100 marks
    # High study hours, high attendance, high internal marks lead to high final marks
    noise = np.random.normal(0, 3.5, num_samples)
    final_exam_marks = (
        2.5 * study_hours + 
        0.25 * attendance + 
        0.12 * assignment_completion + 
        0.85 * internal_marks + 
        0.22 * prev_sem_marks + 
        noise
    )
    
    # Standardize scaling factor (e.g. adjust offset so average student gets about 60-70 marks)
    # Let's adjust offset by subtracting 25 to make the distribution realistic and bound it to 0-100
    final_exam_marks = final_exam_marks - 22.0
    final_exam_marks = np.clip(final_exam_marks, 0, 100) # Ensure marks are bounded between 0 and 100
    
    # Create DataFrame
    df = pd.DataFrame({
        'Study_Hours': study_hours,
        'Attendance_Percentage': attendance,
        'Assignment_Completion': assignment_completion,
        'Internal_Marks': internal_marks,
        'Previous_Semester_Marks': prev_sem_marks,
        'Final_Exam_Marks': final_exam_marks
    })
    
    # 2. Inject Missing Values (to demonstrate handling of missing values)
    # We will replace about 2% of the values in features with NaN randomly
    for col in df.columns[:-1]: # exclude target variable
        mask = np.random.rand(len(df)) < 0.02
        df.loc[mask, col] = np.nan
        
    # Save the synthetic dataset
    csv_path = 'student_performance.csv'
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved to '{csv_path}'. Successfully injected random NaNs.")
    return df

# 2. Preprocess Data and Train Model
def train_and_evaluate():
    # Load dataset
    df = pd.read_csv('student_performance.csv')
    print("\nInitial Dataset Summary:")
    print(df.info())
    print("\nMissing values per column before preprocessing:")
    print(df.isnull().sum())
    
    # Handle Missing Values: Impute with median
    medians = {}
    for col in df.columns:
        median_val = df[col].median()
        medians[col] = median_val
        df[col] = df[col].fillna(median_val)
        
    print("\nMissing values per column after imputation:")
    print(df.isnull().sum())
    
    # 3. Feature Selection
    # Look at correlation with the target variable
    correlation_matrix = df.corr()
    print("\nFeature Correlation with Final_Exam_Marks:")
    print(correlation_matrix['Final_Exam_Marks'].sort_values(ascending=False))
    
    # All features show high/moderate positive correlation, which is perfect. 
    # Therefore, we select all features for our prediction.
    feature_cols = ['Study_Hours', 'Attendance_Percentage', 'Assignment_Completion', 'Internal_Marks', 'Previous_Semester_Marks']
    X = df[feature_cols]
    y = df['Final_Exam_Marks']
    
    # 4. Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nData split completed: Training set: {X_train.shape[0]}, Test set: {X_test.shape[0]}")
    
    # Scale Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Train Linear Regression Model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    print("\nModel training successful!")
    
    # 6. Evaluate Model
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\nModel Evaluation Metrics:")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R-squared (R2 Score): {r2:.4f}")
    
    # Create static image directories if they don't exist
    os.makedirs('static/images', exist_ok=True)
    
    # 7. Generate Visualizations
    # Chart 1: Study hours vs Final Marks
    plt.figure()
    sns.regplot(x=df['Study_Hours'], y=df['Final_Exam_Marks'], color='#4F46E5', 
                scatter_kws={'alpha':0.5, 'color': '#818CF8'}, line_kws={'color': '#4F46E5'})
    plt.title('Study Hours per Day vs Final Exam Marks', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Study Hours per Day', fontsize=12)
    plt.ylabel('Final Exam Marks', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/study_hours_vs_marks.png', dpi=150)
    plt.close()
    
    # Chart 2: Attendance vs Final Marks
    plt.figure()
    sns.regplot(x=df['Attendance_Percentage'], y=df['Final_Exam_Marks'], color='#10B981',
                scatter_kws={'alpha':0.5, 'color': '#34D399'}, line_kws={'color': '#10B981'})
    plt.title('Attendance Percentage vs Final Exam Marks', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Attendance %', fontsize=12)
    plt.ylabel('Final Exam Marks', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/attendance_vs_marks.png', dpi=150)
    plt.close()
    
    # Chart 3: Feature Importance (Coefficients)
    plt.figure()
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance (Coefficient)': model.coef_
    }).sort_values(by='Importance (Coefficient)', ascending=False)
    
    sns.barplot(x='Importance (Coefficient)', y='Feature', data=importance_df, palette='viridis')
    plt.title('Model Coefficients (Feature Importance)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Coefficient Value', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/feature_importance.png', dpi=150)
    plt.close()
    
    print("\nVisualizations saved successfully in 'static/images/'.")
    
    # 8. Save model and metadata using pickle
    model_data = {
        'model': model,
        'scaler': scaler,
        'features': feature_cols,
        'medians': medians,
        'metrics': {
            'mae': round(mae, 2),
            'mse': round(mse, 2),
            'r2': round(r2, 2)
        }
    }
    
    with open('model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print("Trained model and preprocessing metadata successfully saved to 'model.pkl'.")

if __name__ == "__main__":
    generate_synthetic_data()
    train_and_evaluate()
