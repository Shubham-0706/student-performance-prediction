"""
Student Performance Prediction System - Prediction Service
Author: Antigravity AI
Description:
Handles loading the serialized model and scaler, preprocessing new user input, 
making predictions, and categorizing student performance.
"""

import os
import pickle
import numpy as np
import pandas as pd

class StudentPerformancePredictor:
    def __init__(self, model_path='model.pkl'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.features = None
        self.medians = None
        self.metrics = None
        self.load_model()
        
    def load_model(self):
        """Loads the pickled model, scaler, features, and metrics."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file '{self.model_path}' not found. Please run train_model.py first.")
            
        with open(self.model_path, 'rb') as f:
            data = pickle.load(f)
            
        self.model = data['model']
        self.scaler = data['scaler']
        self.features = data['features']
        self.medians = data['medians']
        self.metrics = data['metrics']
        
    def predict(self, study_hours, attendance, assignment, internal_marks, prev_sem_marks):
        """
        Takes raw features, applies scaling, performs prediction, 
        clamps to [0, 100], and determines the performance category.
        
        Parameters:
        - study_hours: float
        - attendance: float
        - assignment: float
        - internal_marks: float
        - prev_sem_marks: float
        
        Returns:
        A dictionary containing:
        - predicted_marks: float (rounded to 2 decimal places)
        - performance_category: str (Excellent, Good, Average, Poor)
        - features: dict (raw features used)
        - metrics: dict (R2, MAE, MSE model metrics)
        """
        if self.model is None or self.scaler is None:
            self.load_model()
            
        # Create input DataFrame with matching columns
        input_data = pd.DataFrame([{
            'Study_Hours': float(study_hours),
            'Attendance_Percentage': float(attendance),
            'Assignment_Completion': float(assignment),
            'Internal_Marks': float(internal_marks),
            'Previous_Semester_Marks': float(prev_sem_marks)
        }])
        
        # Scale features using the trained scaler
        input_scaled = self.scaler.transform(input_data)
        
        # Predict marks
        predicted_val = self.model.predict(input_scaled)[0]
        
        # Clamp predicted value between 0 and 100
        predicted_marks = float(np.clip(predicted_val, 0, 100))
        predicted_marks = round(predicted_marks, 2)
        
        # Determine category
        if predicted_marks >= 85:
            category = "Excellent"
        elif predicted_marks >= 70:
            category = "Good"
        elif predicted_marks >= 50:
            category = "Average"
        else:
            category = "Poor"
            
        return {
            'predicted_marks': predicted_marks,
            'performance_category': category,
            'features': {
                'study_hours': study_hours,
                'attendance': attendance,
                'assignment': assignment,
                'internal_marks': internal_marks,
                'prev_sem_marks': prev_sem_marks
            },
            'metrics': self.metrics
        }
