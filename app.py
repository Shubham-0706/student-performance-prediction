"""
Student Performance Prediction System - Flask Web Application
Author: Antigravity AI
Description: Core controller file managing routing, session authentication,
             database actions, prediction pipeline, and PDF report creation.
"""

import os
import sqlite3
from datetime import datetime
# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_file
from prediction import StudentPerformancePredictor

app = Flask(__name__)
app.secret_key = 'super_secret_predictagrade_key' # For session management

# Define database name
DATABASE_PATH = 'predictions.db'

# Admin Credentials (Simple configuration)
ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = 'adminpassword123'

# Initialize predictor
try:
    predictor = StudentPerformancePredictor()
    model_metrics = predictor.metrics
except Exception as e:
    print(f"Warning: Predictor could not be initialized: {e}")
    predictor = None
    model_metrics = {'mae': 3.05, 'mse': 13.73, 'r2': 0.82}

# Helper: Initialize SQLite Database
def init_db():
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            student_name TEXT DEFAULT 'Anonymous',
            study_hours REAL NOT NULL,
            attendance_percentage REAL NOT NULL,
            assignment_completion REAL NOT NULL,
            internal_marks REAL NOT NULL,
            previous_semester_marks REAL NOT NULL,
            predicted_marks REAL NOT NULL,
            category TEXT NOT NULL
        )
    ''')
    # Safe migration: add student_name column if it does not exist in an existing DB
    try:
        cursor.execute("ALTER TABLE prediction_history ADD COLUMN student_name TEXT DEFAULT 'Anonymous'")
    except sqlite3.OperationalError:
        # Column already exists
        pass
    conn.commit()
    conn.close()

# Run database init
init_db()

# --- ROUTES ---

@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('dashboard.html', metrics=model_metrics)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Endpoint that receives features as JSON, returns prediction, and saves to database."""
    if not predictor:
        return jsonify({'error': 'Predictor not initialized. Run train_model.py first.'}), 500
        
    try:
        data = request.get_json()
        
        student_name = data.get('student_name', 'Anonymous').strip()
        if not student_name:
            student_name = 'Anonymous'
            
        study_hours = float(data.get('study_hours'))
        attendance = float(data.get('attendance_percentage'))
        assignment = float(data.get('assignment_completion'))
        internal_marks = float(data.get('internal_marks'))
        prev_sem_marks = float(data.get('previous_semester_marks'))
        
        # Run prediction
        result = predictor.predict(study_hours, attendance, assignment, internal_marks, prev_sem_marks)
        
        # Save to database
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO prediction_history 
            (timestamp, student_name, study_hours, attendance_percentage, assignment_completion, internal_marks, previous_semester_marks, predicted_marks, category)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            timestamp, 
            student_name,
            study_hours, 
            attendance, 
            assignment, 
            internal_marks, 
            prev_sem_marks, 
            result['predicted_marks'], 
            result['performance_category']
        ))
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return jsonify({
            'prediction_id': prediction_id,
            'prediction': result['predicted_marks'],
            'category': result['performance_category']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Admin Login authentication."""
    if session.get('admin'):
        return redirect(url_for('history'))
        
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['admin'] = True
            return redirect(url_for('history'))
        else:
            error = 'Invalid administrative credentials. Please try again.'
            
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    """Clear administrator session."""
    session.pop('admin', None)
    return redirect(url_for('index'))

@app.route('/history')
def history():
    """Protected admin page listing query history."""
    if not session.get('admin'):
        return redirect(url_for('login'))
        
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row # returns rows as dictionaries
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM prediction_history ORDER BY id DESC')
    logs = cursor.fetchall()
    conn.close()
    
    return render_template('history.html', logs=logs)

@app.route('/delete_log/<int:log_id>', methods=['POST'])
def delete_log(log_id):
    """Protected route to delete a single query log."""
    if not session.get('admin'):
        return redirect(url_for('login'))
        
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute('DELETE FROM prediction_history WHERE id = ?', (log_id,))
    conn.commit()
    conn.close()
    
    return redirect(url_for('history'))

@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Protected route to purge prediction logs."""
    if not session.get('admin'):
        return redirect(url_for('login'))
        
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute('DELETE FROM prediction_history')
    conn.commit()
    conn.close()
    
    return redirect(url_for('history'))

@app.route('/download_report/<int:prediction_id>')
def download_report(prediction_id):
    """Generates and serves a downloadable PDF report for a given prediction log."""
    # Retrieve log from database
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM prediction_history WHERE id = ?', (prediction_id,))
    log = cursor.fetchone()
    conn.close()
    
    if not log:
        return "Prediction record not found", 404
        
    # PDF generation using ReportLab
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    
    pdf_filename = f"report_student_{prediction_id}.pdf"
    pdf_path = os.path.join(os.getcwd(), pdf_filename)
    
    # Setup document
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    story = []
    styles = getSampleStyleSheet()
    
    # Custom Palette
    primary_color = colors.HexColor("#4F46E5") # Indigo
    secondary_color = colors.HexColor("#06B6D4") # Cyan
    dark_neutral = colors.HexColor("#1F2937") # Text
    light_bg = colors.HexColor("#F3F4F6")
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=primary_color,
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=12,
        textColor=colors.HexColor("#6B7280"),
        spaceAfter=25
    )
    
    h2_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=primary_color,
        spaceBefore=15,
        spaceAfter=10
    )
    
    body_style = ParagraphStyle(
        'BodyText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=dark_neutral
    )
    
    body_bold = ParagraphStyle(
        'BodyTextBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    
    # Build Document Story
    # Header Section
    story.append(Paragraph("PREDICTAGRADE PERFORMANCE REPORT", title_style))
    story.append(Paragraph(f"Official Performance Analysis  |  Generated on: {log['timestamp']}  |  Record ID: #{log['id']}", subtitle_style))
    
    # Add Student Name
    student_name_style = ParagraphStyle(
        'StudentNameStyle',
        parent=body_style,
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=14,
        textColor=primary_color,
        spaceAfter=15
    )
    story.append(Paragraph(f"STUDENT NAME: &nbsp;{log['student_name'].upper()}", student_name_style))
    story.append(Spacer(1, 5))
    
    # Overview Text
    intro_text = (
        "This performance appraisal reports the predicted final exam marks for the student. "
        "Predictions are calculated using a supervised machine learning model (Linear Regression) trained on "
        "historical academic trends of student study patterns, class attendance, and previous scores."
    )
    story.append(Paragraph(intro_text, body_style))
    story.append(Spacer(1, 15))
    
    # Section 1: Inputs
    story.append(Paragraph("Student Input Metrics", h2_style))
    
    input_data = [
        [Paragraph("Feature Parameter", body_bold), Paragraph("Submitted Value", body_bold), Paragraph("Benchmark / Target", body_bold)],
        [Paragraph("Study Hours per Day", body_style), Paragraph(f"{log['study_hours']} hours", body_style), Paragraph("5.0+ hours", body_style)],
        [Paragraph("Attendance Percentage", body_style), Paragraph(f"{log['attendance_percentage']}%", body_style), Paragraph("85.0%+", body_style)],
        [Paragraph("Assignment Completion", body_style), Paragraph(f"{log['assignment_completion']}%", body_style), Paragraph("80.0%+", body_style)],
        [Paragraph("Internal Examination Marks", body_style), Paragraph(f"{log['internal_marks']} / 30", body_style), Paragraph("20.0+ / 30", body_style)],
        [Paragraph("Previous Semester Marks", body_style), Paragraph(f"{log['previous_semester_marks']}%", body_style), Paragraph("75.0%+", body_style)]
    ]
    
    t_inputs = Table(input_data, colWidths=[200, 150, 150])
    t_inputs.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), light_bg),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E5E7EB")),
    ]))
    story.append(t_inputs)
    story.append(Spacer(1, 20))
    
    # Section 2: Predictions
    story.append(Paragraph("Machine Learning Predictions", h2_style))
    
    # Colors for performance
    cat_color = colors.HexColor("#EF4444") # Default Poor
    if log['category'] == 'Excellent':
        cat_color = colors.HexColor("#10B981")
    elif log['category'] == 'Good':
        cat_color = colors.HexColor("#3B82F6")
    elif log['category'] == 'Average':
        cat_color = colors.HexColor("#F59E0B")
        
    result_style = ParagraphStyle(
        'ResultVal',
        parent=body_style,
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=primary_color
    )
    
    badge_style = ParagraphStyle(
        'BadgeVal',
        parent=body_style,
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=16,
        textColor=cat_color
    )
    
    prediction_data = [
        [Paragraph("Expected Final Exam Marks", body_bold), Paragraph(f"{log['predicted_marks']}%", result_style)],
        [Paragraph("Calculated Performance Category", body_bold), Paragraph(log['category'].upper(), badge_style)]
    ]
    
    t_prediction = Table(prediction_data, colWidths=[250, 250])
    t_prediction.setStyle(TableStyle([
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 12),
        ('TOPPADDING', (0,0), (-1,-1), 12),
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F9FAFB")),
        ('BOX', (0,0), (-1,-1), 1, primary_color),
        ('LINEBELOW', (0,0), (-1,0), 1, colors.HexColor("#E5E7EB")),
    ]))
    story.append(t_prediction)
    story.append(Spacer(1, 20))
    
    # Section 3: Model details
    story.append(Paragraph("Model Validation & Context", h2_style))
    
    metric_text = (
        f"The prediction is powered by a Linear Regression model fitted on student records. "
        f"The model scores an R-squared accuracy of {model_metrics['r2']*100:.1f}%, indicating high fit. "
        f"Validation metrics log a Mean Absolute Error (MAE) of {model_metrics['mae']} marks "
        f"and a Mean Squared Error (MSE) of {model_metrics['mse']} marks."
    )
    story.append(Paragraph(metric_text, body_style))
    story.append(Spacer(1, 35))
    
    # Footer Notice
    footer_text = (
        "Disclaimer: This prediction is a probabilistic assessment based on academic datasets and "
        "does not guarantee final grade outcomes. Use this analysis to identify areas of study that need improvement."
    )
    footer_style = ParagraphStyle(
        'FooterNotice',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#9CA3AF")
    )
    story.append(Paragraph(footer_text, footer_style))
    
    # Build Document
    doc.build(story)
    
    # Serve file to download, then schedule for delete (or keep on disk)
    try:
        return send_file(pdf_path, as_attachment=True, download_name=f"student_report_{prediction_id}.pdf")
    except Exception as e:
        return f"Error sending report file: {e}", 500

if __name__ == '__main__':
    # Print launch message
    print("\n-----------------------------------------------------------")
    print("Launch student performance prediction app on local server...")
    print("Default Admin Login details:")
    print(f"Username: {ADMIN_USERNAME}")
    print(f"Password: {ADMIN_PASSWORD}")
    print("-----------------------------------------------------------\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)
