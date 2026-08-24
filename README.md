# 🎓 Student Exam Score Predictor

An interactive Machine Learning application that predicts a student's expected exam score using academic, learning, and lifestyle-related factors.

> ⚡ Developed using an AI-assisted rapid prototyping workflow, combining AI-powered development with hands-on implementation, testing, debugging, and refinement.

---

## 📌 About the Project

Student performance can be influenced by several factors such as study hours, class attendance, sleep, study methods, and exam difficulty.

This project uses Machine Learning to learn patterns from these factors and predict a student's expected exam score.

The trained model is integrated into a Streamlit web application where users can enter student details and instantly receive a predicted score.

*Checkout :* https://mark-prediction.streamlit.app/

---

## 🎯 Objectives

- Predict student exam scores using Machine Learning.
- Analyze academic and lifestyle-related factors.
- Build a simple and interactive prediction system.
- Implement an end-to-end Machine Learning workflow.
- Convert the trained ML model into a usable web application.

---

## 📊 Dataset

The dataset contains **20,000 student records** with **13 attributes**.

### Features

- Age
- Gender
- Course
- Study Hours
- Class Attendance
- Internet Access
- Sleep Hours
- Sleep Quality
- Study Method
- Facility Rating
- Exam Difficulty

### Target

`exam_score`

---

## 🤖 Machine Learning Workflow

```text
Dataset
   ↓
Data Exploration
   ↓
Feature Selection
   ↓
Data Preprocessing
   ↓
One-Hot Encoding
   ↓
Train/Test Split
   ↓
Linear Regression
   ↓
Model Evaluation
   ↓
Model Saving
   ↓
Streamlit Web Application
