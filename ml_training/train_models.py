import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

def create_smart_nudge_model(csv_path=None):
    """
    Inputs: timeOfDay, dayOfWeek, activityState, timeSinceLastCompletion
    Output: Engagement Probability (float between 0 and 1)
    """
    if csv_path and os.path.exists(csv_path):
        print(f"Loading real data for Smart Nudge Model from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Parse timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        
        # 1. timeOfDay (Hour / 24.0)
        time_of_day = (df['timestamp'].dt.hour / 24.0).astype(np.float32)
        
        # 2. dayOfWeek (Day / 7.0)
        day_of_week = (df['timestamp'].dt.dayofweek / 7.0).astype(np.float32)
        
        # 3. activityState (using is_work_hours as proxy)
        activity_state = df['is_work_hours'].astype(np.float32)
        
        # 4. timeSinceLastCompletion (hours since last notification)
        time_since_last = (df['timestamp'].diff().dt.total_seconds() / 3600.0).fillna(0).astype(np.float32)
        
        X_train = np.column_stack((time_of_day, day_of_week, activity_state, time_since_last))
        
        # Target: didEngage (1 if user responded within 60 seconds)
        y_train = np.where(df['response_time_sec'] < 60, 1.0, 0.0).astype(np.float32)
    else:
        print("Generating synthetic data for Smart Nudge Model...")
        X_train = np.random.rand(1000, 4).astype(np.float32)
        y_train = np.where(np.sum(X_train, axis=1) > 2.0, 0.8, 0.2).astype(np.float32)

    print("Building and training Smart Nudge Model...")
    model = keras.Sequential([
        keras.layers.Dense(8, activation='relu', input_shape=(4,)),
        keras.layers.Dense(4, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid') # Sigmoid ensures output is 0-1
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=5, verbose=0)
    
    return model

def create_relapse_prediction_model(csv_path=None):
    """
    Inputs: currentStreakLength, completionRatio, responseTime
    Output: Churn Probability (float between 0 and 1)
    """
    if csv_path and os.path.exists(csv_path):
        print(f"Loading real data for Relapse Prediction Model from {csv_path}...")
        df = pd.read_csv(csv_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        streaks = []
        ratios = []
        responses = []
        relapses = []
        
        current_streak = 0
        total_success = 0
        
        for i, row in df.iterrows():
            is_success = 1 if row['Workout_Duration_Min'] > 0 else 0
            
            # Record features based on state *prior* to today's outcome
            streaks.append(current_streak)
            ratio = (total_success / i) if i > 0 else 0
            ratios.append(ratio)
            # Simulate response time feature
            responses.append(row['Screen_Time_Hours'] * 10) 
            
            # Target: Did they relapse today? (Fail after a streak of at least 3)
            relapse = 1 if (current_streak >= 3 and is_success == 0) else 0
            relapses.append(relapse)
            
            # Update state for next day
            if is_success:
                current_streak += 1
                total_success += 1
            else:
                current_streak = 0
                
        df['currentStreakLength'] = streaks
        df['completionRatio'] = ratios
        df['responseTime'] = responses
        df['didRelapse'] = relapses
        
        X_train = df[['currentStreakLength', 'completionRatio', 'responseTime']].values.astype(np.float32)
        y_train = df['didRelapse'].values.astype(np.float32)
    else:
        print("Generating synthetic data for Relapse Prediction Model...")
        X_train = np.random.rand(1000, 3).astype(np.float32)
        y_train = np.where((X_train[:, 0] < 0.3) & (X_train[:, 1] < 0.3), 0.9, 0.1).astype(np.float32)

    print("Building and training Relapse Prediction Model...")
    model = keras.Sequential([
        keras.layers.Dense(8, activation='relu', input_shape=(3,)),
        keras.layers.Dense(4, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid') # Sigmoid ensures output is 0-1
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=5, verbose=0)
    
    return model

def create_addiction_prediction_model(csv_path=None):
    """
    Inputs: screenTimeHours
    Output: Addiction Score (float between 0 and 1)
    """
    if csv_path and os.path.exists(csv_path):
        print(f"Loading real data for Addiction Prediction Model from {csv_path}...")
        df = pd.read_csv(csv_path)
        # Using Daily_Screen_Time_Hours as input
        X_train = df[['Daily_Screen_Time_Hours']].values.astype(np.float32)
        
        # This dataset doesn't have an explicit 'addicted_label', so we generate a sensible one for training:
        # If daily screen time > 5 hours, we treat it as high addiction (closer to 1.0)
        y_train = np.where(X_train[:, 0] > 5.0, 0.8, 0.2).astype(np.float32)
    else:
        print("Generating synthetic data for Addiction Prediction Model...")
        # 1000 samples of screen time between 0 and 12 hours
        X_train = (np.random.rand(1000, 1) * 12).astype(np.float32)
        # If screen time > 6 hours, score is closer to 1
        y_train = np.where(X_train[:, 0] > 6.0, 0.8, 0.2).astype(np.float32)

    print("Building and training Addiction Prediction Model...")
    model = keras.Sequential([
        keras.layers.Dense(8, activation='relu', input_shape=(1,)),
        keras.layers.Dense(4, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid') # Sigmoid ensures output is 0-1
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=5, verbose=0)
    
    return model

def export_to_tflite(model, output_path):
    print(f"Exporting model to {output_path}...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    print("Export complete.")

if __name__ == "__main__":
    assets_dir = "../app/src/main/assets"
    
    nudge_csv = "/home/josh/.cache/kagglehub/datasets/prince7489/smartphone-notifications-dataset/versions/1/smartphone_notifications_productivity_dataset.csv"
    relapse_csv = "relapse_dataset.csv"
    
    # 1. Smart Nudge Model
    smart_nudge_model = create_smart_nudge_model(csv_path=nudge_csv)
    export_to_tflite(smart_nudge_model, os.path.join(assets_dir, "smart_nudge_model.tflite"))
    
    print("-" * 30)
    
    # 2. Relapse Prediction Model
    
    relapse_csv = "/home/josh/.cache/kagglehub/datasets/uthaya1995/90-day-habit-tracker-for-personal-growth/versions/1/90_day_habit_tracker.csv"
    relapse_model = create_relapse_prediction_model(csv_path=relapse_csv)
    export_to_tflite(relapse_model, os.path.join(assets_dir, "relapse_prediction_model.tflite"))
    
    print("-" * 30)
    
    # 3. Addiction Prediction Model
    addiction_csv = "../dataset/mobile_usage_behavioral_analysis.csv"
    addiction_model = create_addiction_prediction_model(csv_path=addiction_csv)
    
    # Export it (might export to Kaggle working directory depending on where you run this)
    export_to_tflite(addiction_model, os.path.join(assets_dir, "addiction_prediction_model.tflite"))
    
    print("Successfully trained and exported all models to the Android assets directory!")
