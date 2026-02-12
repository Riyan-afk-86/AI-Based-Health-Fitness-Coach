from flask import Flask, render_template, request, redirect, url_for, session, flash, Response, jsonify
import pandas as pd
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3
import hashlib
import os
import openai
from dotenv import load_dotenv
import cv2
from pose_tracker import PoseTracker
import json
import logging

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Secret key for session management

# Create pose tracker instance
pose_tracker = PoseTracker()

# Set up OpenAI API
openai.api_key = os.getenv('OPENAI_API_KEY')

# Initialize SQLite database
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL)''')
    conn.commit()
    conn.close()

init_db()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, hashed_password):
    return hash_password(password) == hashed_password

def get_user(username):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE username = ?', (username,))
    user = c.fetchone()
    conn.close()
    return user

def create_user(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    try:
        c.execute('INSERT INTO users (username, password) VALUES (?, ?)',
                 (username, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

# Load datasets
diet_df = pd.read_csv('dataset/dietfood.csv')
exercise_df = pd.read_csv('dataset/megaGymDataset.csv')

def calculate_calories(age, gender, height, weight, goal):
    bmr = 10 * weight + 6.25 * height - 5 * age + (5 if gender == 'male' else -161)
    return bmr + (500 if goal == 'muscle gain' else -500 if goal == 'weight loss' else 0)

def extract_macros(nutritional_info):
    macros = {'Calories': 0, 'Protein': 0, 'Carbs': 0, 'Fats': 0}
    matches = re.findall(r'(Calories|Protein|Carbs|Fats):\s*(\d+)', nutritional_info)
    return pd.Series({k: float(v) for k, v in matches})

# Apply macro extraction once
macros_df = diet_df['Nutritional Values (per serving)'].apply(extract_macros)
diet_df = pd.concat([diet_df, macros_df], axis=1)

def is_vegetarian(meal_name):
    # Get the category for the meal from the dataset
    meal_category = diet_df[diet_df['Meal Name'] == meal_name]['Category'].iloc[0]
    return meal_category == 'Vegetarian'

def get_meal_recommendations(user_info, dietary_preference, meal_type, calories_limit):
    # Filter meals based on dietary preference using Category column only
    if dietary_preference == 'Veg':
        filtered_df = diet_df[diet_df['Category'] == 'Vegetarian']
    else:
        filtered_df = diet_df[diet_df['Category'] == 'Non-Vegetarian']

    # Filter by meal type and calories
    meal_options = filtered_df[
        (filtered_df['Meal Type'] == meal_type) & 
        (filtered_df['Calories'] <= calories_limit)
    ]

    if len(meal_options) == 0:
        return None

    # Create feature matrix for similarity calculation
    features = ['Calories', 'Protein', 'Carbs', 'Fats']
    feature_matrix = meal_options[features].values

    # Calculate ideal nutrient distribution based on user's goal
    if user_info['goal'] == 'weight loss':
        ideal_ratio = {'Protein': 0.4, 'Carbs': 0.3, 'Fats': 0.3}
    elif user_info['goal'] == 'muscle gain':
        ideal_ratio = {'Protein': 0.5, 'Carbs': 0.4, 'Fats': 0.1}
    else:  # maintenance
        ideal_ratio = {'Protein': 0.3, 'Carbs': 0.4, 'Fats': 0.3}

    # Calculate ideal nutrient values
    ideal_nutrients = {
        'Calories': calories_limit,
        'Protein': calories_limit * ideal_ratio['Protein'] / 4,  # 4 calories per gram
        'Carbs': calories_limit * ideal_ratio['Carbs'] / 4,      # 4 calories per gram
        'Fats': calories_limit * ideal_ratio['Fats'] / 9         # 9 calories per gram
    }

    # Calculate similarity scores
    ideal_vector = np.array([ideal_nutrients[feature] for feature in features])
    similarity_scores = np.zeros(len(meal_options))
    
    for i, meal_features in enumerate(feature_matrix):
        # Calculate cosine similarity between ideal and meal features
        similarity_scores[i] = cosine_similarity(
            ideal_vector.reshape(1, -1),
            meal_features.reshape(1, -1)
        )[0][0]

    # Get top 3 most similar meals
    top_indices = np.argsort(similarity_scores)[-3:][::-1]
    recommended_meals = meal_options.iloc[top_indices]

    return recommended_meals

def recommend_meals(user_info, diet_df, dietary_preference):
    daily_calories = calculate_calories(user_info['age'], user_info['gender'], user_info['height'], user_info['weight'], user_info['goal'])
    calories_per_meal = daily_calories / 3

    # Generate a weekly meal plan
    weekly_plan = {}
    used_meals = set()  # Track used meals to avoid repetition
    
    for day in range(1, 8):
        day_plan = {}
        for meal_type in ['Breakfast', 'Lunch', 'Dinner']:
            # Get AI-recommended meals
            recommended_meals = get_meal_recommendations(user_info, dietary_preference, meal_type, calories_per_meal)
            
            if recommended_meals is not None:
                # Filter out already used meals
                available_meals = recommended_meals[~recommended_meals['Meal Name'].isin(used_meals)]
                
                if len(available_meals) > 0:
                    # Get the best matching meal that hasn't been used
                    meal = available_meals.iloc[0]
                    used_meals.add(meal['Meal Name'])
                    
                    # Add recipe instructions and video ID
                    meal_dict = meal.to_dict()
                    meal_dict['Recipe'] = diet_df[diet_df['Meal Name'] == meal['Meal Name']]['Instructions'].iloc[0]
                    meal_dict['VideoId'] = get_recipe_video_id(meal['Meal Name'])
                    day_plan[meal_type] = [meal_dict]
                else:
                    # If all recommended meals have been used, reset the used_meals set
                    used_meals.clear()
                    meal = recommended_meals.iloc[0]
                    used_meals.add(meal['Meal Name'])
                    
                    meal_dict = meal.to_dict()
                    meal_dict['Recipe'] = diet_df[diet_df['Meal Name'] == meal['Meal Name']]['Instructions'].iloc[0]
                    meal_dict['VideoId'] = get_recipe_video_id(meal['Meal Name'])
                    day_plan[meal_type] = [meal_dict]
            else:
                # Show only one "No suitable meal found" message
                day_plan[meal_type] = [{
                    'Meal Name': 'No suitable meal found',
                    'Calories': 0,
                    'Protein': 0,
                    'Carbs': 0,
                    'Fats': 0,
                    'Recipe': 'No recipe available',
                    'VideoId': None
                }]
        weekly_plan[f'Day {day}'] = day_plan

    return weekly_plan

def process_exercise_data(df):
    """Process and clean the exercise dataset"""
    # Drop rows with missing values in important columns
    df = df.dropna(subset=['Title', 'Type', 'BodyPart', 'Equipment', 'Level'])
    
    # Fill missing ratings with average
    df['Rating'] = df['Rating'].fillna(df['Rating'].mean())
    
    # Clean and standardize the Level column
    df['Level'] = df['Level'].str.lower()
    df['Level'] = df['Level'].replace({
        'beginner': 'beginner',
        'intermediate': 'moderate',
        'advanced': 'athlete',
        'expert': 'athlete'
    })
    
    # Clean and standardize the Type column
    df['Type'] = df['Type'].str.lower()
    df['Type'] = df['Type'].replace({
        'strength': 'gym',
        'cardio': 'home',
        'stretching': 'home',
        'plyometrics': 'both',
        'powerlifting': 'gym',
        'olympic weightlifting': 'gym'
    })
    
    return df

def get_exercise_recommendations(fitness_level, workout_type, body_part=None, equipment=None):
    """Get exercise recommendations based on user preferences"""
    # Process the dataset
    processed_df = process_exercise_data(exercise_df)
    
    # Filter based on fitness level
    filtered_df = processed_df[processed_df['Level'] == fitness_level.lower()]
    
    # Filter based on workout type
    if workout_type == 'home':
        filtered_df = filtered_df[filtered_df['Type'] == 'home']
    elif workout_type == 'gym':
        filtered_df = filtered_df[filtered_df['Type'] == 'gym']
    # For 'both', no additional filtering needed
    
    # Filter based on body part if specified
    if body_part:
        filtered_df = filtered_df[filtered_df['BodyPart'].str.lower() == body_part.lower()]
    
    # Filter based on equipment if specified
    if equipment:
        filtered_df = filtered_df[filtered_df['Equipment'].str.lower() == equipment.lower()]
    
    # Sort by rating and return top exercises
    recommended_exercises = filtered_df.sort_values('Rating', ascending=False).head(5)
    
    return recommended_exercises[['Title', 'Desc', 'Type', 'BodyPart', 'Equipment', 'Level', 'Rating']]

def get_exercise_video_id(exercise_name):
    """Get a relevant exercise tutorial video ID from YouTube"""
    try:
        # Common exercise video IDs (you can expand this dictionary)
        video_mapping = {
            'Push-ups': 'IODxDxX7oi4',
            'Squats': 'YaXPRqUwItQ',
            'Plank': '8p7uE5kGF7I',
            'Lunges': 'QOVaHwm-Q6U',
            'Pull-ups': 'eGo4IYlbE5g',
            'Deadlifts': 'op9kVnSso6Q',
            'Burpees': 'dZgVxmf6jkA',
            'Mountain Climbers': 'nmwgirgXLYM',
            'Bench Press': 'rT7DgCr-3pg',
            'Shoulder Press': '5yWaNOvgFCM',
            'Bicep Curls': 'ykJmrZ5v0Oo',
            'Tricep Dips': 'vi1-BOcj3cQ',
            'Crunches': '5ER5Of4MOPI',
            'Russian Twists': 'wkD8rjkodUI',
            'Jumping Jacks': 'c4DAnQ6DtF8',
            'Jump Rope': 'u3zgHI8QnqE'
        }
        
        # Search for exact match first
        if exercise_name in video_mapping:
            return video_mapping[exercise_name]
            
        # If no exact match, search for partial match
        for exercise, video_id in video_mapping.items():
            if exercise.lower() in exercise_name.lower():
                return video_id
                
        # Default video for unknown exercises
        return 'BPMCcfw6R1g'  # Generic workout tutorial
        
    except Exception as e:
        print(f"Error getting video ID: {str(e)}")
        return 'BPMCcfw6R1g'  # Default to generic workout tutorial

def get_recipe_video_id(meal_name):
    """Get a relevant recipe tutorial video ID from YouTube using OpenAI API"""
    try:
        # Generate a specific search query for the recipe using OpenAI
        search_prompt = f"""Create a specific YouTube search query for: {meal_name}
        The query should include:
        1. The exact recipe name
        2. Keywords like 'recipe', 'how to make', or 'cooking tutorial'
        3. Any key ingredients or cooking methods if relevant
        
        Format: Return ONLY the search query, nothing else.
        Example: For 'Chicken Curry', return 'authentic chicken curry recipe tutorial step by step'"""

        search_response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a cooking expert. Create specific YouTube search queries for recipes."},
                {"role": "user", "content": search_prompt}
            ],
            temperature=0.7,
            max_tokens=50
        )

        # Get the search query
        search_query = search_response.choices[0].message.content.strip()

        # Use the search query to find a specific video ID
        video_prompt = f"""Find the best YouTube video ID for this recipe search: {search_query}
        Rules:
        1. The video must be a cooking tutorial
        2. Choose a video with good ratings and clear instructions
        3. Prefer videos from reputable cooking channels
        4. Return ONLY the video ID (the part after v= in the URL)
        5. The video must match the recipe being searched
        
        Example: For a chicken curry video, return: 'jP4wYQCqKhM'"""

        video_response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a cooking expert who knows the best recipe videos on YouTube."},
                {"role": "user", "content": video_prompt}
            ],
            temperature=0.7,
            max_tokens=50
        )

        # Extract video ID from response
        video_id = video_response.choices[0].message.content.strip()
        
        # Clean up the video ID
        video_id_match = re.search(r'[a-zA-Z0-9_-]{11}', video_id)
        if video_id_match:
            return video_id_match.group(0)

        # If no specific video found, use a generic cooking tutorial
        return 'u1w7zqbBiXM'

    except Exception as e:
        print(f"Error getting recipe video ID: {str(e)}")
        return 'u1w7zqbBiXM'  # Default to generic cooking tutorial

def generate_exercise_plan(fitness_level, exercise_goal, time_available, workout_type):
    """Generate a personalized exercise plan using OpenAI API"""
    try:
        # Create a more structured prompt for GPT
        prompt = f"""Create a structured workout plan with exactly 5 exercises based on:
        Fitness Level: {fitness_level}
        Goal: {exercise_goal}
        Time Available: {time_available} minutes
        Workout Type: {workout_type}

        For each exercise, provide the following in a structured format with labels:
        Title: [exercise name]
        Type: [Strength or Cardio]
        Body Part: [main muscle group]
        Equipment: [required equipment]
        Intensity: [Low, Moderate, or High]
        Sets: [number]
        Reps: [number]
        Rest: [seconds between sets]
        Description: [brief form instructions]
        Calories: [estimated calories burned per set]

        Format each exercise with clear labels and separate them with blank lines."""

        # Call OpenAI API with more specific parameters
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert fitness trainer creating structured, safe workout plans. Provide exercises in a clear, labeled format."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000,
            presence_penalty=0.6
        )

        # Process the response
        exercise_text = response.choices[0].message.content
        print(f"API Response: {exercise_text}")  # Debug print

        # Parse the response into structured data
        exercises = parse_exercise_response(exercise_text)
        
        if not exercises:
            print("No exercises were parsed from the response")
            raise Exception("Failed to parse exercises from API response")

        # Add video IDs to exercises
        for exercise in exercises:
            exercise['VideoId'] = get_exercise_video_id(exercise['Title'])

        # Calculate total duration and calories
        total_duration = sum(ex.get('Duration', 3) * ex.get('Sets', 3) for ex in exercises)
        total_calories = sum(ex.get('CaloriesBurned', 80) for ex in exercises)

        plan = {
            'warmup': '5-10 minutes of light cardio (jogging in place, jumping jacks) and dynamic stretching (arm circles, leg swings)',
            'exercises': exercises,
            'cooldown': '5-10 minutes of static stretching focusing on the muscle groups worked and deep breathing exercises',
            'total_duration': total_duration,
            'total_calories': total_calories
        }

        print(f"Generated plan: {plan}")  # Debug print
        return plan

    except Exception as e:
        print(f"Error generating exercise plan: {str(e)}")
        return {
            'warmup': '5-10 minutes of light cardio and dynamic stretching',
            'exercises': [
                {
                    'Title': 'Push-ups',
                    'Type': 'Strength',
                    'BodyPart': 'Chest',
                    'Equipment': 'Body Weight',
                    'Intensity': 'Moderate',
                    'Sets': 3,
                    'Reps': 10,
                    'Rest': 60,
                    'Desc': 'Start in plank position, lower chest to ground, push back up',
                    'CaloriesBurned': 50,
                    'VideoId': 'IODxDxX7oi4'
                },
                {
                    'Title': 'Squats',
                    'Type': 'Strength',
                    'BodyPart': 'Legs',
                    'Equipment': 'Body Weight',
                    'Intensity': 'Moderate',
                    'Sets': 3,
                    'Reps': 15,
                    'Rest': 60,
                    'Desc': 'Stand with feet shoulder-width apart, lower body until thighs are parallel to ground',
                    'CaloriesBurned': 60,
                    'VideoId': 'YaXPRqUwItQ'
                }
            ],
            'cooldown': '5-10 minutes of static stretching and deep breathing',
            'total_duration': 20,
            'total_calories': 220
        }

def parse_exercise_response(response_text):
    """Parse the GPT response into structured exercise data"""
    try:
        # Split the response into individual exercises
        exercises = []
        current_exercise = {}
        
        for line in response_text.split('\n'):
            line = line.strip()
            if not line:
                if current_exercise:
                    exercises.append(current_exercise)
                    current_exercise = {}
                continue
                
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                if key.lower() == 'title':
                    if current_exercise:
                        exercises.append(current_exercise)
                    current_exercise = {'Title': value}
                elif key.lower() == 'type':
                    current_exercise['Type'] = value
                elif key.lower() in ['body part', 'bodypart']:
                    current_exercise['BodyPart'] = value
                elif key.lower() == 'equipment':
                    current_exercise['Equipment'] = value
                elif key.lower() == 'intensity':
                    current_exercise['Intensity'] = value
                elif key.lower() == 'sets':
                    current_exercise['Sets'] = int(re.search(r'\d+', value).group())
                elif key.lower() == 'reps':
                    current_exercise['Reps'] = int(re.search(r'\d+', value).group())
                elif key.lower() == 'rest':
                    current_exercise['Rest'] = int(re.search(r'\d+', value).group())
                elif key.lower() == 'description':
                    current_exercise['Desc'] = value
                elif key.lower() in ['calories', 'calories burned']:
                    current_exercise['CaloriesBurned'] = int(re.search(r'\d+', value).group())
        
        if current_exercise:
            exercises.append(current_exercise)
        
        return exercises
    
    except Exception as e:
        print(f"Error parsing exercise response: {str(e)}")
        return []

def convert_height_to_cm(height, unit):
    """Convert height from feet to centimeters"""
    if unit == 'ft':
        # Convert feet to centimeters (1 foot = 30.48 cm)
        return float(height) * 30.48
    return float(height)

@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = get_user(username)
        
        if user and verify_password(password, user[2]):
            session['username'] = username
            return redirect(url_for('form'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            return render_template('register.html', error='Passwords do not match')
        
        if create_user(username, password):
            session['username'] = username
            return redirect(url_for('form'))
        else:
            return render_template('register.html', error='Username already exists')
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('landing'))

@app.route('/form', methods=['GET'])
def form():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('form.html')

@app.route('/form', methods=['POST'])
def form_post():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    try:
        # Get form data with proper validation
        age = int(request.form.get('age', 0))
        gender = request.form.get('gender', '').lower()
        height = float(request.form.get('height', 0))
        height_unit = request.form.get('height_unit', 'cm')
        weight = float(request.form.get('weight', 0))
        activity_level = request.form.get('activity_level', '')
        goal = request.form.get('goal', '')
        dietary_preference = request.form.get('dietary_preference', '')
        workout_preference = request.form.get('workout_preference', '')
        
        # Validate required fields
        if not all([age, gender, height, weight, activity_level, goal, dietary_preference, workout_preference]):
            return render_template('form.html', error="Please fill in all required fields.")
        
        # Convert height to cm if needed
        if height_unit == 'ft':
            height = convert_height_to_cm(height, 'ft')
        
        # Create user info dictionary
        user_info = {
            'age': age,
            'gender': gender,
            'height': height,
            'weight': weight,
            'goal': goal,
            'activity_level': activity_level
        }
        
        # Get meal recommendations
        weekly_plan = recommend_meals(user_info, diet_df, dietary_preference)
        
        # Get exercise recommendations
        exercise_plan = generate_exercise_plan(
            fitness_level=activity_level,
            exercise_goal=goal,
            time_available=60,  # Default to 60 minutes
            workout_type=workout_preference
        )
        
        return render_template('result.html', 
                             weekly_plan=weekly_plan,
                             exercise_plan=exercise_plan,  # Pass the complete exercise plan
                             user_info=user_info)
    
    except ValueError as e:
        return render_template('form.html', error="Please enter valid numbers for age, height, and weight.")
    except Exception as e:
        print(f"Error processing form: {str(e)}")
        return render_template('form.html', error="An error occurred while processing your request. Please try again.")

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    if not pose_tracker.is_tracking:
        return "Tracking has not started", 400
    return Response(
        pose_tracker.generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/start_tracking/<video_id>')
def start_tracking(video_id):
    """Start pose tracking with a YouTube video"""
    try:
        pose_tracker.start_tracking(video_id)
        return jsonify({'status': 'success', 'message': 'Tracking started'})
    except Exception as e:
        logger.error(f"Failed to start tracking: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/stop_tracking')
def stop_tracking():
    """Stop pose tracking"""
    try:
        pose_tracker.stop_tracking()
        return jsonify({'status': 'success', 'message': 'Tracking stopped'})
    except Exception as e:
        logger.error(f"Failed to stop tracking: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/get_feedback')
def get_feedback():
    """Get current pose tracking feedback"""
    try:
        if not pose_tracker.is_tracking:
            return jsonify({
                'status': 'error',
                'message': 'Tracking is not active'
            }), 400
        return jsonify({
            'status': 'success',
            'data': pose_tracker.get_feedback()
        })
    except Exception as e:
        logger.error(f"Failed to get feedback: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True)