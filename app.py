"""Vela Wellbeing - habit-based weight-category screening (Streamlit).

Run:  streamlit run app.py
Needs final_obesity_pipeline.joblib in the same folder as this file.
Nothing is stored on a server: answers live only in the browser session.
"""

import base64
import io
import logging
import time
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import streamlit as st

import db  # Supabase storage + email/password auth (optional: app works as guest-only without it)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "final_obesity_pipeline.joblib"

# ----------------------------------------------------------------------------
# Model contract (must match the training notebook / joblib)
# ----------------------------------------------------------------------------
FEATURES = [
    "Age", "FCVC", "NCP", "CH2O", "FAF", "TUE",
    "family_history_with_overweight", "FAVC", "SMOKE", "SCC", "CAEC", "CALC", "MTRANS",
]
# Display order of the 7 classes (the model's own order is alphabetical).
CLASS_ORDER = [
    "Insufficient_Weight", "Normal_Weight", "Overweight_Level_I", "Overweight_Level_II",
    "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III",
]
CLASS_LABELS = {
    "Insufficient_Weight": "Underweight",
    "Normal_Weight": "Normal weight",
    "Overweight_Level_I": "Overweight I",
    "Overweight_Level_II": "Overweight II",
    "Obesity_Type_I": "Obesity Class I",
    "Obesity_Type_II": "Obesity Class II",
    "Obesity_Type_III": "Obesity Class III",
}
AGE_MIN, AGE_MAX = 14, 61

# ----------------------------------------------------------------------------
# Questions: (field, title, hint, options[(value, label)], kind)
# ----------------------------------------------------------------------------
YES_NO = [("yes", "Yes"), ("no", "No")]
FREQ = [("no", "Never"), ("Sometimes", "Sometimes"), ("Frequently", "Often"), ("Always", "Always")]

STEPS = {
    1: {
        "title": "Eating habits",
        "help": "Answer for what you usually do, not what you wish you did.",
        "questions": [
            ("Age", "How old are you?", f"Enter an age from {AGE_MIN} to {AGE_MAX}.", None),
            ("FCVC", "How often do you eat vegetables?", "With your main meals.",
             [(1, "Rarely"), (2, "Sometimes"), (3, "Often")]),
            ("NCP", "How many main meals do you eat each day?", "Choose a number from 1 to 4. Snacks do not count.",
             [(1, "1"), (2, "2"), (3, "3"), (4, "4")]),
            ("FAVC", "Do you often eat high-calorie foods?", "For example, fried food, sweets or sugary drinks.", YES_NO),
        ],
    },
    2: {
        "title": "Daily habits",
        "help": "Choose the answer that fits you best.",
        "questions": [
            ("CAEC", "Do you eat between meals?", "Snacks count.", FREQ),
            ("CH2O", "How much water do you drink each day?", "About 8 glasses is 2 litres.",
             [(1, "Less than 1 L"), (2, "1–2 L"), (3, "More than 2 L")]),
            ("CALC", "How often do you drink alcohol?", "Choose the answer that fits best.", FREQ),
            ("FAF", "How often are you physically active?", "Exercise or sports, in days per week.",
             [(0, "Not active"), (1, "1–2 days"), (2, "2–4 days"), (3, "4–5 days")]),
        ],
    },
    3: {
        "title": "Your routine",
        "help": "Almost done. These are the last questions.",
        "questions": [
            ("TUE", "How much time do you spend on screens each day?", "Phone, TV, computer or video games.",
             [(0, "0–2 hours"), (1, "3–5 hours"), (2, "More than 5 hours")]),
            ("MTRANS", "What is your usual way to get around?", "Choose the option you use most.",
             [("Public_Transportation", "Public transport"), ("Automobile", "Car"),
              ("Walking", "Walking"), ("Motorbike", "Motorcycle"), ("Bike", "Bicycle")]),
            ("SMOKE", "Do you smoke?", None, YES_NO),
            ("SCC", "Do you keep track of the calories you eat?", None, YES_NO),
            ("family_history_with_overweight", "Is there a family history of weight problems?",
             "For example, a parent or sibling with overweight or obesity.", YES_NO),
        ],
    },
}
STEP_FIELDS = {s: [q[0] for q in cfg["questions"]] for s, cfg in STEPS.items()}
LABEL_LOOKUP = {q[0]: dict(q[3]) for cfg in STEPS.values() for q in cfg["questions"] if q[3]}
REVIEW_LABELS = [
    ("Age", "Age"), ("FCVC", "Vegetables"), ("NCP", "Main meals/day"), ("FAVC", "High-calorie foods often"),
    ("CAEC", "Between-meal eating"), ("CH2O", "Water/day"), ("CALC", "Alcohol"), ("FAF", "Physical activity"),
    ("TUE", "Screen time"), ("MTRANS", "Transport"), ("SMOKE", "Smoking"), ("SCC", "Tracks calories"),
    ("family_history_with_overweight", "Family history"),
]

# ----------------------------------------------------------------------------
# Advice text per category
# ----------------------------------------------------------------------------
ADVICE = {
    "Insufficient_Weight": (
        "For a result in the underweight range, focus on getting enough nourishment.",
        [
            ("EAT", "Eat regular, nourishing meals", "Add snacks such as yogurt, eggs, tempeh or nuts if suitable for you."),
            ("MOVE", "Choose gentle activity", "Light or strengthening activity can help. If you feel weak or dizzy, get advice first."),
            ("FOLLOW UP", "Ask for help if you have concerns", "If you lost weight without trying, or you feel unwell, speak with a healthcare professional."),
        ],
    ),
    "Normal_Weight": (
        "For a result in the normal range, focus on maintaining habits you can keep.",
        [
            ("EAT", "Build a balanced meal", "Try vegetables or fruit, a protein such as tempeh or fish, and a whole-grain or other starchy food."),
            ("MOVE", "Start with an activity you enjoy", "Try a 10-minute walk today if comfortable, or choose another activity that works for you. Build up gradually."),
            ("FOLLOW UP", "Ask for help if you have concerns", "If your weight changes unexpectedly, you feel unwell, or the result worries you, speak with a healthcare professional."),
        ],
    ),
    "overweight": (
        "For a result in the overweight range, one small, realistic change is a good start.",
        [
            ("EAT", "Try one realistic food change", "Add vegetables or protein to a meal, or swap a sugary drink for water. You do not need to skip meals."),
            ("MOVE", "Build movement gradually", "Try a short walk, dancing or another activity you enjoy. Break up long periods of sitting."),
            ("FOLLOW UP", "Consider a check-in", "A healthcare professional can look at your overall health and goals, not just this result."),
        ],
    ),
    "obesity": (
        "For a result in the obesity range, go at a comfortable pace and get support.",
        [
            ("EAT", "Choose regular, balanced meals", "Foods you enjoy are more helpful than strict diets. A dietitian can help find an affordable plan."),
            ("MOVE", "Start with comfortable movement", "Short, low-impact activity such as walking or seated movement is a good start. Ask for advice if you have pain."),
            ("FOLLOW UP", "Talk with a healthcare professional", "They can look at your health history and help plan safe next steps."),
        ],
    ),
}


def advice_for(prediction):
    if prediction in ADVICE:
        return ADVICE[prediction]
    return ADVICE["overweight"] if prediction.startswith("Overweight") else ADVICE["obesity"]


GUIDE_ROWS = [
    ("UNDERWEIGHT", "Get enough nourishment",
     "Eat regular meals and add nourishing snacks such as yogurt, eggs or nuts if suitable. If you have lost weight without trying, ask a clinician.",
     "Choose gentle or strengthening activity you tolerate. If you feel weak or dizzy, get advice before increasing activity."),
    ("NORMAL WEIGHT", "Keep what works",
     "Build balanced meals with vegetables or fruit, protein, and a whole-grain or other starchy food. Water is a good everyday choice.",
     "Pick an activity you enjoy, such as walking or cycling. Start at a comfortable pace and build up gradually."),
    ("OVERWEIGHT I & II", "Start with one realistic change",
     "Try adding vegetables and protein to meals, or swapping a sugary drink for water. You do not need to skip meals or cut out whole food groups.",
     "Try a short walk, dancing, or another activity you enjoy. Break up long periods of sitting when you can."),
    ("OBESITY CLASSES I–III", "Choose a comfortable pace and get support",
     "Focus on regular, balanced meals and foods you enjoy. A dietitian can help you find an affordable plan that fits your needs; avoid restrictive diets.",
     "Try short, low-impact activity like walking, water exercise, or seated movement. If you have pain, limited mobility, a health condition, or a Class II or III result, ask a clinician to help you plan a safe start."),
]

# ----------------------------------------------------------------------------
# Personal plans per category group (shown on the Result page)
# Each plan: goal, eat, limit, move, week (7 days), month (4 weeks), habits.
# Day tuple: (theme, eat, move, habit). Week tuple: (title, focus, detail).
# ----------------------------------------------------------------------------
PLANS = {
    "underweight": {
        "goal": "Gain nourishment steadily: regular meals, nourishing snacks and gentle strength work.",
        "eat": [
            "Three regular meals plus two snacks, so you eat every 3 to 4 hours",
            "Protein at every meal: eggs, fish, chicken, tempeh, tofu, beans",
            "Nourishing extras: peanut butter, avocado, nuts, full-cream milk or yogurt, bananas",
            "Starchy foods with each meal: rice, potato, noodles, bread, corn",
        ],
        "limit": [
            "Skipping meals or going many hours without eating",
            "Filling up on water, tea or coffee just before meals",
            "Snacks that are only sugar and give little else, such as sweet drinks",
        ],
        "move": [
            "Gentle walks of 15 to 20 minutes to keep your appetite and mood up",
            "Light strength work twice a week: squats to a chair, wall push-ups, resistance bands",
            "Stretching or yoga for 10 minutes on rest days",
            "Stop and rest if you feel weak or dizzy",
        ],
        "week": [
            ("Start regular", "Eat breakfast, lunch and dinner at set times today.", "10 to 15 minute easy walk.", "Set phone reminders for your three meals."),
            ("Add a snack", "Add a mid-morning snack: banana with peanut butter or a boiled egg.", "15 minute walk after lunch.", "Keep a nourishing snack in your bag."),
            ("Protein boost", "Add an egg, tempeh, tofu or fish to every meal.", "Light strength: 2 rounds of 8 chair squats and 8 wall push-ups.", "Eat sitting down, without a screen, when you can."),
            ("Easy day", "Have a glass of milk or yogurt with a meal.", "Gentle stretching for 10 minutes.", "Sleep 7 to 9 hours: set a fixed bedtime."),
            ("Energy extras", "Add avocado, nuts or a little oil or coconut milk to a dish.", "20 minute walk or easy cycling.", "Notice your hunger and eat when it shows up."),
            ("Enjoy food", "Cook or share a favourite balanced meal with someone.", "Light strength, same as day 3.", "Enjoy the meal. Eating should feel good."),
            ("Review", "Choose the snack and meal change you liked best.", "Easy walk or stretching.", "Write down what was easy and what was hard."),
        ],
        "month": [
            ("Week 1: Regular meals", "Eat 3 meals at regular times.", "Set meal reminders. Walk 10 to 15 minutes on 3 days."),
            ("Week 2: Add snacks", "Add 1 to 2 nourishing snacks a day.", "Keep a snack ready. Add protein to each meal."),
            ("Week 3: Build strength", "Add strength work twice a week.", "Use light movements and increase slowly. Keep sleeping 7 to 9 hours."),
            ("Week 4: Check in", "Review what is working.", "If you lost weight without trying, feel weak or unwell, see a clinician."),
        ],
        "habits": [
            "Sleep 7 to 9 hours: your body repairs and builds during sleep.",
            "Eat at regular times, even when you are busy.",
            "Drink water between meals instead of right before them.",
            "If you lost weight without trying, talk to a healthcare professional.",
        ],
    },
    "normal": {
        "goal": "Keep the habits that work and build them in ways you can sustain.",
        "eat": [
            "Balanced plates: half vegetables or fruit, a quarter protein, a quarter whole grain or starch",
            "Protein variety: fish, eggs, tempeh, tofu, beans, chicken",
            "Whole or less-refined starches: brown rice, corn, sweet potato, oats",
            "Water as your main drink, about 8 glasses a day",
        ],
        "limit": [
            "Sugary drinks as an everyday habit",
            "Deep-fried food most days",
            "Eating late at night or while on a screen",
        ],
        "move": [
            "Work toward about 150 minutes a week of moderate activity such as brisk walking or cycling",
            "Strength work twice a week: squats, push-ups, planks or light weights",
            "Daily steps: take stairs, walk short trips, stand up every hour",
            "Pick activities you enjoy so you keep them: dance, badminton, swimming, football",
        ],
        "week": [
            ("Baseline", "Build one balanced plate today.", "20 minute brisk walk.", "Drink water with every meal."),
            ("Veg boost", "Add vegetables or fruit to every meal.", "Strength: 3 rounds of 10 squats, 8 push-ups, 20 second plank.", "Screens off 30 minutes before bed."),
            ("Active", "Swap one sugary drink for water or unsweetened tea.", "30 minutes of an activity you enjoy.", "Take the stairs and stand up every hour."),
            ("Easy day", "Try a new vegetable or tempeh dish.", "Stretching or yoga for 15 minutes.", "Sleep 7 to 9 hours."),
            ("Strength", "Include protein in each meal.", "Strength session, same as day 2.", "Plan tomorrow's meals."),
            ("Fun", "Share a home-cooked meal with friends or family.", "Longer walk, cycling or sport (30 to 45 minutes).", "Spend time outdoors."),
            ("Review", "Prepare healthy basics for next week.", "Easy walk or stretching.", "Note which habit felt easiest and keep it."),
        ],
        "month": [
            ("Week 1: Balance", "Build balanced plates.", "Walk 20 to 30 minutes on 3 to 4 days."),
            ("Week 2: Move more", "Add vegetables or fruit to every meal.", "Add 2 strength sessions."),
            ("Week 3: Variety", "Try new healthy recipes.", "Try a new activity you enjoy."),
            ("Week 4: Maintain", "Keep what works.", "Aim for about 150 minutes of activity this week and review."),
        ],
        "habits": [
            "Keep regular sleep and wake times.",
            "Limit long sitting: stand or walk a little every hour.",
            "Check in with a healthcare professional if your weight changes unexpectedly.",
            "Manage stress with something you enjoy: a walk, music, time with friends.",
        ],
    },
    "overweight": {
        "goal": "Make small, realistic changes that you can keep up. You do not need a strict diet.",
        "eat": [
            "Vegetables or fruit at every main meal: sayur bening, pecel, papaya, watermelon",
            "Lean protein: fish, eggs, tempeh, tofu, skinless chicken",
            "Whole or less-refined starch in a sensible portion: brown rice, corn, sweet potato",
            "Water, unsweetened tea or plain coffee as your main drinks",
        ],
        "limit": [
            "Sugary drinks: sweet tea, soda, bottled tea, sweet coffee",
            "Deep-fried snacks and fried food more than a few times a week",
            "Large portions late at night",
            "Packaged sweets and salty snacks eaten while on screens",
        ],
        "move": [
            "Brisk walking for 20 to 30 minutes",
            "Cycling or swimming, which are easy on the joints",
            "Bodyweight strength twice a week: chair squats, wall push-ups, planks",
            "Break up sitting: stand and walk 2 to 3 minutes every hour",
        ],
        "week": [
            ("Start small", "Swap one sugary drink for water or unsweetened tea.", "10 minute easy walk.", "Write down what you usually eat today, without judging."),
            ("Add veg", "Add a fist of vegetables to lunch and dinner.", "15 minute walk after a meal.", "Drink a glass of water before each meal."),
            ("Protein", "Add an egg, tempeh or fish to breakfast.", "Light strength: 2 rounds of 8 chair squats and 8 wall push-ups.", "Keep snacks out of reach while on screens."),
            ("Easy day", "Choose steamed, boiled or grilled instead of fried once today.", "10 minutes of gentle stretching or an easy walk.", "Set a fixed bedtime to sleep 7 to 9 hours."),
            ("Smart snack", "Have fruit or plain yogurt instead of a sweet snack.", "20 minute brisk walk or easy cycling.", "Eat slowly and put the spoon down between bites."),
            ("Balanced plate", "Build one plate: half vegetables, a quarter protein, a quarter starch.", "30 minutes of something fun: dancing, badminton, a longer walk.", "Prepare tomorrow's ingredients."),
            ("Review", "Enjoy a favourite food in a smaller portion, without guilt.", "Easy 15 minute walk or stretching.", "Review the week, keep the easiest change and pick one more."),
        ],
        "month": [
            ("Week 1: Foundations", "Swap sugary drinks for water or unsweetened tea.", "Walk 10 to 15 minutes on 3 to 4 days."),
            ("Week 2: Build", "Vegetables and protein at every meal.", "Walk 20 minutes on 4 days."),
            ("Week 3: Strengthen", "Keep fried food to 2 times a week or fewer.", "Add 2 short strength sessions."),
            ("Week 4: Routine", "Keep the changes that worked and plan next month.", "Build toward about 150 minutes a week if comfortable. Review."),
        ],
        "habits": [
            "Sleep 7 to 9 hours: poor sleep makes hunger harder to manage.",
            "Eat slowly and stop when you feel comfortably full.",
            "Move a little every hour when you sit for long.",
            "Avoid crash diets: they are hard to keep and can backfire.",
        ],
    },
    "obesity": {
        "goal": "Go at a comfortable pace and get support. Safe, steady habits matter more than speed.",
        "eat": [
            "Regular meals, so you do not get very hungry and overeat later",
            "Half the plate vegetables, with protein: fish, eggs, tempeh, tofu, skinless chicken",
            "Whole or less-refined starch in a modest portion: brown rice, corn, sweet potato",
            "Water or unsweetened tea instead of sweet drinks",
        ],
        "limit": [
            "Sugary drinks: sweet tea, soda, bottled tea, sweet coffee",
            "Fried food and heavy snacks, one swap at a time",
            "Eating late at night or in front of a screen",
            "Crash diets or skipping meals: avoid them",
        ],
        "move": [
            "Start with 5 to 10 minute walks and build up slowly",
            "Low-impact options: water exercise, stationary cycling, seated or chair movement",
            "Gentle strength: seated leg raises, wall push-ups, resistance bands",
            "Stop and ask a clinician for advice if you feel pain, chest discomfort or dizziness",
        ],
        "week": [
            ("Start gently", "Swap one sugary drink for water or unsweetened tea.", "5 to 10 minute easy walk, or seated movement.", "Make an appointment with a healthcare professional or dietitian."),
            ("Regular meals", "Eat meals at regular times today. Add vegetables to one meal.", "10 minute walk if comfortable.", "Drink a glass of water before meals."),
            ("Protein", "Add an egg, tempeh or fish to a meal.", "Seated or chair exercises for 10 minutes.", "Keep snacks out of reach while on screens."),
            ("Easy day", "Choose steamed, boiled or grilled instead of fried once.", "Gentle stretching for 10 minutes.", "Set a fixed bedtime to sleep 7 to 9 hours."),
            ("Smart snack", "Have fruit or plain yogurt instead of a sweet snack.", "10 to 15 minute walk, split into two if you prefer.", "Eat slowly and put the spoon down between bites."),
            ("Balanced plate", "Build one plate: half vegetables, a quarter protein, a quarter starch.", "Low-impact activity you enjoy for 15 to 20 minutes.", "Prepare tomorrow's ingredients."),
            ("Review", "Enjoy a favourite food in a smaller portion, without guilt.", "Easy walk or stretching.", "Review the week and note what to tell your clinician."),
        ],
        "month": [
            ("Week 1: Start gently", "Swap sugary drinks for water. Eat at regular times.", "5 to 10 minutes of movement on most days."),
            ("Week 2: Build comfort", "Add vegetables and protein to meals.", "10 to 15 minute walks on 4 days."),
            ("Week 3: Get support", "Meet a dietitian or clinician if you have not yet.", "Add gentle strength work twice a week."),
            ("Week 4: Routine", "Keep the changes that work and plan next steps.", "Build up slowly. Ask a clinician how much is safe for you."),
        ],
        "habits": [
            "Aim for steady progress and celebrate small wins.",
            "Sleep 7 to 9 hours: it helps appetite and energy.",
            "Ask a clinician to check blood pressure, blood sugar and other health risks.",
            "Avoid crash diets, pills or very strict plans without medical advice.",
        ],
    },
}


# Plain-language meaning of the 7 categories (BMI = weight in kg / height in m squared)
CLASS_EXPLAIN = {
    "Insufficient_Weight": ("BMI below 18.5", "Weight is lower than is usually healthy for your height. Your body may not be getting enough energy or nutrients."),
    "Normal_Weight": ("BMI 18.5 to 24.9", "Weight is in the range usually linked to the lowest health risk. The goal here is to keep your habits."),
    "Overweight_Level_I": ("BMI about 25 to 27.4", "Slightly above the healthy range. Small habit changes can make a real difference at this stage."),
    "Overweight_Level_II": ("BMI about 27.5 to 29.9", "Closer to the obesity range. Acting now with food and movement changes can help prevent it from rising."),
    "Obesity_Type_I": ("BMI 30.0 to 34.9", "Obesity, mild stage. Health risks such as high blood pressure and diabetes start to rise. A check-up is a good idea."),
    "Obesity_Type_II": ("BMI 35.0 to 39.9", "Obesity, moderate stage. Risks are higher. Support from a doctor or dietitian is recommended."),
    "Obesity_Type_III": ("BMI 40.0 and above", "Obesity, severe stage. Risks are much higher. Please see a healthcare professional for a safe plan."),
}


def classes_html(mine, bmi_based=False):
    rows = "".join(
        f'<div class="cx{" me" if c in mine else ""}"><div class="a"><b>{escape(CLASS_LABELS[c])}</b>'
        f'<span>{escape(CLASS_EXPLAIN[c][0])}</span></div><div class="b">{escape(CLASS_EXPLAIN[c][1])}</div>'
        + ('<div class="you">Your result</div>' if c in mine else "") + "</div>"
        for c in CLASS_ORDER)
    return ('<div class="classes"><div class="t">What do the 7 categories mean?</div>'
            '<div class="d">The categories follow BMI, which compares weight to height. ' + ("Your category above comes from your BMI. " if bmi_based else "Your result comes from your habits, not from your BMI, so the two can differ. ") + 'The split of “Overweight” into I and II is used by the dataset behind '
            'this model, not by the WHO.</div>' + rows +
            '<div class="d">A clinician can interpret BMI together with your health history. Adult BMI ranges do not apply to teens.</div></div>')


def plan_group(prediction):
    if prediction == "Insufficient_Weight":
        return "underweight"
    if prediction == "Normal_Weight":
        return "normal"
    return "overweight" if prediction.startswith("Overweight") else "obesity"


def habit_insights(answers, group):
    """Plain-language notes from the person's own answers.
    Returns (keep, improve): habits that look supportive and habits worth working on.
    These are rule-based notes, not the model's internal reasons."""
    keep, improve = [], []
    under = group == "underweight"
    a = answers
    if a["FCVC"] == 3:
        keep.append("You often eat vegetables with main meals.")
    elif a["FCVC"] == 1:
        improve.append("You rarely eat vegetables. Add a portion to one meal a day.")
    if a["NCP"] in (1, 2):
        improve.append("You eat only %d main meal%s a day. %s" % (a["NCP"], "s" if a["NCP"] == 2 else "",
                       "Regular meals help you get enough nourishment." if under
                       else "Skipped meals can lead to heavy snacking later."))
    elif a["NCP"] == 3:
        keep.append("You eat three main meals a day, a steady rhythm.")
    if not under:
        if a["FAVC"] == "yes":
            improve.append("You often eat high-calorie foods. Try baked, steamed or grilled instead of fried.")
        if a["CAEC"] in ("Frequently", "Always"):
            improve.append("You often eat between meals. Choose fruit, yogurt or nuts for snacks.")
        elif a["CAEC"] == "no":
            keep.append("You rarely snack between meals.")
        if a["SCC"] == "yes":
            keep.append("You keep track of what you eat, which builds awareness.")
    if a["CH2O"] == 1:
        improve.append("You drink under 1 litre of water a day. Add a glass with each meal.")
    elif a["CH2O"] == 3:
        keep.append("You drink more than 2 litres of water a day.")
    if a["CALC"] in ("Frequently", "Always"):
        improve.append("You drink alcohol often. Less alcohol is better for your health.")
    if a["FAF"] == 0:
        improve.append("You are not physically active. Start with a 10 minute walk.")
    elif a["FAF"] >= 2:
        keep.append("You are physically active on several days a week.")
    if a["TUE"] == 2:
        improve.append("You spend more than 5 hours a day on screens. Take a movement break each hour.")
    if a["MTRANS"] in ("Walking", "Bike"):
        keep.append("You get around on foot or by bike, which adds daily movement.")
    elif a["MTRANS"] == "Automobile" and not under:
        improve.append("You mostly travel by car. Walk short trips when you can.")
    if a["SMOKE"] == "yes":
        improve.append("You smoke. This is not part of the category result but affects health. A clinician can help you quit.")
    return keep, improve


TZ = ZoneInfo("Asia/Jakarta")


# ----------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------
def blank_answers():
    return {field: None for field in FEATURES}


def init_state():
    ss = st.session_state
    ss.setdefault("page", "Welcome")
    ss.setdefault("a_step", 0)
    ss.setdefault("answers", blank_answers())
    ss.setdefault("person", {"name": "", "height": None, "weight": None})
    ss.setdefault("history", [])
    ss.setdefault("profile", {"name": "", "age": None, "city": "", "height": None, "weight": None})
    ss.setdefault("photo", None)
    ss.setdefault("user", None)  # {"email", "via"} when signed in
    ss.setdefault("auth_mode", "Sign in")
    ss.setdefault("notice", "")
    ss.setdefault("auth_ok", "")
    ss.setdefault("photo_n", 0)  # changes the uploader key so a removed photo is not re-added
    ss.setdefault("current", None)
    ss.setdefault("error", "")


def go(page):
    st.session_state["page"] = page
    st.session_state["error"] = ""


def begin_assessment():
    ss = st.session_state
    p = ss["profile"]
    ss["answers"] = blank_answers()
    if p.get("age"):
        ss["answers"]["Age"] = p["age"]
    ss["person"] = {"name": p["name"], "height": p["height"], "weight": p["weight"]}
    ss["a_step"] = 0
    ss["error"] = ""
    ss["page"] = "Assessment"


def signed_in():
    return st.session_state.get("user") is not None


def user_email():
    return (st.session_state.get("user") or {}).get("email", "")


def auth_enabled():
    return db.configured()


def google_enabled():
    try:
        return db.configured() and "client_id" in st.secrets["auth"]
    except Exception:
        return False


def google_email():
    try:
        u = st.user
        if getattr(u, "is_logged_in", False) and u.get("email"):
            return str(u.get("email")).strip().lower()
    except Exception:
        pass
    return None


def attach_account(email, via):
    """Mark the person as signed in and load their saved profile + history.
    Results made as a guest in this session are saved to the account (email sign-in only)."""
    ss = st.session_state
    guest = list(ss.get("history") or []) if via == "password" else []
    guest_profile = dict(ss.get("profile") or {})
    ss["user"] = {"email": email, "via": via}
    ss["notice"] = ""
    try:
        for r in reversed(guest):
            if not r.get("id"):
                r["id"] = db.save_result(email, r)
        profile, history = db.load_user(email)
        if profile is None and any(guest_profile.values()):
            db.save_profile(email, guest_profile)
            profile = guest_profile
    except Exception:
        logging.exception("attach_account failed")
        profile, history = None, guest
        ss["notice"] = "You are signed in, but we could not reach the database. Your saved results may not be shown."
    ss["profile"] = {"name": "", "age": None, "city": "", "height": None, "weight": None, **(profile or guest_profile)}
    ss["history"] = history
    ss["current"] = None
    for k in ("p_name", "p_age", "p_city", "p_height", "p_weight"):
        ss.pop(k, None)


def sync_google():
    """After Google sign-in Streamlit reloads the app: pick up the logged-in Google account."""
    ss = st.session_state
    email = google_email() if google_enabled() else None
    if email and ss["user"] is None:
        attach_account(email, "google")
        if ss["page"] == "Welcome":
            ss["page"] = "Home"


def submit_auth():
    ss = st.session_state
    email = (ss.get("w_auth_email") or "").strip().lower()
    pw = ss.get("w_auth_pw") or ""
    mode = ss.get("auth_mode") or "Sign in"
    ss["auth_ok"] = ""
    if "@" not in email or "." not in email.split("@")[-1]:
        ss["error"] = "Enter a valid email address."
        return
    if len(pw) < 8:
        ss["error"] = "Your password needs at least 8 characters."
        return
    if mode == "Create account":
        status, msg = db.sign_up(email, pw)
        if status == "ok":
            ss["auth_ok"] = msg
            ss["auth_mode"] = "Sign in"
        else:
            ss["error"] = msg
        return
    status, msg = db.sign_in(email, pw)
    if status != "ok":
        ss["error"] = msg
        return
    ss["w_auth_pw"] = ""
    attach_account(email, "password")
    go("Home")


def exit_app():
    via = (st.session_state.get("user") or {}).get("via")
    for key in ("answers", "person", "history", "profile", "photo", "current", "user",
                "p_name", "p_age", "p_city", "p_height", "p_weight", "w_auth_pw"):
        st.session_state.pop(key, None)
    st.session_state["notice"] = ""
    st.session_state["auth_ok"] = ""
    if via == "google":
        st.logout()
    st.session_state["a_step"] = 0
    st.session_state["page"] = "Welcome"
    st.session_state["error"] = ""


def save_step(step):
    """Copy this step's widget values into the answers dict (runs as a button callback)."""
    answers = dict(st.session_state["answers"])
    for field in STEP_FIELDS[step]:
        value = st.session_state.get(f"w_{field}")
        answers[field] = parse_age(value) if field == "Age" else value
    st.session_state["answers"] = answers
    return answers


def parse_age(text):
    """Return an int age from typed text, or None when it is empty or not a whole number."""
    text = str(text or "").strip()
    return int(text) if text.isdigit() and len(text) <= 3 else None


def age_ok(age):
    return age is not None and AGE_MIN <= age <= AGE_MAX


def next_step(step):
    answers = save_step(step)
    missing = [f for f in STEP_FIELDS[step] if answers[f] is None]
    if step == 1 and not age_ok(answers["Age"]):
        others = [f for f in missing if f != "Age"]
        st.session_state["error"] = (f"Enter an age from {AGE_MIN} to {AGE_MAX} using numbers only"
                                     + (" and answer every question before you continue." if others else "."))
        return
    if missing:
        st.session_state["error"] = "Please answer every question before you continue."
        return
    st.session_state["error"] = ""
    st.session_state["a_step"] = 4 if step == 3 else step + 1


def prev_step(step):
    save_step(step)
    st.session_state["error"] = ""
    st.session_state["a_step"] = step - 1


def reset_step(step):
    answers = dict(st.session_state["answers"])
    for field in STEP_FIELDS[step]:
        answers[field] = None
        st.session_state[f"w_{field}"] = "" if field == "Age" else None
    st.session_state["answers"] = answers
    st.session_state["error"] = ""


def start_questions():
    ss = st.session_state
    height = ss.get("w_height")
    weight = ss.get("w_weight")
    ss["person"] = {"name": (ss.get("w_name") or "").strip(), "height": height, "weight": weight}
    ss["a_step"] = 1


def make_avatar(file):
    """Turn an uploaded image into a small square JPEG (fixes phone rotation, crops to the centre).
    Returns {"name", "type", "data"} or None if the file is not a readable image."""
    try:
        from PIL import Image, ImageOps
        img = ImageOps.exif_transpose(Image.open(file))
        img = ImageOps.fit(img.convert("RGB"), (256, 256), method=Image.LANCZOS, centering=(0.5, 0.4))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return {"name": getattr(file, "name", "photo"), "type": "image/jpeg", "data": buf.getvalue()}
    except Exception:
        return None


def remove_photo():
    st.session_state["photo"] = None
    st.session_state["photo_n"] = st.session_state.get("photo_n", 0) + 1


def request_result():
    st.session_state["page"] = "Loading"


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_pipeline(file_version):
    """file_version is only the cache key: a changed model file means a fresh load (no stale model after a redeploy)."""
    return joblib.load(MODEL_PATH)


def load_pipeline():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file '{MODEL_PATH.name}' is missing. Put it in the same folder as app.py.")
    info = MODEL_PATH.stat()
    return _load_pipeline((info.st_mtime_ns, info.st_size))


def run_prediction():
    ss = st.session_state
    pipeline = load_pipeline()
    answers = {f: ss["answers"][f] for f in FEATURES}
    frame = pd.DataFrame([answers], columns=FEATURES)
    prediction = str(pipeline.predict(frame)[0])
    classes = [str(c) for c in pipeline.named_steps["model"].classes_]
    scores = dict(zip(classes, (float(p) for p in pipeline.predict_proba(frame)[0])))
    now = datetime.now(TZ)
    result = {
        "prediction": prediction,
        "scores": scores,
        "answers": answers,
        "person": dict(ss["person"]),
        "date": f"{now.day} {now.strftime('%B %Y')}",
    }
    if ss.get("user"):
        try:
            result["id"] = db.save_result(ss["user"]["email"], result)
        except Exception:
            logging.exception("save_result failed")
            ss["notice"] = "Your result is shown below, but we could not save it to your account. Please try again later."
    ss["current"] = result
    ss["history"].insert(0, result)
    ss["a_step"] = 0
    ss["page"] = "Result"


def open_result(index):
    history = st.session_state["history"]
    if 0 <= index < len(history):
        st.session_state["current"] = history[index]
        st.session_state["page"] = "Result"


BMI_REP = {"underweight": "Insufficient_Weight", "normal": "Normal_Weight",
           "overweight": "Overweight_Level_I", "obesity": "Obesity_Type_I"}


def bmi_group(height_cm, weight_kg, age):
    """Plan group from measured BMI. None when height/weight are missing or under 20 (adult cutoffs do not apply)."""
    if not (height_cm and weight_kg) or age is None or age < 20:
        return None
    bmi = weight_kg / (height_cm / 100) ** 2
    return "underweight" if bmi < 18.5 else "normal" if bmi < 25 else "overweight" if bmi < 30 else "obesity"


def bmi_class_key(height_cm, weight_kg, age):
    """Category from measured BMI (adults only). None when height/weight are missing or under 20."""
    if not (height_cm and weight_kg) or age is None or age < 20:
        return None
    bmi = weight_kg / (height_cm / 100) ** 2
    return ("Insufficient_Weight" if bmi < 18.5 else "Normal_Weight" if bmi < 25 else
            "Overweight_Level_I" if bmi < 27.5 else "Overweight_Level_II" if bmi < 30 else
            "Obesity_Type_I" if bmi < 35 else "Obesity_Type_II" if bmi < 40 else "Obesity_Type_III")


def bmi_label(key):
    return "Overweight" if key.startswith("Overweight") else CLASS_LABELS[key]


def bmi_plain(key):
    if key.startswith("Overweight"):
        return "Above the healthy range. Small, steady changes in food and movement can make a real difference."
    return CLASS_EXPLAIN[key][1]


def result_label(r):
    """Headline category for a saved result: BMI-based when height and weight were given, else habit-based."""
    key = bmi_class_key(r["person"].get("height"), r["person"].get("weight"), r["answers"]["Age"])
    return bmi_label(key) if key else CLASS_LABELS[r["prediction"]]


def bmi_info(height_cm, weight_kg):
    bmi = weight_kg / (height_cm / 100) ** 2
    for limit, name in ((18.5, "underweight range"), (25, "healthy-weight range"), (30, "overweight range"),
                        (35, "obesity Class I range"), (40, "obesity Class II range")):
        if bmi < limit:
            return bmi, name
    return bmi, "obesity Class III range"


def show_answer(field, value):
    if value is None:
        return "–"
    if field == "Age":
        return str(value)
    return LABEL_LOOKUP.get(field, {}).get(value, str(value))


# ----------------------------------------------------------------------------
# Page setup + CSS
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Vela Wellbeing", page_icon="🌿", layout="wide", initial_sidebar_state="collapsed")
init_state()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--ink:#2b1a12;--muted:#6e5f55;--cream:#f7f5f1;--sand:#efe4d3;--line:#e2dad0;--white:#fff;--green:#2f5d46;--danger:#9b2c2c;--bar:#a8917c;}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--cream)!important;}
html,body,[class*="css"],.stApp,button,input,textarea{font-family:'Inter',system-ui,sans-serif!important;color:var(--ink);}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],footer,#MainMenu{display:none!important;}
.block-container{max-width:1240px!important;padding:6.2rem 2rem 4rem!important;}
body.no-nav .block-container,.welcome .block-container{padding-top:3rem!important;}
h1,h2,h3,h4{font-family:'Inter',sans-serif!important;color:var(--ink)!important;letter-spacing:-.02em;}
p{color:var(--muted);}
.stMarkdown p{margin:0;}

/* brand + top bar */
.brand{display:flex;align-items:center;gap:.7rem;font-weight:700;font-size:1.25rem;color:var(--ink);line-height:1;}
.brand .mark{width:44px;height:44px;border-radius:12px;background:var(--ink);color:#fff;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.15rem;}
.brand small{display:block;font-size:.62rem;letter-spacing:.06em;color:var(--muted);font-weight:600;margin-top:.18rem;}
.st-key-topbar{position:fixed;top:0;left:0;right:0;height:72px;background:#fff;border-bottom:1px solid var(--line);z-index:900;display:flex!important;flex-direction:column;justify-content:center;align-items:flex-start;padding:0 2.2rem;}
.st-key-nav{position:fixed;top:0;right:2rem;height:72px;z-index:1000;width:min(580px,62vw);display:flex!important;flex-direction:column;justify-content:center;}
.st-key-nav [data-testid="stHorizontalBlock"]{gap:.25rem!important;flex-wrap:nowrap!important;width:100%;}
.st-key-nav [data-testid="stColumn"]{min-width:0!important;flex:1 1 0!important;}
.st-key-nav .stButton>button{border:0!important;background:transparent!important;box-shadow:none!important;border-radius:12px!important;min-height:46px!important;padding:0 .3rem!important;width:100%;}
.st-key-nav .stButton>button p{font-size:.98rem!important;color:var(--ink)!important;margin:0!important;font-weight:600!important;}
.st-key-nav .stButton>button[kind="secondary"]{background:var(--sand)!important;}
.st-key-nav .stButton>button:hover{background:#f3ece2!important;}
.st-key-nav button span:has(>[data-testid="stIconMaterial"]){display:none!important;}
.stMarkdownEllipsis,.stMarkdownEllipsis p{overflow:visible!important;text-overflow:clip!important;white-space:nowrap!important;}

/* buttons */
.stButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:12px!important;min-height:48px!important;padding:.55rem 1.4rem!important;font-weight:600!important;font-size:1rem!important;border:1px solid var(--line)!important;background:#fff!important;color:var(--ink)!important;box-shadow:none!important;}
.stButton>button p{font-size:1rem!important;font-weight:600!important;color:inherit!important;margin:0!important;}
.stButton>button[kind="primary"]{background:var(--ink)!important;border-color:var(--ink)!important;color:#fff!important;}
.stButton>button[kind="primary"] p{color:#fff!important;}
.stButton>button:hover{border-color:var(--ink)!important;}
.stButton>button[kind="primary"]:hover{background:#44281b!important;}
.stButton>button:focus-visible{outline:2px solid var(--ink)!important;outline-offset:2px;}
.danger button{color:var(--danger)!important;border-color:var(--danger)!important;}
.danger button p{color:var(--danger)!important;}

/* text */
.kicker{display:inline-block;background:var(--sand);color:var(--ink);font-size:.72rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;border-radius:999px;padding:.45rem .9rem;margin-bottom:1.1rem;}
.eyebrow{font-size:.72rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:var(--muted);margin-bottom:.8rem;}
.h1{font-size:clamp(2.1rem,4.4vw,3.2rem);font-weight:800;line-height:1.08;letter-spacing:-.03em;color:var(--ink);margin:0 0 .9rem;}
.h2{font-size:1.65rem;font-weight:700;color:var(--ink);margin:2.2rem 0 1rem;letter-spacing:-.02em;}
.lead{font-size:1.15rem;line-height:1.6;color:var(--muted);max-width:640px;margin-bottom:1.4rem;}
.sub{font-size:1rem;line-height:1.55;color:var(--muted);margin-bottom:1.4rem;}
.banner{background:var(--sand);border-radius:14px;padding:1rem 1.3rem;color:var(--ink);font-size:.98rem;line-height:1.5;margin-top:1.6rem;}
.banner b{display:block;margin-bottom:.2rem;}
.cardbox{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.2rem 1.4rem;}
.cardbox .eyebrow{margin-bottom:.4rem;}
.cardbox .big{font-size:1.25rem;font-weight:700;color:var(--ink);}
.cardbox .meta{font-size:.92rem;color:var(--muted);margin-top:.2rem;}
.how{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.3rem 1.5rem;height:100%;}
.how .n{font-size:.85rem;font-weight:600;color:var(--muted);margin-bottom:1.2rem;}
.how .t{font-size:1.25rem;font-weight:700;color:var(--ink);margin-bottom:.5rem;}
.how .d{font-size:.98rem;color:var(--muted);}
.empty{background:#fff;border:1px solid var(--line);border-radius:18px;text-align:center;padding:2.6rem 1.2rem;}
.empty .ico{font-size:1.6rem;color:var(--muted);margin-bottom:.8rem;}
.empty .t{font-size:1.2rem;font-weight:700;color:var(--ink);margin-bottom:.3rem;}
.empty .d{color:var(--muted);font-size:.98rem;}
.hist{background:#fff;border:1px solid var(--line);border-radius:14px;padding:.9rem 1.2rem;}
.hist .d{font-size:.9rem;color:var(--muted);} .hist .t{font-size:1.15rem;font-weight:700;color:var(--ink);} .hist .m{font-size:.85rem;color:var(--muted);}

/* welcome card */
.st-key-welcome_card,.st-key-center_card{background:#fff;border:1px solid var(--line);border-radius:22px;padding:2.2rem 2.2rem 2rem;}
.st-key-center_card .brand{margin-bottom:1.4rem;}
.note{font-size:.88rem;color:var(--muted);line-height:1.5;margin:.9rem 0;}

/* progress */
.progress{display:grid;grid-template-columns:repeat(3,1fr);gap:.6rem;margin:.4rem 0 1.4rem;}
.progress span{height:5px;border-radius:5px;background:#e0d8cd;}
.progress span.on{background:var(--ink);}

/* question cards */
[class*="st-key-q_"]{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.3rem 1.4rem 1.4rem;gap:.55rem!important;margin-bottom:.4rem;}
@media(min-width:900px){[class*="st-key-q_"]{min-height:10.3rem;}}
.qt{font-size:1.15rem;font-weight:700;color:var(--ink);line-height:1.35;margin-bottom:.35rem;}
.qh{font-size:.95rem;color:var(--muted);margin-bottom:.7rem;}
[class*="st-key-q_"] [data-testid="stTextInput"] input{background:var(--cream)!important;border-radius:12px!important;font-size:1.1rem!important;min-height:50px;}

/* segmented controls look like the Figma chips */
[data-testid="stButtonGroup"],[data-testid="stButtonGroup"] [role="radiogroup"]{gap:.6rem!important;flex-wrap:wrap!important;background:transparent!important;}
[data-testid="stButtonGroup"] button{border-radius:12px!important;border:1px solid var(--line)!important;background:#fff!important;min-height:46px!important;padding:0 1.05rem!important;box-shadow:none!important;}
[data-testid="stButtonGroup"] button p{font-size:.98rem!important;color:var(--ink)!important;font-weight:500!important;margin:0!important;}
[data-testid="stButtonGroup"] button[aria-checked="true"],[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"]{background:var(--sand)!important;border:2px solid var(--ink)!important;}
[data-testid="stButtonGroup"] button[aria-checked="true"] p,[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] p{font-weight:700!important;}
[data-testid="stButtonGroup"] button:hover{border-color:var(--ink)!important;}

/* inputs */
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[class*="st-key-q_"] [data-testid="stTextInput"] input{
  border-radius:12px!important;
  font-size:1.05rem!important;
  color:#2b1a12!important;
  -webkit-text-fill-color:#2b1a12!important;
  caret-color:#2b1a12!important;
  opacity:1!important;
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder{
  color:#6e5f55!important;
  -webkit-text-fill-color:#6e5f55!important;
  opacity:1!important;
}
[data-testid="stTextInput"] label p,[data-testid="stNumberInput"] label p{font-size:.72rem!important;font-weight:700!important;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)!important;}
[data-testid="stTextInput"]>div>div,[data-testid="stNumberInput"]>div>div{border-radius:12px!important;border-color:var(--line)!important;background:#fff!important;}
[data-testid="stAlert"]{border-radius:12px!important;}
.inline-error{color:var(--danger);font-weight:600;font-size:.98rem;margin:.4rem 0 .6rem;}

/* review / answers */
.rows{background:#fff;border:1px solid var(--line);border-radius:18px;padding:.9rem 1.6rem;}
.row{display:flex;justify-content:space-between;gap:1rem;padding:.7rem 0;border-bottom:1px solid #f0ebe4;font-size:1rem;}
.row:last-child{border-bottom:0;} .row span:first-child{color:var(--muted);} .row span:last-child{font-weight:700;color:var(--ink);text-align:right;}
.ans{display:grid;grid-template-columns:repeat(4,1fr);gap:1.2rem 1.5rem;margin:.6rem 0 1.6rem;}
.ans .l{font-size:.88rem;color:var(--muted);} .ans .v{font-size:1.05rem;font-weight:700;color:var(--ink);}

/* result */
.hl{background:var(--sand);border-radius:18px;padding:1.6rem 1.8rem;margin-bottom:.4rem;}
.hl .name{font-size:2.3rem;font-weight:800;letter-spacing:-.03em;color:var(--ink);margin:.1rem 0 .6rem;}
.hl p{font-size:1.02rem;line-height:1.55;color:var(--muted);}
.act{display:grid;grid-template-columns:130px 1fr;gap:1rem;padding:1.1rem 0;border-top:1px solid var(--line);}
.act .tag{font-size:.78rem;font-weight:700;letter-spacing:.06em;color:var(--muted);text-transform:uppercase;padding-top:.15rem;}
.act .t{font-size:1.2rem;font-weight:700;color:var(--ink);margin-bottom:.25rem;} .act .d{font-size:1rem;color:var(--muted);line-height:1.55;}
.scorebox{background:#fffdfa;border:1px solid var(--line);border-radius:18px;padding:1.4rem 1.5rem;}
.scorebox .t{font-size:1.4rem;font-weight:700;color:var(--ink);margin-bottom:.4rem;}
.scorebox .d{font-size:.95rem;color:var(--muted);line-height:1.5;margin-bottom:1rem;}
.sc{display:grid;grid-template-columns:7.5rem 1fr 3rem;align-items:center;gap:.8rem;padding:.38rem 0;font-size:.95rem;color:var(--ink);}
.sc .bar{height:9px;background:#eee8df;border-radius:9px;overflow:hidden;} .sc .bar i{display:block;height:100%;background:var(--bar);border-radius:9px;}
.sc b{text-align:right;} .sc.top{color:var(--green);font-weight:700;} .sc.top .bar i{background:var(--green);}
.classes{border-top:1px solid var(--line);margin-top:1.6rem;padding-top:1.3rem;}
.classes .t{font-size:1.35rem;font-weight:700;color:var(--ink);margin-bottom:.4rem;}
.classes .d{font-size:.98rem;color:var(--muted);line-height:1.55;margin:.6rem 0;}
.classes .cl{display:flex;justify-content:space-between;font-size:.98rem;padding:.2rem 0;} .classes .cl b{color:var(--ink);} .classes .cl span{color:var(--muted);}

/* guide */
.grow{display:grid;grid-template-columns:1.1fr 2fr 2fr;gap:2rem;padding:1.5rem 0;border-top:1px solid var(--line);}
.grow .c{font-size:.78rem;font-weight:700;letter-spacing:.06em;color:var(--muted);margin-bottom:.45rem;} .grow .t{font-size:1.45rem;font-weight:700;color:var(--ink);line-height:1.25;}
.grow .l{font-size:.8rem;font-weight:800;letter-spacing:.05em;color:var(--ink);margin-bottom:.4rem;} .grow .d{font-size:1.02rem;line-height:1.6;color:var(--muted);}

/* loading */
.loadwrap{position:fixed;inset:0;z-index:3000;background:var(--cream);display:flex;align-items:center;justify-content:center;}
.loadcard{background:#fff;border:1px solid var(--line);border-radius:24px;padding:3rem 3.4rem;text-align:center;width:min(560px,92vw);}
.loadcard .brand{justify-content:center;margin-bottom:2rem;}
.loadcard .h{font-size:2.3rem;font-weight:800;color:var(--ink);letter-spacing:-.03em;line-height:1.15;margin:.2rem 0 .8rem;}
.loadcard p{font-size:1.05rem;color:var(--muted);}
.track{width:260px;max-width:70%;height:8px;background:var(--sand);border-radius:8px;margin:1.8rem auto .4rem;overflow:hidden;position:relative;}
.track i{position:absolute;left:0;top:0;height:100%;width:28%;background:var(--ink);border-radius:8px;animation:slide 1.3s ease-in-out infinite alternate;}
@keyframes slide{from{left:0}to{left:72%}}
@media(prefers-reduced-motion:reduce){.track i{animation:none;left:0;width:60%}}

/* profile */
.avatar{width:72px;height:72px;border-radius:50%;background:#e6d6c0;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.6rem;color:#5b4633;overflow:hidden;}
.avatar img{width:100%;height:100%;object-fit:cover;}

/* button rows stay in one line on phones */
.st-key-btnrow [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;}
.st-key-btnrow [data-testid="stColumn"]{min-width:0!important;}
/* tablet / mobile */
@media(max-width:900px){
 .ans{grid-template-columns:repeat(2,1fr);}
 .grow{grid-template-columns:1fr;gap:.6rem;}
 .st-key-topbar{padding:0 1.2rem;}
}
@media(max-width:640px){
 .block-container{padding:5rem 1.1rem 7rem!important;}
 .st-key-topbar{height:64px;background:var(--cream);border-bottom:0;padding:0 1.1rem;}
 .brand{font-size:1.1rem;} .brand .mark{width:40px;height:40px;} .brand small{display:none;}
 .st-key-nav{top:auto;bottom:0;left:0;right:0;width:100%;height:74px;background:#fff;border-top:1px solid var(--line);padding:0 .5rem;}
 .st-key-nav .stButton>button{min-height:58px!important;padding:.2rem 0!important;}
 .st-key-nav .stButton>button p{font-size:.72rem!important;}
 .st-key-nav button span:has(>[data-testid="stIconMaterial"]){display:inline-flex!important;}
 .st-key-nav [data-testid="stIconMaterial"]{font-size:1.4rem!important;margin:0!important;}
 .st-key-nav button>div,.st-key-nav button>div>span{flex-direction:column!important;gap:.1rem!important;align-items:center!important;}
 .act{grid-template-columns:1fr;gap:.3rem;}
 .st-key-welcome_card,.st-key-center_card{padding:1.5rem 1.3rem;}
 .loadcard{padding:2.2rem 1.4rem;}
 .h1{font-size:2.2rem;}
 .st-key-btnrow [data-testid="stColumn"]:has(.spacer-col){display:none!important;}
 .st-key-btnrow [data-testid="stColumn"]{flex:1 1 0!important;width:auto!important;}
 .st-key-btnrow [data-testid="stHorizontalBlock"]{gap:.5rem!important;}
 .st-key-btnrow .stButton>button{padding:.5rem .4rem!important;}
 .sc{grid-template-columns:6.6rem 1fr 2.6rem;}
}

/* photo upload: light dropzone (was dark/black), hide the file chip, round avatar */
[data-testid="stFileUploader"] section,[data-testid="stFileUploaderDropzone"]{background:#fff!important;border:1.5px dashed var(--bar)!important;border-radius:14px!important;color:var(--ink)!important;}
[data-testid="stFileUploaderDropzone"] *{color:var(--ink)!important;}
[data-testid="stFileUploaderDropzone"] small,[data-testid="stFileUploaderDropzoneInstructions"] span{color:var(--muted)!important;}
[data-testid="stFileUploaderDropzone"] svg{fill:var(--muted)!important;color:var(--muted)!important;}
[data-testid="stFileUploaderDropzone"] button{background:var(--ink)!important;border:0!important;border-radius:10px!important;}
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploaderDropzone"] button *{color:#fff!important;}
[data-testid="stFileUploaderFile"],[data-testid="stFileUploaderPagination"],[data-testid="stFileUploaderDeleteBtn"]{display:none!important;}
.avatar{box-shadow:0 0 0 3px #fff,0 0 0 4px var(--line);}

/* result: summary + plans */
.sumgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:18px;overflow:hidden;margin:.4rem 0 1.4rem;}
.sumgrid>div{background:#fff;padding:1.05rem 1.2rem;}
.sumgrid .l{font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:.3rem;}
.sumgrid .v{font-size:1.3rem;font-weight:700;color:var(--ink);line-height:1.2;}
.sumgrid .m{font-size:.85rem;color:var(--muted);margin-top:.2rem;}
.sumgrid .hi{background:var(--sand);}
.habits{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:.6rem 0 1rem;}
.habits .col{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1rem 1.2rem;}
.habits .h{font-size:.78rem;font-weight:800;letter-spacing:.06em;text-transform:uppercase;margin-bottom:.5rem;}
.habits .good .h{color:var(--green);} .habits .work .h{color:#8a5a1f;}
.habits ul,.plist{margin:0;padding-left:1.1rem;} .habits li,.plist li{font-size:.96rem;line-height:1.5;color:var(--ink);margin:.3rem 0;}
.twocol{display:grid;grid-template-columns:1fr 1fr;gap:1rem;}
.twocol .col{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.1rem 1.3rem;}
.twocol .h{font-size:.78rem;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin-bottom:.5rem;}
.days{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:1rem;margin-top:.8rem;}
.day{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.1rem 1.2rem;}
.day .n{font-size:.75rem;font-weight:800;letter-spacing:.08em;color:var(--muted);text-transform:uppercase;}
.day .t{font-size:1.15rem;font-weight:700;color:var(--ink);margin:.15rem 0 .6rem;}
.day .r{font-size:.93rem;line-height:1.45;color:var(--ink);margin:.45rem 0;}
.day .r b{display:inline-block;min-width:3.6rem;font-size:.72rem;letter-spacing:.06em;color:var(--green);}
.weeks{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem;margin-top:.8rem;}
.week{background:#fff;border:1px solid var(--line);border-radius:16px;padding:1.1rem 1.2rem;}
.week .t{font-size:1.1rem;font-weight:700;color:var(--ink);margin-bottom:.5rem;}
.week .f{font-size:.95rem;font-weight:600;color:var(--ink);margin-bottom:.35rem;}
.week .d{font-size:.93rem;line-height:1.5;color:var(--muted);}
.banner.warn{background:#fbeceb;border:1px solid #e3b5b1;margin:.2rem 0 1.2rem;}
.cx{padding:.8rem .9rem;border-radius:12px;margin:.35rem 0;border:1px solid transparent;}
.cx .a{display:flex;justify-content:space-between;gap:.8rem;align-items:baseline;}
.cx .a b{color:var(--ink);font-size:1rem;} .cx .a span{color:var(--muted);font-size:.85rem;white-space:nowrap;}
.cx .b{color:var(--muted);font-size:.9rem;line-height:1.45;margin-top:.2rem;}
.cx.me{background:var(--sand);border-color:var(--ink);} .cx .you{font-size:.7rem;font-weight:800;letter-spacing:.08em;text-transform:uppercase;color:var(--green);margin-top:.35rem;}
[data-testid="stForm"]{border:0!important;padding:0!important;}
[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"],[data-testid="stFormSubmitButton"]>button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--ink)!important;border-color:var(--ink)!important;color:#fff!important;}
[data-testid="stFormSubmitButton"]>button p{font-size:1rem!important;font-weight:600!important;margin:0!important;color:inherit!important;}
[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"] p,[data-testid="stFormSubmitButton"]>button[data-testid="stBaseButton-primaryFormSubmit"] p{color:#fff!important;}
.hist .d{letter-spacing:.06em;font-weight:700;}
@media(max-width:900px){.habits,.twocol{grid-template-columns:1fr;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(markup):
    st.markdown(" ".join(markup.split()) if "<pre" not in markup else markup, unsafe_allow_html=True)


def brand_html(sub=False):
    sub_html = "<small>WELLBEING</small>" if sub else ""
    return f'<div class="brand"><span class="mark">V</span><span>Vela{sub_html}</span></div>'


NAV_ITEMS = [
    ("Home", "Home", ":material/home:"),
    ("Assessment", "Assessment", ":material/checklist:"),
    ("Guide", "Guide", ":material/menu_book:"),
    ("Profile", "Profile", ":material/person:"),
    ("Exit", "Exit", ":material/logout:"),
]


def render_nav():
    page = st.session_state["page"]
    active = {"Result": "Assessment", "Manage data": "Profile", "Login": "Profile"}.get(page, page)
    with st.container(key="topbar"):
        html(brand_html(sub=True))
    with st.container(key="nav"):
        cols = st.columns(len(NAV_ITEMS))
        for col, (label, target, icon) in zip(cols, NAV_ITEMS):
            with col:
                if target == "Exit":
                    st.button(label, key="nav_exit", icon=icon, type="tertiary", on_click=exit_app, width="stretch")
                elif target == "Assessment":
                    st.button(label, key="nav_assessment", icon=icon, type="secondary" if active == target else "tertiary",
                              on_click=begin_assessment, width="stretch")
                else:
                    st.button(label, key=f"nav_{target.lower()}", icon=icon,
                              type="secondary" if active == target else "tertiary",
                              on_click=go, args=(target,), width="stretch")


def banner(text, title=None):
    t = f"<b>{escape(title)}</b>" if title else ""
    html(f'<div class="banner">{t}{escape(text)}</div>')


def kicker(text):
    html(f'<div class="kicker">{escape(text)}</div>')


def error_box():
    msg = st.session_state.pop("error", "")
    if msg:
        html(f'<div class="inline-error" role="alert">{escape(msg)}</div>')


def notice_box():
    msg = st.session_state.pop("notice", "")
    if msg:
        banner(msg)


def signin_banner(text):
    """Shown to guests when sign-in is available."""
    if auth_enabled() and not signed_in():
        banner(text, title="Want to keep your results?")
        st.button("Sign in or create account", key=f"signin_{st.session_state['page']}", on_click=go, args=("Login",))


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def greeting():
    hour = datetime.now(TZ).hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"


def profile_line(p):
    parts = [f"Age {p['age']}" if p.get("age") else "", p.get("city", ""),
             f"{p['height']:g} cm" if p.get("height") else "", f"{p['weight']:g} kg" if p.get("weight") else ""]
    return " · ".join(x for x in parts if x)


def page_welcome():
    left, right = st.columns([1.05, 1], gap="large", vertical_alignment="center")
    with left:
        html(brand_html())
        html('<div style="height:1.6rem"></div><div class="h1">Wellbeing, made personal.</div>'
             '<div class="lead">A calmer way to reflect on your everyday habits. Answer a few simple questions and see '
             'which weight category your habits most resemble.</div>')
        banner("Health information is private. This assessment is not a diagnosis.")
    with right:
        with st.container(key="welcome_card"):
            html('<div class="eyebrow">A PRIVATE, PERSONAL JOURNEY</div><div class="h1" style="font-size:2.2rem">Your health, your pace</div>'
                 '<div class="sub">No account needed. It takes about 2 minutes. As a guest, your answers are not saved after you '
                 'close this page' + ('. Sign in if you want to keep your results.' if auth_enabled() else '.') + '</div>')
            st.button("Start assessment", type="primary", key="w_start", on_click=begin_assessment, width="stretch")
            html('<div class="note" style="text-align:center">Want to look around first?</div>')
            st.button("See how it works", key="w_how", on_click=go, args=("Home",), width="stretch")
            if auth_enabled():
                html('<div class="note" style="text-align:center">Already have an account?</div>')
                st.button("Sign in or create account", key="w_signin", on_click=go, args=("Login",), width="stretch")


def page_home():
    ss = st.session_state
    p = ss["profile"]
    first = p["name"].split()[0] if p["name"].strip() else ""
    notice_box()
    kicker("A SIMPLE STARTING POINT")
    html(f'<div class="h1">{greeting()}{", " + escape(first) if first else ""}</div>')
    html(f'<div class="lead">{escape(profile_line(p)) + ". " if profile_line(p) else ""}Reflect on your health habits at your own pace.</div>')
    st.button("Start Assessment", type="primary", key="home_start", on_click=begin_assessment)

    html('<div class="h2">Your health snapshot</div>')
    c1, c2 = st.columns(2, gap="medium")
    history = ss["history"]
    with c1:
        name = escape(p["name"]) if p["name"].strip() else "Guest"
        meta = escape(profile_line(p)) if profile_line(p) else "Optional. You can add your details in Profile."
        if signed_in():
            meta += f'<br>Signed in as {escape(user_email())}'
        html(f'<div class="cardbox"><div class="eyebrow">ACTIVE PROFILE</div><div class="big">{name}</div><div class="meta">{meta}</div></div>')
    with c2:
        if history:
            html(f'<div class="cardbox"><div class="eyebrow">LATEST RESULT</div><div class="big">{escape(result_label(history[0]))}</div>'
                 f'<div class="meta">{escape(history[0]["date"])}</div></div>')
        else:
            html('<div class="cardbox"><div class="eyebrow">LATEST RESULT</div><div class="big">No result yet</div>'
                 '<div class="meta">Complete an assessment to see it here.</div></div>')

    html('<div class="h2">Assessment History</div>')
    if history:
        for i, r in enumerate(history[:5]):
            a, b, c = st.columns([5, 1.1, 1.1], vertical_alignment="center")
            who = escape(r["person"]["name"]) if r["person"]["name"] else "Guest"
            with a:
                html(f'<div class="hist"><div class="d">{escape(r["date"])}</div><div class="t">{escape(result_label(r))}</div><div class="m">{who}</div></div>')
            with b:
                st.button("Open", type="primary", key=f"h_open_{i}", on_click=open_result, args=(i,), width="stretch")
            with c:
                if st.button("Delete", key=f"h_del_{i}", width="stretch"):
                    dialog_delete_one(i)
    else:
        html('<div class="empty"><div class="ico">◷</div><div class="t">No assessments yet</div>'
             '<div class="d">' + ("Your completed assessments are saved to your account and will appear here."
                                  if signed_in() else "Your completed assessments will appear here while this page is open. "
                                  "Guests' results are not saved.") + '</div></div>')

    html('<div class="h2">How it works</div>')
    cols = st.columns(3, gap="medium")
    for col, (n, t, d) in zip(cols, [("01", "Answer", "Tell us about your usual habits."),
                                     ("02", "Review", "Check your answers before continuing."),
                                     ("03", "Read your result", "Understand your category and what to do next.")]):
        with col:
            html(f'<div class="how"><div class="n">{n}</div><div class="t">{t}</div><div class="d">{d}</div></div>')
    banner("Health is more than a category. Results are estimates from your habits, not a diagnosis.")
    signin_banner("You are using Vela as a guest, so results disappear when you close this page. Sign in to save them.")


@st.dialog("Delete this result?")
def dialog_delete_one(index):
    history = st.session_state["history"]
    if index >= len(history):
        st.rerun()
    r = history[index]
    st.write(f"{r['date']} · {result_label(r)}")
    st.caption("This removes the result from your account. It cannot be undone." if signed_in()
               else "This removes the result from this page. It cannot be undone.")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="danger">', unsafe_allow_html=True)
        if st.button("Delete result", key="dlg_del_one", width="stretch"):
            ok = True
            if signed_in() and r.get("id"):
                try:
                    db.delete_result(user_email(), r["id"])
                except Exception:
                    ok = False
            if ok:
                deleted = history.pop(index)
                if st.session_state.get("current") is deleted:
                    st.session_state["current"] = None
                st.rerun()
            st.error("Could not delete this result right now. Please try again.")
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        if st.button("Keep result", key="dlg_keep_one", width="stretch"):
            st.rerun()


@st.dialog("Delete assessment history?")
def dialog_delete_all():
    st.write("Remove all results from your account." if signed_in() else "Remove all results from this page.")
    st.caption("Health information is private. This cannot be undone.")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="danger">', unsafe_allow_html=True)
        if st.button("Delete history", key="dlg_del_all", width="stretch"):
            ok = True
            if signed_in():
                try:
                    db.delete_all_results(user_email())
                except Exception:
                    ok = False
            if ok:
                st.session_state["history"] = []
                st.session_state["current"] = None
                st.rerun()
            st.error("Could not delete your history right now. Please try again.")
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        if st.button("Cancel", key="dlg_cancel_all", width="stretch"):
            st.rerun()


def page_login():
    if signed_in():
        go("Home")
        st.rerun()
    l, m, r = st.columns([.6, 2, .6])
    with m:
        with st.container(key="center_card"):
            html(brand_html())
            html('<div class="eyebrow">ACCOUNT</div><div class="h1" style="font-size:2.2rem">Sign in to save your results</div>'
                 '<div class="sub">Keep your history and profile, and open them on any device. You can always use Vela as a guest.</div>')
            st.segmented_control("Account", ["Sign in", "Create account"], key="auth_mode", label_visibility="collapsed")
            creating = st.session_state.get("auth_mode") == "Create account"
            with st.form("auth_form", border=False):
                st.text_input("EMAIL", key="w_auth_email", placeholder="you@example.com")
                st.text_input("PASSWORD", key="w_auth_pw", type="password",
                              placeholder="At least 8 characters" if creating else "Your password")
                st.form_submit_button("Create account" if creating else "Sign in", type="primary", on_click=submit_auth, width="stretch")
            ok = st.session_state.pop("auth_ok", "")
            if ok:
                html(f'<div class="banner">{escape(ok)}</div>')
            error_box()
            if creating:
                html('<div class="note">By creating an account you agree that your profile and assessment results are stored in our '
                     'database so you can see them later. You can delete them at any time.</div>')
            if google_enabled():
                html('<div class="note" style="text-align:center">or</div>')
                st.button("Continue with Google", key="login_google", on_click=st.login, width="stretch")
            html('<div style="height:.4rem"></div>')
            st.button("Continue as guest", key="login_guest", on_click=go, args=("Home",), width="stretch")


def page_assessment_intro():
    ss = st.session_state
    person = ss["person"]
    left, mid, right = st.columns([.6, 2, .6])
    with mid:
        html('<div class="eyebrow">BEFORE YOU START</div><div class="h1" style="font-size:2.4rem">Who is this assessment for?</div>'
             '<div class="sub">All three boxes are optional. Height and weight are not used by the questions. '
             'If you add them, we show a BMI reference with your result.</div>')
        st.text_input("NAME (OPTIONAL)", value=person["name"], key="w_name", placeholder="For example, your first name")
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("HEIGHT IN CM (OPTIONAL)", min_value=100.0, max_value=230.0, value=person["height"], step=1.0, format="%g", key="w_height")
        with c2:
            st.number_input("WEIGHT IN KG (OPTIONAL)", min_value=30.0, max_value=300.0, value=person["weight"], step=0.5, format="%g", key="w_weight")
        st.button("Continue to questions", type="primary", key="intro_go", on_click=start_questions)


def question_card(field, title, hint, options):
    answers = st.session_state["answers"]
    with st.container(key=f"q_{field}"):
        html(f'<div class="qt">{escape(title)}</div>' + (f'<div class="qh">{escape(hint)}</div>' if hint else ""))
        key = f"w_{field}"
        if key not in st.session_state:  # first time this widget is drawn: start from the saved answer
            saved = answers[field]
            st.session_state[key] = ("" if saved is None else str(saved)) if field == "Age" else saved
        if field == "Age":
            st.text_input("Age", max_chars=3, key=key, label_visibility="collapsed",
                          placeholder="Type your age, for example 25")
        else:
            labels = dict(options)
            st.segmented_control(title, [v for v, _ in options], format_func=lambda v: labels[v],
                                 key=key, label_visibility="collapsed")


def page_assessment_step(step):
    cfg = STEPS[step]
    segments = "".join('<span class="on"></span>' if i <= step else "<span></span>" for i in range(1, 4))
    html(f'<div class="kicker">STEP {step} OF 3</div><div class="h1" style="font-size:2.6rem">{cfg["title"]}</div>'
         f'<div class="sub" style="margin-bottom:.6rem">{cfg["help"]}</div>'
         f'<div class="progress">{segments}</div>')
    qs = cfg["questions"]
    for i in range(0, len(qs), 2):
        cols = st.columns(2, gap="medium")
        for col, q in zip(cols, qs[i:i + 2]):
            with col:
                question_card(*q)
    error_box()
    with st.container(key="btnrow"):
        a, b, c, spacer = st.columns([1, 1, 1.5, 4], gap="small")
        with a:
            st.button("Back", key=f"back_{step}", on_click=prev_step, args=(step,), width="stretch")
        with b:
            st.button("Reset", key=f"reset_{step}", on_click=reset_step, args=(step,), width="stretch")
        with c:
            st.button("Review" if step == 3 else "Continue", type="primary", key=f"next_{step}", on_click=next_step, args=(step,), width="stretch")
        with spacer:
            html('<span class="spacer-col"></span>')


def page_review():
    kicker("ALMOST THERE")
    html('<div class="h1" style="font-size:2.6rem">Review your answers</div><div class="sub">Check each answer before you see your result.</div>')
    answers = st.session_state["answers"]
    rows = "".join(f'<div class="row"><span>{escape(lbl)}</span><span>{escape(show_answer(f, answers[f]))}</span></div>' for f, lbl in REVIEW_LABELS)
    html(f'<div class="rows">{rows}</div>')
    html('<div style="height:1rem"></div>')
    with st.container(key="btnrow"):
        a, b, spacer = st.columns([1, 1.4, 5], gap="small")
        with a:
            st.button("Back", key="review_back", on_click=lambda: st.session_state.update(a_step=3), width="stretch")
        with b:
            st.button("See result", type="primary", key="review_go", on_click=request_result, width="stretch")
        with spacer:
            html('<span class="spacer-col"></span>')


def page_assessment():
    step = st.session_state["a_step"]
    if step == 0:
        page_assessment_intro()
    elif step in (1, 2, 3):
        page_assessment_step(step)
    else:
        page_review()


def page_loading():
    html('<div class="loadwrap"><div class="loadcard">' + brand_html() +
         '<div class="eyebrow">ASSESSMENT COMPLETE</div><div class="h">Preparing your result</div>'
         '<p>Your result will open automatically.</p><div class="track" aria-hidden="true"><i></i></div></div></div>')
    time.sleep(1.5)
    try:
        run_prediction()
    except Exception as exc:  # show a readable message instead of a stack trace
        st.session_state["page"] = "Assessment"
        st.session_state["a_step"] = 4
        st.session_state["error"] = "Sorry, we could not calculate your result. Please try again."
        st.session_state["debug_error"] = f"{type(exc).__name__}: {exc}"
    st.rerun()


def summary_html(r, label, top_score, main_label=None):
    """Card with who the result is for, body measurements and BMI reference."""
    p = r["person"]
    age = r["answers"]["Age"]
    h, w = p.get("height"), p.get("weight")
    tiles = [
        ("Name", escape(p["name"]) if p["name"] else "Guest", escape(r["date"]), False),
        ("Age", f"{age}", "years", False),
        ("Height", f"{h:g} cm" if h else "Not added", "", False),
        ("Weight", f"{w:g} kg" if w else "Not added", "", False),
    ]
    if h and w:
        bmi, bmi_cat = bmi_info(h, w)
        meta = "Adult ranges do not apply under 20" if age < 20 else bmi_cat
        tiles.append(("BMI", f"{bmi:.1f}", escape(meta), False))
        if age >= 20:
            lo, hi = 18.5 * (h / 100) ** 2, 24.9 * (h / 100) ** 2
            tiles.append(("Healthy weight range", f"{lo:.0f}–{hi:.0f} kg", "BMI 18.5 to 24.9 at your height", False))
    else:
        tiles.append(("BMI", "Not available", "Add height and weight to see it", False))
    if main_label:
        tiles.append(("Category", escape(main_label), "Based on your BMI", True))
    else:
        tiles.append(("Category", escape(label), f"From your habits · match {top_score:.0%}", True))
    return '<div class="sumgrid">' + "".join(
        f'<div class="{"hi" if hi_ else ""}"><div class="l">{l}</div><div class="v">{v}</div>'
        + (f'<div class="m">{m}</div>' if m else "") + "</div>"
        for l, v, m, hi_ in tiles) + "</div>"


def li(items):
    return "<ul>" + "".join(f"<li>{escape(x)}</li>" for x in items) + "</ul>"


def plan_section(group, age):
    plan = PLANS[group]
    html('<div class="h2" style="border-top:1px solid var(--line);padding-top:1.6rem">Your personal plan</div>'
         f'<div class="sub">{escape(plan["goal"])}</div>')
    html('<div class="twocol">'
         f'<div class="col"><div class="h">Foods to choose</div>{li(plan["eat"])}</div>'
         f'<div class="col"><div class="h">Foods to limit</div>{li(plan["limit"])}</div>'
         f'<div class="col" style="grid-column:1/-1"><div class="h">Exercise ideas</div>{li(plan["move"])}</div></div>')

    html('<div class="h2" style="margin-bottom:.5rem">Day-by-day plan</div>')
    view = st.segmented_control("Plan length", ["7 days", "30 days"], default="7 days", key="plan_view",
                                label_visibility="collapsed") or "7 days"
    if view == "7 days":
        html('<div class="days">' + "".join(
            f'<div class="day"><div class="n">Day {i}</div><div class="t">{escape(t)}</div>'
            f'<div class="r"><b>EAT</b> {escape(e)}</div><div class="r"><b>MOVE</b> {escape(m)}</div>'
            f'<div class="r"><b>HABIT</b> {escape(hb)}</div></div>'
            for i, (t, e, m, hb) in enumerate(plan["week"], 1)) + "</div>")
    else:
        html('<div class="weeks">' + "".join(
            f'<div class="week"><div class="t">{escape(t)}</div><div class="f">{escape(f)}</div>'
            f'<div class="d">{escape(d)}</div></div>' for t, f, d in plan["month"]) + "</div>")

    html('<div class="h2" style="margin-bottom:.5rem">Healthy lifestyle habits</div>'
         f'<div class="twocol"><div class="col" style="grid-column:1/-1">{li(plan["habits"])}</div></div>')
    note = ("This is general guidance for adults, not medical advice. If you have a health condition, pain, or take medication, ask a "
            "healthcare professional before changing your food or activity. Stop and seek advice if you feel unwell.")
    if age < 20:
        note = ("You are under 20, so adult BMI ranges and weight goals may not apply to you. Please ask a doctor or school health "
                "service what is right for you. " + note)
    banner(note, title="Before you start")


def page_result():
    ss = st.session_state
    r = ss.get("current") or (ss["history"][0] if ss["history"] else None)
    if r is None:
        html('<div class="h1" style="font-size:2.4rem">No result yet</div><div class="sub">Complete an assessment to see your result.</div>')
        st.button("Start Assessment", type="primary", on_click=begin_assessment)
        return
    pred = r["prediction"]
    label = CLASS_LABELS[pred]
    group = plan_group(pred)
    who = r["person"]["name"]
    age = r["answers"]["Age"]
    # Measured BMI is a better guide to body size than a habits-only estimate: when available, BMI is the headline category.
    bmi_key = bmi_class_key(r["person"].get("height"), r["person"].get("weight"), age)
    bmi_grp = bmi_group(r["person"].get("height"), r["person"].get("weight"), age)
    use_bmi = bmi_key is not None
    mismatch = use_bmi and bmi_grp != group
    if use_bmi:
        group = bmi_grp
    main_label = bmi_label(bmi_key) if use_bmi else label
    highlight = ({k for k in CLASS_ORDER if k.startswith("Overweight")} if use_bmi and bmi_key.startswith("Overweight")
                 else {bmi_key} if use_bmi else {pred})
    notice_box()
    html('<div class="eyebrow">YOUR RESULT</div><div class="h1">Your screening result</div>'
         f'<div class="sub">{"For " + escape(who) + " · " if who else ""}{escape(r["date"])}. This is an estimate, not a diagnosis.</div>')
    html(summary_html(r, label, r["scores"].get(pred, 0.0), main_label if use_bmi else None))
    if mismatch:
        bmi_val, bmi_name = bmi_info(r["person"]["height"], r["person"]["weight"])
        html('<div class="banner warn"><b>Your habits and your BMI do not agree</b>'
             f'Your category follows your BMI of {bmi_val:.1f} ({escape(bmi_name)}), because it comes from your measured height and weight. '
             f'Your habits matched “{escape(label)}”, but that estimate only uses lifestyle answers and age and cannot see your body size, '
             'so treat it as a rough guide. The plan below follows your BMI range. '
             'A healthcare professional can tell you what this means for you.</div>')
    left, right = st.columns([1.2, 1], gap="large")
    intro, items = advice_for(BMI_REP[group] if use_bmi else pred)
    with left:
        ranked = sorted(r["scores"].items(), key=lambda kv: kv[1], reverse=True)
        close = ""
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.05:
            close = (f' Your answers were almost as close to “{escape(CLASS_LABELS[ranked[1][0]])}” '
                     f'({ranked[1][1]:.0%} vs {ranked[0][1]:.0%}), so treat this as a rough guide.')
        if use_bmi:
            bmi_val = r["person"]["weight"] / (r["person"]["height"] / 100) ** 2
            html(f'<div class="hl"><div class="eyebrow">YOUR CATEGORY · FROM YOUR BMI</div><div class="name">{escape(main_label)}</div>'
                 f'<p>Your BMI is {bmi_val:.1f}, calculated from your height and weight. <b>In plain words:</b> {escape(bmi_plain(bmi_key))} '
                 'It does not tell you how healthy you are and is not a diagnosis.</p></div>')
            html('<div style="height:.8rem"></div>')
            html(f'<div class="cardbox"><div class="eyebrow">HABIT-BASED ESTIMATE</div><div class="big">{escape(label)} · {r["scores"].get(pred, 0.0):.0%}</div>'
                 '<div class="meta">The model compares your habits and age with a survey dataset. It cannot see your body size, so it can differ '
                 f'from your BMI. It is a rough guide only.{close}</div></div>')
        else:
            note = ("Adult BMI ranges do not apply under 20, so only the habit-based estimate is shown." if age < 20
                    else "Add your height and weight in a new assessment to see a BMI-based category.")
            html(f'<div class="hl"><div class="eyebrow">YOUR CATEGORY · FROM YOUR HABITS</div><div class="name">{escape(label)}</div>'
                 f'<p>“{escape(label)}” is the category your habits matched best. <b>In plain words:</b> {escape(CLASS_EXPLAIN[pred][1])} '
                 f'It does not tell you how healthy you are and is not a diagnosis.{close}</p></div>')
            html(f'<div class="note">{escape(note)}</div>')
        keep, improve = habit_insights(r["answers"], group)
        if keep or improve:
            html('<div class="h2" style="margin-top:1.6rem">What your answers show</div>'
                 '<div class="sub">Habits we noticed in your answers. These are simple notes, not the exact reasons the model chose your category.</div>')
            cols = ""
            if improve:
                cols += f'<div class="col work"><div class="h">Worth working on</div>{li(improve)}</div>'
            if keep:
                cols += f'<div class="col good"><div class="h">Already helping</div>{li(keep)}</div>'
            one = ' style="grid-template-columns:1fr"' if not (keep and improve) else ""
            html(f'<div class="habits"{one}>{cols}</div>')
        html(f'<div class="h2" style="margin-top:1.6rem">What to do next</div><div class="sub">{escape(intro)}</div>')
        html("".join(f'<div class="act"><div class="tag">{i + 1:02d} · {tag}</div><div><div class="t">{escape(t)}</div><div class="d">{escape(d)}</div></div></div>'
                     for i, (tag, t, d) in enumerate(items)))
    with right:
        rows = ""
        for c in CLASS_ORDER:
            s = max(0.0, min(1.0, r["scores"].get(c, 0.0)))
            rows += (f'<div class="sc{" top" if c == pred else ""}"><span>{CLASS_LABELS[c]}</span>'
                     f'<div class="bar"><i style="width:{s * 100:.1f}%"></i></div><b>{s:.0%}</b></div>')
        html('<div class="scorebox"><div class="t">Habit-based scores</div>'
             '<div class="d">How closely your habits and age match each category, according to the model. These are not body fat, '
             f'health risk, or your chance of having obesity.</div>{rows}</div>')
        html(classes_html(highlight, use_bmi))
    plan_section(group, age)
    signin_banner("This result will disappear when you close this page. Sign in with email to save it and the results from this session "
                  "to your account. With Google sign-in, sign in first and then take the assessment.")
    html('<div class="h2" style="border-top:1px solid var(--line);padding-top:1.6rem">Your answers</div>')
    html('<div class="ans">' + "".join(f'<div><div class="l">{escape(lbl)}</div><div class="v">{escape(show_answer(f, r["answers"][f]))}</div></div>'
                                       for f, lbl in REVIEW_LABELS) + "</div>")
    with st.container(key="btnrow"):
        a, b, c, spacer = st.columns([1.3, .8, 2.2, 4], gap="small")
        with a:
            st.button("New Assessment", type="primary", key="res_new", on_click=begin_assessment, width="stretch")
        with b:
            st.button("Home", key="res_home", on_click=go, args=("Home",), width="stretch")
        with c:
            st.button("Food & activity guide", key="res_guide", on_click=go, args=("Guide",), width="stretch")
        with spacer:
            html('<span class="spacer-col"></span>')


def page_guide():
    html('<div class="eyebrow">GUIDE</div><div class="h1">Food & activity after screening</div>'
         '<div class="sub">General guidance for adults. Choose the section that fits your result and adapt it to your needs.</div>')
    html("".join(f'<div class="grow"><div><div class="c">{c}</div><div class="t">{escape(t)}</div></div>'
                 f'<div><div class="l">FOOD</div><div class="d">{escape(f)}</div></div>'
                 f'<div><div class="l">ACTIVITY</div><div class="d">{escape(a)}</div></div></div>' for c, t, f, a in GUIDE_ROWS))
    banner("Speak with a healthcare professional if you have symptoms or concerns about your weight or eating. If you are under 20, "
           "pregnant, or managing a health condition, ask what guidance applies to you. A screening result is not a diagnosis. "
           "Reference: CDC · Adult BMI categories.", title="When to get personal advice")
    html('<div class="h2">About the questionnaire</div>'
         f'<div class="sub">Answer for your usual routine. The questions cover eating, drinking, movement and other habits. '
         f'The model compares your answers with a public survey dataset and picks the closest of seven weight categories. '
         f'It is made for ages {AGE_MIN}–{AGE_MAX}, does not use your height or weight, and can be wrong for any one person.</div>')
    st.button("Start Assessment", type="primary", key="guide_start", on_click=begin_assessment)


def page_profile():
    ss = st.session_state
    p = ss["profile"]
    html('<div class="h1" style="font-size:2.6rem">Profile & Settings</div><div class="sub">Everything here is optional. ' + ("Your details are saved to your account." if signed_in()
         else "As a guest, your details stay in this browser tab only.") + '</div>')
    wrap_l, wrap_m, wrap_r = st.columns([.25, 2, .25])
    with wrap_m:
        if auth_enabled():
            a1, a2 = st.columns([4, 1.4], vertical_alignment="center")
            with a1:
                if signed_in():
                    via = "Google" if ss["user"]["via"] == "google" else "email"
                    html(f'<div class="hist"><div class="d">SIGNED IN WITH {via.upper()}</div><div class="t" style="font-size:1.05rem">{escape(user_email())}</div></div>')
                else:
                    html('<div class="hist"><div class="d">GUEST</div><div class="t" style="font-size:1.05rem">Sign in to save your results</div></div>')
            with a2:
                if signed_in():
                    st.button("Sign out", key="p_signout", on_click=exit_app, width="stretch")
                else:
                    st.button("Sign in", type="primary", key="p_signin", on_click=go, args=("Login",), width="stretch")
            html('<div style="height:.8rem"></div>')
        with st.container(key="center_card"):
            c1, c2 = st.columns([.6, 3], vertical_alignment="center")
            with c1:
                if ss["photo"]:
                    b64 = base64.b64encode(ss["photo"]["data"]).decode()
                    html(f'<div class="avatar"><img alt="Profile photo" src="data:{ss["photo"]["type"]};base64,{b64}"></div>')
                else:
                    html(f'<div class="avatar">{escape(p["name"][:1].upper()) if p["name"].strip() else "G"}</div>')
            with c2:
                html('<div class="qt">Profile photo</div><div class="qh">Optional. Kept only while this page is open.</div>')
            html('<div style="height:.4rem"></div>')
            photo = st.file_uploader("Change photo", type=["png", "jpg", "jpeg"], key=f"w_photo_{ss['photo_n']}",
                                     label_visibility="collapsed")
            if photo is not None and (not ss["photo"] or ss["photo"]["name"] != photo.name):
                avatar = make_avatar(photo)
                if avatar:
                    ss["photo"] = avatar
                    ss["photo_n"] += 1  # fresh, empty uploader: no leftover file chip
                    st.rerun()
                st.error("That file could not be read as an image. Try a PNG or JPG.")
            if ss["photo"]:
                st.button("Remove photo", key="p_remove_photo", on_click=remove_photo)
            html('<div class="h2" style="margin-top:1.2rem">Your profile</div>')
            name = st.text_input("DISPLAY NAME", value=p["name"], key="p_name", placeholder="Optional")
            a, b = st.columns(2)
            with a:
                age = st.number_input("AGE", min_value=AGE_MIN, max_value=100, value=p["age"], step=1, key="p_age")
            with b:
                city = st.text_input("CITY / REGION", value=p["city"], key="p_city", placeholder="Optional")
            c, d = st.columns(2)
            with c:
                height = st.number_input("HEIGHT IN CM", min_value=100.0, max_value=230.0, value=p["height"], step=1.0, format="%g", key="p_height")
            with d:
                weight = st.number_input("WEIGHT IN KG", min_value=30.0, max_value=300.0, value=p["weight"], step=0.5, format="%g", key="p_weight")
            if st.button("Save changes", type="primary", key="p_save"):
                ss["profile"] = {"name": name.strip(), "age": age, "city": city.strip(), "height": height, "weight": weight}
                if signed_in():
                    try:
                        db.save_profile(user_email(), ss["profile"])
                        st.success("Saved to your account.")
                    except Exception:
                        logging.exception("save_profile failed")
                        st.error("Saved for this session, but we could not save it to your account. Please try again.")
                else:
                    st.success("Saved for this session.")
        latest = ss["history"][0] if ss["history"] else None
        if latest:
            banner(f"Latest estimated category: {result_label(latest)}. An estimate from your answers, not a diagnosis "
                   "or a complete measure of health.", title=f"Wellbeing snapshot · {latest['date']}")
        html('<div style="height:.8rem"></div>')
        m1, m2 = st.columns([4, 1.2], vertical_alignment="center")
        with m1:
            html('<div class="hist"><div class="t" style="font-size:1.05rem">Manage my data</div></div>')
        with m2:
            st.button("Open", key="p_manage", on_click=go, args=("Manage data",), width="stretch")
        d1, d2 = st.columns([4, 1.2], vertical_alignment="center")
        with d1:
            html('<div class="hist"><div class="t" style="font-size:1.05rem">Delete assessment history</div></div>')
        with d2:
            st.markdown('<div class="danger">', unsafe_allow_html=True)
            if st.button("Delete history", key="p_delete", width="stretch"):
                dialog_delete_all()
            st.markdown("</div>", unsafe_allow_html=True)
        banner("Health information is private. Your results and profile are stored in your account database and only you can see them. You can delete them at any time."
               if signed_in() else "Health information is private. As a guest, nothing on this page is sent to or stored on a server.")


def page_manage():
    html('<div class="h1" style="font-size:2.6rem">Manage my data</div><div class="sub">You stay in control of your information.</div>')
    l, m, r = st.columns([.25, 2, .25])
    with m:
        if signed_in():
            body = ("Your profile and assessment results are saved in a database under your account email. Your answers are only used to "
                    "calculate your result. Only you can see your saved results in this app. Deleting a result removes it from the database.")
            what = "You can delete results here at any time. Use Exit to sign out on this device."
        else:
            body = ("Your answers, results and profile details are kept only in this browser tab while it is open. They are not saved to "
                    "an account or a database, and they disappear when you close or refresh the page.")
            what = "You can delete your results at any time, or use Exit to clear everything."
        html(f'<div class="cardbox"><div class="big">Your health information is private.</div>'
             f'<div class="meta" style="font-size:1rem;margin-top:.5rem">{escape(body)}</div></div>')
        banner(what, title="What this means")
        html('<div style="height:.8rem"></div>')
        st.markdown('<div class="danger">', unsafe_allow_html=True)
        if st.button("Delete assessment history", key="m_delete"):
            dialog_delete_all()
        st.markdown("</div>", unsafe_allow_html=True)
        st.button("Back to Profile & Settings", key="m_back", on_click=go, args=("Profile",))


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
sync_google()
page = st.session_state["page"]
if page not in {"Welcome", "Loading"}:
    render_nav()

try:
    load_pipeline()
except Exception as exc:
    st.error(f"The prediction model could not be loaded. {exc}")
    st.stop()

if page == "Home":
    page_home()
elif page == "Assessment":
    page_assessment()
elif page == "Result":
    page_result()
elif page == "Loading":
    page_loading()
elif page == "Guide":
    page_guide()
elif page == "Profile":
    page_profile()
elif page == "Manage data":
    page_manage()
elif page == "Login":
    page_login()
else:
    page_welcome()