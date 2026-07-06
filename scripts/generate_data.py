import os
import random
import pandas as pd
import numpy as np

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

DISEASE_DATA = {
    "Malaria": {
        "description": "An infectious disease caused by Plasmodium parasites, transmitted through the bites of infected female Anopheles mosquitoes.",
        "precautions": ["Use insecticide-treated bed nets", "Wear long-sleeved clothing and trousers", "Apply insect repellent containing DEET", "Keep surroundings clean and drain stagnant water"],
        "medications": "Chloroquine, Artemether-Lumefantrine, Atovaquone-Proguanil, Doxycycline",
        "diets": "High-carbohydrate meals, Fresh fruits (citrus), Coconut water, Lean protein broth",
        "workouts": "Rest, Light stretching, Short walks once fever subsides, Avoid heavy lifting",
        "primary": ["fever", "chills", "shivering", "sweating", "headache"],
        "secondary": ["muscle_pain", "nausea", "vomiting", "fatigue", "body_ache"]
    },
    "Dengue": {
        "description": "A mosquito-borne viral infection causing severe flu-like illness, and sometimes leading to a potentially lethal complication called severe dengue.",
        "precautions": ["Eliminate standing water around homes", "Use mosquito coils or vaporizers", "Wear protective clothing", "Stay hydrated and rest"],
        "medications": "Acetaminophen, Avoid NSAIDs (like Ibuprofen/Aspirin), Intravenous fluids",
        "diets": "Papaya leaf extract, Fresh pomegranate, Coconut water, Clear chicken soup",
        "workouts": "Strict bed rest, Gentle joint rotations (non-exertive), Slow breathing exercises",
        "primary": ["fever", "headache", "joint_pain", "muscle_pain", "skin_rash"],
        "secondary": ["itching", "nausea", "loss_of_appetite", "eye_pain", "fatigue"]
    },
    "Typhoid": {
        "description": "A bacterial infection caused by Salmonella enterica serovar Typhi, usually spread through contaminated food and water.",
        "precautions": ["Drink only boiled or bottled water", "Wash hands thoroughly with soap before meals", "Eat hot, freshly cooked foods", "Avoid raw fruits and vegetables"],
        "medications": "Ciprofloxacin, Ceftriaxone, Azithromycin, Oral rehydration salts (ORS)",
        "diets": "Bland food, Rice porridge (kanji), Steamed mashed potatoes, Bananas",
        "workouts": "Complete bed rest during active phase, Slow walking during recovery",
        "primary": ["fever", "stomach_ache", "headache", "fatigue", "loss_of_appetite"],
        "secondary": ["diarrhea", "constipation", "weakness", "body_ache", "mild_fever"]
    },
    "Common Cold": {
        "description": "A viral infection of the upper respiratory tract, most commonly caused by rhinoviruses.",
        "precautions": ["Wash hands frequently", "Avoid close contact with infected people", "Keep warm and rest", "Disinfect high-touch surfaces"],
        "medications": "Antihistamines, Decongestants, Cough syrup, Vitamin C and Zinc",
        "diets": "Chicken noodle soup, Ginger-honey tea, Garlic-infused broth, Citrus fruits",
        "workouts": "Light yoga, Moderate walking in fresh air, Light stretching, Avoid intense cardio",
        "primary": ["cough", "sore_throat", "runny_nose", "sneezing", "nasal_congestion"],
        "secondary": ["fatigue", "headache", "loss_of_taste", "watery_eyes", "mild_fever"]
    },
    "Influenza": {
        "description": "A contagious respiratory illness caused by influenza viruses, affecting the nose, throat, and sometimes the lungs.",
        "precautions": ["Get annual influenza vaccine", "Wash hands regularly", "Cover mouth and nose when coughing", "Stay home if feeling sick"],
        "medications": "Oseltamivir (Tamiflu), Zanamivir, Acetaminophen, Cough suppressants",
        "diets": "Warm herbal teas, Chicken broth, Bananas, Steamed rice, Hydrating fluids",
        "workouts": "Strict rest, Gentle breathing exercises, Avoid any physical training",
        "primary": ["fever", "chills", "cough", "body_ache", "fatigue"],
        "secondary": ["sore_throat", "runny_nose", "nasal_congestion", "headache", "muscle_pain"]
    },
    "Pneumonia": {
        "description": "An infection that inflames the air sacs in one or both lungs, which may fill with fluid or pus, causing cough with phlegm.",
        "precautions": ["Get pneumococcal vaccine", "Avoid smoking and secondhand smoke", "Wash hands frequently", "Practice good respiratory hygiene"],
        "medications": "Amoxicillin, Azithromycin, Levofloxacin, Bronchodilators",
        "diets": "Warm vegetable broths, Turmeric milk, Garlic, Hydrating herbal infusions",
        "workouts": "Deep breathing exercises, Chest expansion stretching, Strict rest from training",
        "primary": ["fever", "cough", "shortness_of_breath", "chest_pain", "mucus_production"],
        "secondary": ["chills", "fatigue", "weakness", "rapid_heartrate", "chest_discomfort"]
    },
    "Covid-19": {
        "description": "A respiratory illness caused by the SARS-CoV-2 virus, which spreads primarily through droplets generated when an infected person coughs, sneezes, or speaks.",
        "precautions": ["Wear high-quality face masks in crowds", "Maintain physical distance (6 feet)", "Keep rooms well-ventilated", "Monitor blood oxygen levels frequently"],
        "medications": "Paxlovid, Remdesivir, Acetaminophen, Vitamin D3 & Zinc supplements",
        "diets": "High-protein foods, Citrus fruits, Hydrating liquids, Green leafy vegetables",
        "workouts": "Breathing exercises (Pranayama), Very light indoor walking, Full rest",
        "primary": ["fever", "cough", "loss_of_taste", "loss_of_smell", "shortness_of_breath"],
        "secondary": ["fatigue", "sore_throat", "headache", "body_ache", "diarrhea"]
    },
    "Asthma": {
        "description": "A chronic condition in which your airways narrow and swell and may produce extra mucus, causing difficulty breathing.",
        "precautions": ["Identify and avoid asthma triggers", "Keep quick-relief inhaler handy", "Clean home to reduce dust and pollen", "Avoid smoking and smoke-filled rooms"],
        "medications": "Albuterol (inhaler), Fluticasone, Montelukast, Salmeterol",
        "diets": "Foods rich in magnesium (spinach, pumpkin seeds), Fatty fish (omega-3), Apples",
        "workouts": "Swimming in warm humid environments, Walking, Yoga, Gentle stretching",
        "primary": ["shortness_of_breath", "wheezing", "chest_tightness", "cough", "breathing_difficulty"],
        "secondary": ["fatigue", "chest_discomfort", "anxiety", "throat_irritation", "mucus_production"]
    },
    "Tuberculosis": {
        "description": "A potentially serious infectious bacterial disease that mainly affects the lungs, caused by Mycobacterium tuberculosis.",
        "precautions": ["Complete the entire course of TB medications", "Wear a face mask to prevent transmission", "Avoid close contact with others in poorly ventilated areas", "Ensure adequate sunlight and ventilation in the patient's room"],
        "medications": "Isoniazid, Rifampin, Ethambutol, Pyrazinamide",
        "diets": "High-calorie and high-protein foods, Milk and dairy, Ragi, Eggs, Bananas",
        "workouts": "Diaphragmatic breathing, Light walking inside house, Strict rest from exercise",
        "primary": ["cough", "blood_in_cough", "chest_pain", "weight_loss", "night_sweats"],
        "secondary": ["fatigue", "fever", "loss_of_appetite", "weakness", "mucus_production"]
    },
    "Diabetes": {
        "description": "A chronic disease that occurs either when the pancreas does not produce enough insulin or when the body cannot effectively use the insulin it produces.",
        "precautions": ["Monitor blood glucose levels regularly", "Follow a structured low-glycemic diet", "Take prescribed diabetes medications daily", "Inspect feet daily for cuts or sores"],
        "medications": "Metformin, Glipizide, Insulin, Empagliflozin",
        "diets": "Fiber-rich vegetables, Whole grains (oats, quinoa), Lean proteins, Avoid sugar",
        "workouts": "Brisk walking (30 mins daily), Resistance training, Cycling, Aerobics",
        "primary": ["frequent_urination", "excessive_thirst", "excessive_hunger", "fatigue", "blurred_vision"],
        "secondary": ["weight_loss", "slow_healing_wounds", "tingling_hands_feet", "dry_skin", "dry_mouth"]
    },
    "Hypertension": {
        "description": "Also known as high blood pressure, a long-term medical condition in which the blood pressure in the arteries is persistently elevated.",
        "precautions": ["Reduce daily dietary salt intake", "Manage stress through meditation", "Limit alcohol consumption", "Monitor blood pressure at home regularly"],
        "medications": "Lisinopril, Amlodipine, Metoprolol, Hydrochlorothiazide",
        "diets": "DASH diet, Low-sodium meals, Bananas (potassium-rich), Garlic, Leafy greens",
        "workouts": "Moderate walking, Cycling, Swimming, Gentle yoga, Breathing exercises",
        "primary": ["headache", "dizziness", "blurred_vision", "chest_pain", "palpitations"],
        "secondary": ["shortness_of_breath", "fatigue", "nosebleeds", "anxiety", "rapid_heartrate"]
    },
    "Migraine": {
        "description": "A neurological condition characterized by intense, debilitating headaches, often accompanied by sensitivity to sensory stimuli.",
        "precautions": ["Identify and avoid trigger foods", "Maintain a regular sleep schedule", "Stay well-hydrated", "Rest in a quiet, dark room during attacks"],
        "medications": "Sumatriptan, Ibuprofen, Propranolol, Amitriptyline",
        "diets": "Ginger tea, Magnesium-rich foods (almonds, spinach), Water, Avoid aged cheese",
        "workouts": "Gentle yoga, Walking in fresh air, Neck and shoulder stretches",
        "primary": ["throbbing_headache", "one_sided_headache", "sensitivity_to_light_migraine", "sensitivity_to_sound", "aura_visual_disturbances"],
        "secondary": ["nausea", "vomiting", "dizziness", "blurred_vision", "insomnia"]
    },
    "GERD": {
        "description": "Gastroesophageal reflux disease occurs when stomach acid repeatedly flows back into the tube connecting your mouth and stomach.",
        "precautions": ["Avoid lying down immediately after eating", "Eat small, frequent meals", "Avoid trigger foods like citrus and chocolate", "Elevate the head of your bed"],
        "medications": "Omeprazole, Ranitidine, Antacids (Tums), Famotidine",
        "diets": "Oatmeal, Non-citrus fruits (bananas, melons), Ginger tea, Steamed vegetables",
        "workouts": "Walking, Low-impact aerobics, Standing stretches, Avoid crunch exercises",
        "primary": ["heartburn", "acid_reflux", "difficulty_swallowing", "bloating", "chest_pain"],
        "secondary": ["chronic_cough", "throat_irritation", "nausea", "indigestion", "metallic_taste"]
    },
    "Peptic Ulcer Disease": {
        "description": "Sores that develop on the lining of the stomach, lower esophagus, or small intestine.",
        "precautions": ["Avoid spicy and highly acidic foods", "Limit use of NSAIDs like ibuprofen", "Avoid alcohol and smoking", "Reduce stress levels"],
        "medications": "Pantoprazole, Amoxicillin, Clarithromycin, Sucralfate",
        "diets": "Yogurt, Broccoli, Cabbage juice, Oatmeal, Apples, Chamomile tea",
        "workouts": "Light walking, Deep breathing exercises, Gentle stretching, Avoid high-intensity exercises",
        "primary": ["stomach_ache", "heartburn", "bloating", "nausea", "loss_of_appetite"],
        "secondary": ["vomiting", "dark_stool", "indigestion", "fatigue", "dry_mouth"]
    },
    "Hepatitis A": {
        "description": "A highly contagious liver infection caused by the hepatitis A virus, typically transmitted through contaminated food or water.",
        "precautions": ["Practice strict hand hygiene", "Drink boiled or bottled water", "Avoid alcohol completely", "Get vaccinated against Hepatitis A"],
        "medications": "Supportive care, Intravenous fluids for dehydration, Antiemetics with caution",
        "diets": "Easy-to-digest carbohydrates (rice, toast), Bananas, Apple puree, Low-fat diet",
        "workouts": "Strict bed rest during acute phase, Light walking when recovery begins",
        "primary": ["yellow_skin", "yellow_eyes", "dark_urine", "pale_stool", "abdominal_pain"],
        "secondary": ["fatigue", "nausea", "vomiting", "loss_of_appetite", "fever"]
    },
    "Hepatitis B": {
        "description": "A serious liver infection caused by the hepatitis B virus, which can become chronic and lead to cirrhosis or liver cancer.",
        "precautions": ["Do not share needles or syringes", "Practice safe sex", "Get vaccinated against HBV", "Avoid alcohol to prevent liver strain"],
        "medications": "Tenofovir, Entecavir, Interferon alfa-2b",
        "diets": "High-protein, low-fat foods, Tofu, Green tea, Cruciferous vegetables, Berry juice",
        "workouts": "Walking, Moderate cycling, Low-impact strength training, Tai Chi",
        "primary": ["yellow_skin", "yellow_eyes", "dark_urine", "abdominal_pain", "joint_pain"],
        "secondary": ["fatigue", "nausea", "loss_of_appetite", "body_ache", "vomiting"]
    },
    "Hepatitis C": {
        "description": "An infection caused by the Hepatitis C virus that attacks the liver and leads to inflammation, transmitted through blood contact.",
        "precautions": ["Avoid sharing personal items like razors or toothbrushes", "Ensure sterile equipment for tattoos/piercings", "Avoid alcohol", "Monitor liver health periodically"],
        "medications": "Sofosbuvir, Ledipasvir, Daclatasvir, Ribavirin",
        "diets": "Mediterranean diet, Olive oil, Whole grains, Fatty fish (omega-3), Leafy greens",
        "workouts": "Brisk walking, Yoga, Low-impact core exercises, Light aerobic workouts",
        "primary": ["yellow_skin", "yellow_eyes", "dark_urine", "fatigue", "abdominal_pain"],
        "secondary": ["muscle_pain", "loss_of_appetite", "nausea", "joint_pain", "depression"]
    },
    "Hepatitis D": {
        "description": "A liver disease caused by the Hepatitis D virus, which only propagates in people who are already infected with Hepatitis B.",
        "precautions": ["Prevent HBV infection through vaccination", "Avoid exposure to blood and body fluids", "Avoid alcohol consumption", "Undergo regular liver checkups"],
        "medications": "Pegylated Interferon-alpha",
        "diets": "High-calorie nutritious meals, Leafy greens, Low-sodium foods, Adequate fluids",
        "workouts": "Complete rest, Light walks inside the room, Slow stretching exercises",
        "primary": ["yellow_skin", "yellow_eyes", "dark_urine", "abdominal_pain", "joint_pain"],
        "secondary": ["fatigue", "nausea", "loss_of_appetite", "vomiting", "muscle_weakness"]
    },
    "Hepatitis E": {
        "description": "A liver infection caused by the Hepatitis E virus, commonly transmitted via fecal-oral route through contaminated drinking water.",
        "precautions": ["Drink boiled or purified water", "Wash raw vegetables and fruits thoroughly", "Ensure meat is thoroughly cooked", "Practice good personal sanitation"],
        "medications": "Supportive care, Ribavirin (for chronic or severe cases)",
        "diets": "Soft rice, Clear vegetable soup, Apple puree, Toast, Low-fat diet",
        "workouts": "Rest, Gentle ankle and wrist rotations, Avoid any exertion",
        "primary": ["yellow_skin", "yellow_eyes", "dark_urine", "pale_stool", "fever"],
        "secondary": ["abdominal_pain", "joint_pain", "nausea", "loss_of_appetite", "fatigue"]
    },
    "Chickenpox": {
        "description": "A highly contagious viral infection causing an itchy blister-like rash, caused by the Varicella-Zoster virus.",
        "precautions": ["Avoid scratching the itchy blisters", "Keep the skin clean and dry", "Isolate the patient from high-risk groups", "Apply soothing calamine lotion"],
        "medications": "Acyclovir, Acetaminophen, Calamine lotion, Antihistamines",
        "diets": "Cool, soft foods (yogurt, gelatin), Oatmeal soup, Plenty of water, Coconut water",
        "workouts": "Rest, Avoid sweating (sweat worsens rash), Gentle indoor stretching, Yoga Nidra",
        "primary": ["skin_rash", "skin_blisters", "itching", "fever", "headache"],
        "secondary": ["loss_of_appetite", "fatigue", "muscle_pain", "red_spots_on_body", "weakness"]
    },
    "Measles": {
        "description": "A highly contagious infectious disease caused by the measles virus, characterized by fever, cough, and a red maculopapular rash.",
        "precautions": ["Isolate the infected individual", "Administer MMR vaccine to household contacts", "Keep eyes shaded from bright light", "Maintain hydration"],
        "medications": "Vitamin A supplements, Acetaminophen, Cough suppressants, Saline eye drops",
        "diets": "Vitamin A-rich foods (carrots, sweet potatoes), Warm herbal tea, Pureed soups",
        "workouts": "Bed rest in a dimly lit room, Avoid exercise, Warm breathing exercises",
        "primary": ["skin_rash", "fever", "cough", "runny_nose", "red_eyes"],
        "secondary": ["sore_throat", "muscle_pain", "koplik_spots_mouth", "fatigue", "sneezing"]
    },
    "Mumps": {
        "description": "A contagious viral infection causing painful swelling of the salivary glands (parotid glands).",
        "precautions": ["Isolate the patient for at least 5 days", "Apply warm or cold compress to swollen jaw", "Drink fluids, but avoid acidic juices", "Practice thorough hand washing"],
        "medications": "Acetaminophen, Ibuprofen, Warm compresses",
        "diets": "Soft and pureed foods, Mashed potatoes, Warm broth, Smoothies, Yogurt",
        "workouts": "Strict bed rest, Gentle head turns, Very slow neck stretches",
        "primary": ["swollen_glands_neck", "fever", "headache", "pain_chewing_swallowing", "fatigue"],
        "secondary": ["muscle_pain", "loss_of_appetite", "ear_pain", "weakness", "throat_irritation"]
    },
    "Rubella": {
        "description": "Also known as German Measles, a contagious viral infection best known by its distinctive red rash, dangerous if contracted during pregnancy.",
        "precautions": ["Keep away from pregnant women", "Get MMR vaccine", "Isolate patient to prevent spread", "Ensure bed rest"],
        "medications": "Acetaminophen, NSAIDs (for joint pain), Calamine lotion",
        "diets": "Warm chicken broth, Fresh fruit juice, Rice and lentils, Steamed vegetables",
        "workouts": "Complete bed rest, Gentle wrist and ankle rotations, Avoid cardio",
        "primary": ["skin_rash", "fever", "swollen_lymph_nodes", "joint_pain", "runny_nose"],
        "secondary": ["headache", "red_eyes", "fatigue", "sore_throat", "body_ache"]
    },
    "Gastroenteritis": {
        "description": "Inflammation of the stomach and intestines, typically resulting from bacterial toxins or viral infection, commonly called food poisoning.",
        "precautions": ["Hydrate frequently with Oral Rehydration Salts (ORS)", "Wash hands thoroughly with soap", "Avoid solid food for the first few hours", "Keep raw and cooked food separate"],
        "medications": "Ondansetron (anti-emetic), Loperamide (with caution), Probiotics, ORS",
        "diets": "BRAT diet (Bananas, Rice, Applesauce, Toast), Coconut water, Clear chicken broth",
        "workouts": "Complete rest, No exercise, Gentle recovery walks once diarrhea stops",
        "primary": ["vomiting", "diarrhea", "nausea", "abdominal_pain", "stomach_ache"],
        "secondary": ["fever", "headache", "weakness", "dizziness", "excessive_thirst"]
    },
    "Appendicitis": {
        "description": "A medical emergency in which the appendix becomes inflamed, swollen, and filled with pus, requiring immediate surgical removal.",
        "precautions": ["Seek emergency medical evaluation", "Do not eat or drink before surgery", "Do not use laxatives or heating pads", "Avoid taking pain medications before diagnosis"],
        "medications": "Intravenous antibiotics, Pain management, Emergency Appendectomy (surgery)",
        "diets": "Clear liquid diet pre-surgery, Soft bland diet post-surgery, High-fiber (after recovery)",
        "workouts": "Post-surgery walking, No weightlifting or strenuous activity for 6 weeks, Deep breathing",
        "primary": ["abdominal_pain", "fever", "nausea", "vomiting", "loss_of_appetite"],
        "secondary": ["constipation", "stomach_ache", "bloating", "abdominal_pain", "weakness"]  # note: customized below to include specific symptom
    },
    "Urinary Tract Infection": {
        "description": "An infection in any part of the urinary system, including the kidneys, bladder, ureters, or urethra.",
        "precautions": ["Drink plenty of water daily", "Practice good front-to-back hygiene", "Urinate immediately after intercourse", "Avoid holding urine for long periods"],
        "medications": "Nitrofurantoin, Ciprofloxacin, Trimethoprim-Sulfamethoxazole, Phenazopyridine",
        "diets": "Cranberry juice, Blueberries, Yogurt (probiotics), Water, Avoid caffeine",
        "workouts": "Gentle walking, Light pelvic stretches, Yoga, Avoid cycling (saddle pressure)",
        "primary": ["burning_urination", "urgent_need_to_urate", "frequent_urination", "cloudy_urine", "blood_in_urine"],
        "secondary": ["lower_back_pain", "pelvic_pain", "fever", "nausea", "dark_urine"]
    },
    "Rheumatoid Arthritis": {
        "description": "A chronic inflammatory disorder that can affect more than just joints, including skin, eyes, lungs, and blood vessels.",
        "precautions": ["Maintain gentle joint movement through low-impact exercises", "Apply warm compress to stiff joints", "Avoid repetitive joint stress", "Maintain a healthy weight"],
        "medications": "Methotrexate, Ibuprofen, Prednisone, Adalimumab",
        "diets": "Anti-inflammatory foods, Fatty fish (salmon), Walnuts, Olive oil, Turmeric milk",
        "workouts": "Swimming, Water aerobics, Tai Chi, Range-of-motion stretching",
        "primary": ["joint_pain", "joint_stiffness", "swollen_joints", "morning_stiffness", "joint_deformity"],
        "secondary": ["fatigue", "fever", "weakness", "muscle_pain", "muscle_stiffness"]
    },
    "Osteoarthritis": {
        "description": "The most common form of arthritis, characterized by the gradual breakdown of joint cartilage and bone.",
        "precautions": ["Maintain a healthy weight to reduce joint load", "Avoid high-impact jumping and running", "Use supportive cushioned footwear", "Perform muscle-strengthening exercises"],
        "medications": "Acetaminophen, Naproxen, Duloxetine, Topical Capsaicin gel",
        "diets": "Dairy products (calcium), Spinach and broccoli, Fatty fish, Citrus fruits",
        "workouts": "Stationary cycling, Low-impact walking, Straight leg raises, Gentle stretching",
        "primary": ["joint_pain", "joint_stiffness", "cracking_joints_crepitus", "loss_of_flexibility", "joint_tenderness"],
        "secondary": ["bone_spurs", "weakness", "joint_warmth_feeling", "muscle_weakness", "stiffness"]
    },
    "Gout": {
        "description": "A form of inflammatory arthritis characterized by recurrent attacks of a red, tender, hot, and swollen joint, often the big toe.",
        "precautions": ["Avoid foods rich in purines (red meat, seafood)", "Stay highly hydrated to flush uric acid", "Avoid alcohol (especially beer)", "Limit high-fructose corn syrup"],
        "medications": "Allopurinol, Colchicine, Indomethacin, Prednisone",
        "diets": "Cherries, Low-fat dairy products, Celery, High intake of water, Whole grains",
        "workouts": "Complete rest of the affected joint, Elevation of joint, Light walks once pain subsides",
        "primary": ["sudden_severe_joint_pain", "joint_redness", "joint_swelling", "joint_warmth", "big_toe_pain"],
        "secondary": ["limited_range_of_motion", "fever", "headache", "chills", "weakness"]
    },
    "Chronic Kidney Disease": {
        "description": "Also called chronic kidney failure, describes the gradual loss of kidney function over months or years.",
        "precautions": ["Control high blood pressure and blood sugar strictly", "Limit daily protein, sodium, and potassium intake", "Avoid over-the-counter NSAIDs like ibuprofen", "Quit smoking and maintain healthy weight"],
        "medications": "Lisinopril, Calcium Carbonate, Erythropoietin, Diuretics",
        "diets": "Low-sodium, low-potassium, low-phosphorus foods, Controlled fluid intake, Cauliflower",
        "workouts": "Light walking, Stationary cycling, Active stretching, Avoid heavy weightlifting",
        "primary": ["fatigue", "weakness", "frequent_urination", "blood_in_urine", "swollen_ankles_feet"],
        "secondary": ["puffy_eyes", "shortness_of_breath", "metallic_taste", "bad_breath", "nausea"]
    },
    "Kidney Stone": {
        "description": "Hard deposits made of minerals and salts that form inside your kidneys, causing severe flank pain.",
        "precautions": ["Drink plenty of fluids (2-3 liters/day)", "Limit sodium and animal protein in your diet", "Avoid foods high in oxalates (spinach, nuts)", "Stay active to assist in passing the stone"],
        "medications": "Tamsulosin, Ibuprofen, Acetaminophen, Potassium Citrate",
        "diets": "High water intake, Lemon water, Calcium-rich foods with meals, Low-salt diet",
        "workouts": "Walking, Gentle jogging, Jumping jacks (helps stone descent), Lower back stretching",
        "primary": ["severe_flank_pain", "lower_back_pain", "blood_in_urine", "burning_urination", "nausea"],
        "secondary": ["vomiting", "fever", "chills", "cloudy_urine", "frequent_urination"]
    },
    "Hyperthyroidism": {
        "description": "Occurs when your thyroid gland produces too much of the hormone thyroxine, accelerating your body's metabolism.",
        "precautions": ["Avoid iodine-rich foods like seaweed", "Limit caffeine and other stimulants", "Ensure adequate calcium intake for bones", "Monitor heart rate and weight"],
        "medications": "Methimazole, Propylthiouracil, Propranolol, Radioactive Iodine",
        "diets": "Cruciferous vegetables (cabbage, broccoli), Berries, Non-iodized salt, Lean chicken",
        "workouts": "Moderate walking, Gentle strength training, Calming yoga, Avoid intense cardio",
        "primary": ["weight_loss", "rapid_heartrate", "palpitations", "nervousness", "heat_intolerance"],
        "secondary": ["anxiety", "tremors", "increased_appetite", "sweating", "goiter_neck_swelling"]
    },
    "Hypothyroidism": {
        "description": "A condition in which the thyroid gland doesn't produce enough thyroid hormone, slowing down metabolism.",
        "precautions": ["Take thyroid hormone replacement on an empty stomach", "Get thyroid levels checked regularly", "Keep skin well-moisturized", "Maintain a consistent sleep schedule"],
        "medications": "Levothyroxine (Synthroid)",
        "diets": "Iodized salt, Brazil nuts (selenium), High-fiber foods, Eggs, Vegetables",
        "workouts": "Brisk walking, Moderate weight training, Water aerobics, Aerobic cardio",
        "primary": ["weight_gain", "fatigue", "cold_intolerance", "constipation", "dry_skin"],
        "secondary": ["muscle_weakness", "puffy_face", "slow_heartrate", "brittle_nails", "hair_loss"]
    },
    "Psoriasis": {
        "description": "A skin disease that causes red, itchy scaly patches, most commonly on the knees, elbows, trunk and scalp.",
        "precautions": ["Keep skin well moisturized daily", "Avoid skin injuries (scrapes, cuts)", "Manage stress through relaxation techniques", "Avoid cold, dry weather when possible"],
        "medications": "Topical Corticosteroids, Coal tar ointments, Methotrexate, Adalimumab",
        "diets": "Anti-inflammatory foods, Turmeric, Salmon (omega-3), Olive oil, Avoid gluten if sensitive",
        "workouts": "Walking, Moderate outdoor cardio (sunlight helps), Low-impact yoga, Swimming",
        "primary": ["skin_rash", "red_patches_skin", "silbery_scales", "dry_cracked_skin", "burning_skin"],
        "secondary": ["itching", "joint_pain", "pitted_nails", "skin_peeling", "fatigue"]
    },
    "Eczema": {
        "description": "Also called atopic dermatitis, a condition that makes your skin red and itchy, common in children but can occur at any age.",
        "precautions": ["Apply thick creams or ointments twice daily", "Avoid harsh soaps and detergents", "Wear soft cotton fabrics", "Take short, lukewarm baths instead of hot showers"],
        "medications": "Hydrocortisone cream, Tacrolimus ointment, Dupilumab, Oral antihistamines",
        "diets": "Anti-inflammatory foods, Probiotic yogurt, Apples, Blueberries, Avoid dairy/eggs if allergic",
        "workouts": "Walking in cool environments, Gentle yoga, Wash sweat off immediately after exercise",
        "primary": ["dry_skin", "itching", "red_to_brownish_patches", "small_raised_bumps", "cracked_scaly_skin"],
        "secondary": ["raw_sensitive_skin", "skin_peeling", "insomnia", "anxiety", "bleeding_gums"]
    },
    "Acne": {
        "description": "A skin condition that occurs when your hair follicles become plugged with oil and dead skin cells, causing pimples.",
        "precautions": ["Wash your face twice a day with gentle cleanser", "Avoid touching or popping pimples", "Use oil-free, non-comedogenic cosmetics", "Keep hair clean and off your face"],
        "medications": "Benzoyl peroxide, Salicylic acid, Topical Tretinoin, Isotretinoin (Accutane)",
        "diets": "Low-glycemic index foods, Green tea, Zinc-rich foods (beans, seeds), Water",
        "workouts": "Outdoor running, General gym exercises, Wash face immediately post-workout",
        "primary": ["blackheads", "whiteheads", "pus_filled_pimples", "skin_redness", "oily_skin"],
        "secondary": ["skin_scarring", "itching", "anxiety", "depression", "face_swelling"]
    },
    "Allergy": {
        "description": "A condition in which the immune system reacts abnormally to a foreign substance (allergen) like pollen, dust, or dander.",
        "precautions": ["Avoid known triggers (pollen, dust mites, pet dander)", "Keep windows closed during high-pollen seasons", "Use a HEPA air purifier in bedrooms", "Wash hands after touching animals"],
        "medications": "Cetirizine (Zyrtec), Loratadine (Claritin), Fluticasone nasal spray, Montelukast",
        "diets": "Ginger, Citrus fruits (vitamin C), Local raw honey, Onions, Garlic",
        "workouts": "Indoor exercises, Gym workouts, Indoor cycling, Pilates, Yoga",
        "primary": ["sneezing", "runny_nose", "itchy_nose_eyes", "watery_eyes", "nasal_congestion"],
        "secondary": ["coughing", "fatigue", "skin_hives", "sore_throat", "headache"]
    },
    "Bronchitis": {
        "description": "Inflammation of the lining of your bronchial tubes, which carry air to and from your lungs.",
        "precautions": ["Avoid cigarette smoke and air pollutants", "Wear a mask in cold, dry air", "Use a cool-mist humidifier in your room", "Get plenty of rest and fluids"],
        "medications": "Dextromethorphan (cough syrup), Albuterol inhaler, Guaifenesin (expectorant)",
        "diets": "Warm herbal teas with honey, Ginger, Chicken soup, Hot lemon water",
        "workouts": "Diaphragmatic breathing, Slow walking in warm indoor air, Gentle stretching",
        "primary": ["cough", "mucus_production", "fatigue", "shortness_of_breath", "chest_discomfort"],
        "secondary": ["mild_fever", "chills", "sore_throat", "nasal_congestion", "headache"]
    },
    "Sinusitis": {
        "description": "An inflammation or swelling of the tissue lining the sinuses, often caused by viral or bacterial infections.",
        "precautions": ["Inhale steam from hot water 2-3 times daily", "Use saline nasal sprays or rinses", "Apply a warm washcloth to your face", "Avoid sudden temperature changes"],
        "medications": "Fluticasone nasal spray, Pseudoephedrine (decongestant), Ibuprofen, Antibiotics (if bacterial)",
        "diets": "Spicy foods (cayenne pepper, garlic), Pineapple (bromelain), Hot broths, Warm tea",
        "workouts": "Gentle walking, Light stretching, Avoid inversion yoga poses (like downward dog)",
        "primary": ["nasal_congestion", "thick_nasal_discharge", "facial_pressure", "headache", "facial_pain"],
        "secondary": ["cough", "sore_throat", "bad_breath", "fatigue", "ear_pain"]
    },
    "Anemia": {
        "description": "A condition in which you lack enough healthy red blood cells to carry adequate oxygen to your body's tissues.",
        "precautions": ["Eat a diet rich in iron, folate, and vitamin B12", "Consume vitamin C foods alongside iron to boost absorption", "Avoid drinking tea or coffee with meals", "Take iron supplements as directed"],
        "medications": "Oral Iron supplements (Ferrous Sulfate), Vitamin B12 injections, Folic acid, Epoetin alfa",
        "diets": "Spinach, Red meat, Lentils, Pomegranate juice, Beetroot, Citrus fruits",
        "workouts": "Moderate walking, Gentle Hatha yoga, Light bodyweight exercises, Avoid high intensity",
        "primary": ["fatigue", "weakness", "pale_skin", "cold_hands_feet", "dizziness"],
        "secondary": ["shortness_of_breath", "chest_pain", "brittle_nails", "rapid_heartrate", "headache"]
    }
}

# Append manual adjustment for Appendicitis to ensure correct symptoms mapping
DISEASE_DATA["Appendicitis"]["primary"] = ["abdominal_pain", "fever", "nausea", "vomiting", "loss_of_appetite"]
DISEASE_DATA["Appendicitis"]["secondary"] = ["constipation", "stomach_ache", "bloating", "weakness", "lower_right_abdominal_pain"]

# Collect all unique symptoms
all_symptoms = set()
for disease, info in DISEASE_DATA.items():
    all_symptoms.update(info["primary"])
    all_symptoms.update(info["secondary"])

# Make sure we have 130+ symptoms by adding filler/general symptoms if needed
extra_symptoms = [
    "throat_tightness", "throat_irritation", "swelling_of_tongue", "swelling_joints", 
    "swollen_glands_neck", "swollen_lymph_nodes", "pelvic_pain", "puffy_face", 
    "puffy_eyes", "pitted_nails", "flank_pain", "double_vision", "difficulty_swallowing", 
    "dark_stool", "cracking_joints_crepitus", "cold_intolerance", "cloudy_urine", 
    "chest_tightness", "burning_urination", "burning_skin", "bone_spurs", "body_ache", 
    "blood_in_urine", "blood_in_cough", "big_toe_pain", "bad_breath", "anxiety", 
    "abdominal_pain", "metallic_taste", "goiter_neck_swelling", "koplik_spots_mouth", 
    "pain_chewing_swallowing", "silbery_scales", "sudden_severe_joint_pain", 
    "morning_stiffness", "joint_deformity", "loss_of_flexibility", "joint_tenderness", 
    "joint_warmth_feeling", "joint_redness", "joint_swelling", "joint_warmth", 
    "limited_range_of_motion", "severe_flank_pain", "urgent_need_to_urate", 
    "memory_difficulty", "muscle_stiffness", "red_spots_on_body", "insomnia",
    "depression", "nosebleeds", "coughing", "stiffness", "face_swelling",
    "facial_pain"
]
all_symptoms.update(extra_symptoms)
all_symptoms_list = sorted(list(all_symptoms))

print(f"Total diseases: {len(DISEASE_DATA)}")
print(f"Total symptoms: {len(all_symptoms_list)}")

def generate_csv_datasets():
    # Make directories if not exist
    os.makedirs("data", exist_ok=True)
    
    # 1. Generate description.csv
    descriptions = []
    for d, info in DISEASE_DATA.items():
        descriptions.append({"Disease": d, "Description": info["description"]})
    pd.DataFrame(descriptions).to_csv("data/description.csv", index=False)
    
    # 2. Generate precautions.csv
    precautions = []
    for d, info in DISEASE_DATA.items():
        p_list = info["precautions"]
        precautions.append({
            "Disease": d,
            "Precaution_1": p_list[0] if len(p_list) > 0 else "",
            "Precaution_2": p_list[1] if len(p_list) > 1 else "",
            "Precaution_3": p_list[2] if len(p_list) > 2 else "",
            "Precaution_4": p_list[3] if len(p_list) > 3 else ""
        })
    pd.DataFrame(precautions).to_csv("data/precautions.csv", index=False)
    
    # 3. Generate medications.csv
    medications = []
    for d, info in DISEASE_DATA.items():
        medications.append({"Disease": d, "Medications": info["medications"]})
    pd.DataFrame(medications).to_csv("data/medications.csv", index=False)
    
    # 4. Generate diets.csv
    diets = []
    for d, info in DISEASE_DATA.items():
        diets.append({"Disease": d, "Diets": info["diets"]})
    pd.DataFrame(diets).to_csv("data/diets.csv", index=False)
    
    # 5. Generate workout.csv
    workouts = []
    for d, info in DISEASE_DATA.items():
        workouts.append({"Disease": d, "Workouts": info["workouts"]})
    pd.DataFrame(workouts).to_csv("data/workout.csv", index=False)
    
    # 6. Generate synthetic patient symptoms dataset (disease_symptoms.csv)
    # Target: 100 cases per disease = 4000 total cases
    samples_per_disease = 100
    rows = []
    
    for disease, info in DISEASE_DATA.items():
        primary = set(info["primary"])
        secondary = set(info["secondary"])
        
        for _ in range(samples_per_disease):
            row = {}
            for s in all_symptoms_list:
                # Determine probability based on category
                if s in primary:
                    # High probability for primary symptoms
                    prob = 0.90
                elif s in secondary:
                    # Medium probability for secondary symptoms
                    prob = 0.45
                else:
                    # Low background noise
                    prob = 0.02
                
                row[s] = 1 if random.random() < prob else 0
            
            row["Disease"] = disease
            rows.append(row)
            
    df = pd.DataFrame(rows)
    # Reorder columns to place Disease at the end
    cols = [c for c in df.columns if c != "Disease"] + ["Disease"]
    df = df[cols]
    df.to_csv("data/disease_symptoms.csv", index=False)
    print("CSV datasets generated and saved under data/")

if __name__ == "__main__":
    generate_csv_datasets()
