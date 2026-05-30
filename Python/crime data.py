import pandas as pd
import numpy as np

print("Starting the data cleaning protocol...")

# 1. LOAD THE DATA
df = pd.read_csv(r"C:\Users\ELCOT\Downloads\crime_incidents_messy.csv")

# 2. THE PRO DUPLICATE SWEEP
# Target the unique ID to ensure we only delete exact, confirmed duplicates
initial_rows = len(df)
df = df.drop_duplicates(subset=['Incident_Id'], keep='first')
print(f"Dropped {initial_rows - len(df)} duplicate records.")

# 3. STANDARDIZE CATEGORICAL COLUMNS & HANDLE BLANKS
# Weapon Used
weapon_replacements = {
    'firearm': 'Firearm', 'Gun': 'Firearm', 'Pistol': 'Firearm', 'Rifle': 'Firearm', 
    'KNIFE': 'Knife', 'hands': 'Unarmed', 'Hands/Feet': 'Unarmed', 
    'blunt object': 'Blunt Object', 'Bat': 'Blunt Object'
}
df['Weapon_Used'] = df['Weapon_Used'].replace(weapon_replacements).fillna('Unknown')

# Severity
sev_map = {
    '1': 'Low', 'low': 'Low', 'Low': 'Low',
    '2': 'Medium', 'Med': 'Medium', 'MEDIUM': 'Medium', 'Medium': 'Medium',
    '3': 'High', 'high': 'High', 'High': 'High',
    '4': 'Critical', 'Crit': 'Critical', 'CRITICAL': 'Critical', 'Critical': 'Critical'
}
df['Severity'] = df['Severity'].map(sev_map).fillna('Unknown')

# Case Status
status_map = {
    'CLOSED': 'Closed', 'Resolved': 'Closed', 'closed': 'Closed', 'Closed': 'Closed',
    'OPEN': 'Open', 'open': 'Open', 'Open': 'Open',
    'under investigation': 'Pending', 'Under Investigation': 'Pending', 
    'Investgation': 'Pending', 'Pendng': 'Pending', 'Pending': 'Pending'
}
df['Case_Status'] = df['Case_Status'].map(status_map).fillna('Unknown')

# Resolution
res_map = {
    'warning': 'Warning Issued', 'Warning Issued': 'Warning Issued',
    'arrest made': 'Arrest Made', 'Arres Made': 'Arrest Made', 'Arrest Made': 'Arrest Made',
    'NO ARREST': 'No Arrest', 'No Arrest': 'No Arrest',
    'Dismissed': 'Dismissed', 'Case Dismissed': 'Dismissed'
}
df['Resolution'] = df['Resolution'].map(res_map).fillna('Unknown')

# Boolean Column (Reported Online)
ro_map = {
    'yes': 'Yes', 'YES': 'Yes', 'Yes': 'Yes', '1': 'Yes', 'TRUE': 'Yes',
    'no': 'No', 'NO': 'No', 'No': 'No', '0': 'No', 'FALSE': 'No'
}
df['Reported_Online'] = df['Reported_Online'].astype(str).map(ro_map).fillna('Unknown')


# 4. MATH & LOGIC CORRECTIONS
# Fix impossible negative arrests
df['Num_Arrests'] = pd.to_numeric(df['Num_Arrests'], errors='coerce').abs()

# The Effort Rule (Fixing the logic contradiction)
mask_contradiction = (df['Num_Arrests'] > 0) & (df['Resolution'] == 'No Arrest')
df.loc[mask_contradiction, 'Resolution'] = 'Arrest Made'

# Fill missing arrests with 0 ONLY if there was officially no arrest
mask_no_arrest = (df['Resolution'] == 'No Arrest')
df.loc[mask_no_arrest, 'Num_Arrests'] = df.loc[mask_no_arrest, 'Num_Arrests'].fillna(0)

# Property Damage Value (Strip currency symbols, fix double-decimals, and correct negatives)
# 1. Force the column to be text so we can safely strip out any lingering symbols
df['Property_Loss_Usd'] = df['Property_Loss_Usd'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)

# 2. Snap it safely back into pure math numbers, fixing any negatives along the way
df['Property_Loss_Usd'] = pd.to_numeric(df['Property_Loss_Usd'], errors='coerce').abs()


# Assuming your dataframe is loaded as 'df'
print("Cleaning Demographics and Identifiers...")

# ---------------------------------------------------------
# 1. THE AGES (Math / Measurement Rule)
# ---------------------------------------------------------
for col in ['Victim_Age', 'Suspect_Age']:
    # Force the column into numeric format (this instantly turns text like "Unknown" into blanks)
    df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Strip away any accidental negative signs
    df[col] = df[col].abs()

# ---------------------------------------------------------
# 2. THE GENDERS (Categorical / Text Rule)
# ---------------------------------------------------------
# Create a dictionary to catch all the messy shorthand
gender_map = {
    'M': 'Male', 'm': 'Male', 'male': 'Male', 'MALE': 'Male', 'Male': 'Male',
    'F': 'Female', 'f': 'Female', 'female': 'Female', 'FEMALE': 'Female', 'Female': 'Female',
    'Other': 'Other', 'O': 'Other'
}

for col in ['Victim_Gender', 'Suspect_Gender']:
    # Map the known messy text to clean text, and force all blanks to 'Unknown'
    df[col] = df[col].map(gender_map).fillna('Unknown')

# ---------------------------------------------------------
# 3. THE PHONE NUMBERS (Identifier Rule)
# ---------------------------------------------------------
# Convert to text first so we can manipulate it safely
df['Victim_Phone'] = df['Victim_Phone'].astype(str)

# Use Regex to strip out everything that is NOT a digit (removes dashes, spaces, parentheses)
# The '\D' tells Python "find anything that is not a number"
df['Victim_Phone'] = df['Victim_Phone'].str.replace(r'\D', '', regex=True)

# Replace any empty strings or literal 'nan' text back into true, safe blanks (Nulls)
df['Victim_Phone'] = df['Victim_Phone'].replace({'nan': np.nan, '': np.nan})

print("Demographics and Identifiers successfully cleaned!")


# ---------------------------------------------------------
# 1. THE AGES (Outlier Detection & Boundary Limits)
# ---------------------------------------------------------
for col in ['Victim_Age', 'Suspect_Age']:
    # First, force into numeric format and fix accidental negatives
    df[col] = pd.to_numeric(df[col], errors='coerce').abs()
    
    # The Logic Rule: If age is greater than 110, it is a typo. 
    # We replace those impossible numbers with a blank (NaN) so they don't ruin our averages.
    df.loc[df[col] > 110, col] = np.nan

# ---------------------------------------------------------
# 2. THE RACES (Standardize Text & Fill Blanks - Suspect Only)
# ---------------------------------------------------------
# Force to text, fix capitalization (e.g., 'white' or 'WHITE' becomes 'White')
df['Suspect_Race'] = df['Suspect_Race'].astype(str).str.title()

# Replace literal string 'Nan' (created by the string conversion) and actual blanks with 'Unknown'
df['Suspect_Race'] = df['Suspect_Race'].replace({'Nan': 'Unknown', '': 'Unknown'}).fillna('Unknown')

# ---------------------------------------------------------
# 3. THE PHONE NUMBER (Regex Formatting Mask)
# ---------------------------------------------------------
# Step 1: Strip out all existing dashes, spaces, and parentheses to get pure digits
df['Victim_Phone'] = df['Victim_Phone'].astype(str).str.replace(r'\D', '', regex=True)

# Step 2: Delete numbers that aren't exactly 10 digits (because they are invalid/fake)
df.loc[df['Victim_Phone'].str.len() != 10, 'Victim_Phone'] = np.nan

# Step 3: Apply the perfect 000-000-0000 formatting mask to the valid numbers
df['Victim_Phone'] = df['Victim_Phone'].str.replace(r'^(\d{3})(\d{3})(\d{4})$', r'\1-\2-\3', regex=True)

# Step 4: Clean up any leftover NaN strings so they are true blanks
df['Victim_Phone'] = df['Victim_Phone'].replace('nan', np.nan)

print("Ages bounded, races standardized, and phone numbers perfectly formatted!")


# ---------------------------------------------------------
# 4. THE DATES (Standardize to dd-mm-yyyy)
# ---------------------------------------------------------
print("Standardizing the Incident Dates...")

# Step 1: Convert the messy text into a true Python Datetime object.
# Note: 'dayfirst=True' is critical here! It tells Python that '11-01-2022' 
# means January 11th, not November 1st. 
df['Incident_Datetime'] = pd.to_datetime(df['Incident_Datetime'], errors='coerce', dayfirst=True)

# Step 2: Now that Python knows exactly what calendar day it is, 
# we force it to print the date in our exact requested format: %d (day) - %m (month) - %Y (4-digit year)
df['Incident_Datetime'] = df['Incident_Datetime'].dt.strftime('%d-%m-%Y')

# Step 3: Replace any literal 'NaN' strings (created if a date was completely missing/invalid) 
# back into true blanks so it doesn't break our data.
df['Incident_Datetime'] = df['Incident_Datetime'].replace('NaN', np.nan)

print("Dates are successfully formatted to dd-mm-yyyy!")


# 5. TEXT EXTRACTION (Boilerplate Removal)
# Strip the useless text from the beginning and end of the Notes column
df['Notes'] = df['Notes'].astype(str).str.replace('Incident at ', '', regex=False)
df['Notes'] = df['Notes'].str.replace('. Officer responded at scene.', '', regex=False)

# Clean up any literal 'nan' strings created during the conversion
df['Notes'] = df['Notes'].replace('nan', np.nan)

# Rename the column to reflect the clean data
df = df.rename(columns={'Notes': 'Cleaned_Address'})


# 6. EXPORT THE MASTERPIECE
# Save the final DataFrame without the Python index numbers
output_filename = 'crime_incidents_fully_cleaned.csv'
df.to_csv(output_filename, index=False)

print(f"Data cleaning protocol complete! Pristine dataset saved as '{output_filename}'.")
