import pandas as pd
import numpy as np

print("Starting the data cleaning protocol...")

# 01. LOAD THE DATA
df = pd.read_csv(r"C:\Users\ELCOT\Downloads\crime_incidents_messy.csv")

# 02. THE PRO DUPLICATE SWEEP
initial_rows = len(df)
df = df.drop_duplicates(subset=['Incident_Id'], keep='first')
print(f"Dropped {initial_rows - len(df)} duplicate records.")

# 03. STANDARDIZE CATEGORICAL COLUMNS & HANDLE BLANKS
weapon_replacements = {
    'firearm': 'Firearm', 'Gun': 'Firearm', 'Pistol': 'Firearm', 'Rifle': 'Firearm', 
    'KNIFE': 'Knife', 'hands': 'Unarmed', 'Hands/Feet': 'Unarmed', 
    'blunt object': 'Blunt Object', 'Bat': 'Blunt Object'
}
df['Weapon_Used'] = df['Weapon_Used'].replace(weapon_replacements).fillna('Unknown')

sev_map = {
    '1': 'Low', 'low': 'Low', 'Low': 'Low',
    '2': 'Medium', 'Med': 'Medium', 'MEDIUM': 'Medium', 'Medium': 'Medium',
    '3': 'High', 'high': 'High', 'High': 'High',
    '4': 'Critical', 'Crit': 'Critical', 'CRITICAL': 'Critical', 'Critical': 'Critical'
}
df['Severity'] = df['Severity'].map(sev_map).fillna('Unknown')

status_map = {
    'CLOSED': 'Closed', 'Resolved': 'Closed', 'closed': 'Closed', 'Closed': 'Closed',
    'OPEN': 'Open', 'open': 'Open', 'Open': 'Open',
    'under investigation': 'Pending', 'Under Investigation': 'Pending', 
    'Investgation': 'Pending', 'Pendng': 'Pending', 'Pending': 'Pending'
}
df['Case_Status'] = df['Case_Status'].map(status_map).fillna('Unknown')

res_map = {
    'warning': 'Warning Issued', 'Warning Issued': 'Warning Issued',
    'arrest made': 'Arrest Made', 'Arres Made': 'Arrest Made', 'Arrest Made': 'Arrest Made',
    'NO ARREST': 'No Arrest', 'No Arrest': 'No Arrest',
    'Dismissed': 'Dismissed', 'Case Dismissed': 'Dismissed'
}
df['Resolution'] = df['Resolution'].map(res_map).fillna('Unknown')

ro_map = {
    'yes': 'Yes', 'YES': 'Yes', 'Yes': 'Yes', '1': 'Yes', 'TRUE': 'Yes',
    'no': 'No', 'NO': 'No', 'No': 'No', '0': 'No', 'FALSE': 'No'
}
df['Reported_Online'] = df['Reported_Online'].astype(str).map(ro_map).fillna('Unknown')


# 04. MATH & LOGIC CORRECTIONS

df['Num_Arrests'] = pd.to_numeric(df['Num_Arrests'], errors='coerce').abs()

mask_contradiction = (df['Num_Arrests'] > 0) & (df['Resolution'] == 'No Arrest')
df.loc[mask_contradiction, 'Resolution'] = 'Arrest Made'

mask_no_arrest = (df['Resolution'] == 'No Arrest')
df.loc[mask_no_arrest, 'Num_Arrests'] = df.loc[mask_no_arrest, 'Num_Arrests'].fillna(0)

# Property Damage Value

df['Property_Loss_Usd'] = df['Property_Loss_Usd'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)

df['Property_Loss_Usd'] = pd.to_numeric(df['Property_Loss_Usd'], errors='coerce').abs()

print("Cleaning Demographics and Identifiers...")


# 05. THE AGES 

for col in ['Victim_Age', 'Suspect_Age']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].abs()
for col in ['Victim_Age', 'Suspect_Age']:
    df[col] = pd.to_numeric(df[col], errors='coerce').abs()
    df.loc[df[col] > 110, col] = np.nan


# 06. THE GENDERS (Categorical / Text Rule)

gender_map = {
    'M': 'Male', 'm': 'Male', 'male': 'Male', 'MALE': 'Male', 'Male': 'Male',
    'F': 'Female', 'f': 'Female', 'female': 'Female', 'FEMALE': 'Female', 'Female': 'Female',
    'Other': 'Other', 'O': 'Other'
}

for col in ['Victim_Gender', 'Suspect_Gender']:
    df[col] = df[col].map(gender_map).fillna('Unknown')


# 07. THE PHONE NUMBERS 
df['Victim_Phone'] = df['Victim_Phone'].astype(str)
df['Victim_Phone'] = df['Victim_Phone'].str.replace(r'\D', '', regex=True)
df['Victim_Phone'] = df['Victim_Phone'].replace({'nan': np.nan, '': np.nan})

print("Demographics and Identifiers successfully cleaned!")
df['Victim_Phone'] = df['Victim_Phone'].astype(str).str.replace(r'\D', '', regex=True)
df.loc[df['Victim_Phone'].str.len() != 10, 'Victim_Phone'] = np.nan
df['Victim_Phone'] = df['Victim_Phone'].str.replace(r'^(\d{3})(\d{3})(\d{4})$', r'\1-\2-\3', regex=True)
df['Victim_Phone'] = df['Victim_Phone'].replace('nan', np.nan)

print("Ages bounded, races standardized, and phone numbers perfectly formatted!")


# 08. THE RACES 

df['Suspect_Race'] = df['Suspect_Race'].astype(str).str.title()
df['Suspect_Race'] = df['Suspect_Race'].replace({'Nan': 'Unknown', '': 'Unknown'}).fillna('Unknown')


# 09. THE DATES (Standardize to dd-mm-yyyy)

print("Standardizing the Incident Dates...")
df['Incident_Datetime'] = pd.to_datetime(df['Incident_Datetime'], errors='coerce', dayfirst=True)
df['Incident_Datetime'] = df['Incident_Datetime'].dt.strftime('%d-%m-%Y')
df['Incident_Datetime'] = df['Incident_Datetime'].replace('NaN', np.nan)

print("Dates are successfully formatted to dd-mm-yyyy!")


# 10. TEXT EXTRACTION 

df['Notes'] = df['Notes'].astype(str).str.replace('Incident at ', '', regex=False)
df['Notes'] = df['Notes'].str.replace('. Officer responded at scene.', '', regex=False)

df['Notes'] = df['Notes'].replace('nan', np.nan)

df = df.rename(columns={'Notes': 'Cleaned_Address'})


# 11. EXPORT 

output_filename = 'crime_incidents_fully_cleaned.csv'
df.to_csv(output_filename, index=False)

print(f"Data cleaning protocol complete! Pristine dataset saved as '{output_filename}'.")
