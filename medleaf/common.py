"""Shared settings: the database, and the drugs MedLeaf covers."""
import psycopg
from pgvector.psycopg import register_vector

DSN = "host=127.0.0.1 port=5435 user=medleaf dbname=medleaf"

DRUGS = {
    "blood pressure": ["lisinopril", "enalapril", "ramipril", "losartan", "valsartan", "olmesartan", "irbesartan", "amlodipine",
                       "nifedipine", "diltiazem", "verapamil", "metoprolol succinate", "atenolol", "carvedilol", "propranolol",
                       "hydrochlorothiazide", "chlorthalidone", "furosemide", "spironolactone", "clonidine", "hydralazine",
                       "sacubitril and valsartan"],
    "diabetes": ["metformin", "glipizide", "glimepiride", "glyburide", "pioglitazone", "sitagliptin", "linagliptin", "empagliflozin",
                 "dapagliflozin", "canagliflozin", "semaglutide", "liraglutide", "dulaglutide", "tirzepatide", "insulin glargine", "acarbose"],
    "cholesterol": ["atorvastatin", "rosuvastatin", "simvastatin", "pravastatin", "ezetimibe"],
    "blood thinners": ["warfarin", "apixaban", "rivaroxaban", "dabigatran etexilate", "clopidogrel"],
}

# The label sections worth answering from, with readable names.
SECTIONS = {
    "boxed_warning": "Boxed warning", "indications_and_usage": "Indications and usage", "dosage_and_administration": "Dosage and administration",
    "contraindications": "Contraindications", "warnings_and_cautions": "Warnings and precautions", "warnings": "Warnings",
    "precautions": "Precautions", "adverse_reactions": "Adverse reactions", "drug_interactions": "Drug interactions",
    "use_in_specific_populations": "Use in specific populations", "pregnancy": "Pregnancy", "overdosage": "Overdosage",
    "mechanism_of_action": "Mechanism of action",
}


def connect(**kw):
    db = psycopg.connect(DSN, **kw)
    register_vector(db)
    return db
