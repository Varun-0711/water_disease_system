import sqlite3
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "water.db")

def migrate():
    print(f"Migrating database at {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    new_columns = [
        ("hardness", "FLOAT"),
        ("solids", "FLOAT"),
        ("chloramines", "FLOAT"),
        ("sulfate", "FLOAT"),
        ("conductivity", "FLOAT"),
        ("organic_carbon", "FLOAT"),
        ("trihalomethanes", "FLOAT"),
        ("potability", "INTEGER"),
        ("potability_probability", "FLOAT")
    ]
    
    for col_name, col_type in new_columns:
        try:
            print(f"Adding column {col_name}...")
            cursor.execute(f"ALTER TABLE water_quality ADD COLUMN {col_name} {col_type}")
        except sqlite3.OperationalError as e:
            if "duplicate column name" in str(e).lower():
                print(f"Column {col_name} already exists.")
            else:
                print(f"Error adding column {col_name}: {e}")
                
    conn.commit()
    conn.close()
    print("Migration complete.")

if __name__ == "__main__":
    migrate()
