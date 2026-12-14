# Step 1: Import SQLite library
import sqlite3


# Step 2: Connect to the database
connection = sqlite3.connect("data/solar_forecaster.db")

print("Database connected successfully!")


# Step 3: Create cursor
cursor = connection.cursor()


# Step 4: Find all tables
cursor.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type='table';
""")


# Step 5: Retrieve table names
tables = cursor.fetchall()


# Step 6: Display table names
print("\nTables available in database:")

for table in tables:
    print(table[0])


# Step 7: Close connection
connection.close()

print("\nDatabase connection closed!")