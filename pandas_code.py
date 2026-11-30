import os
import numpy as np
import pandas as pd

print("=== 1. DataFrame Initialization ===")
records = [
    {'ID': 101, 'Name': 'Alice', 'Department': 'HR', 'Salary': 50000, 'Age': 25},
    {'ID': 102, 'Name': 'Bob', 'Department': 'IT', 'Salary': 70000, 'Age': np.nan},
    {'ID': 103, 'Name': 'Charlie', 'Department': 'IT', 'Salary': np.nan, 'Age': 30},
    {'ID': 104, 'Name': 'David', 'Department': 'Finance', 'Salary': 65000, 'Age': 35},
    {'ID': 105, 'Name': 'Eva', 'Department': 'HR', 'Salary': 52000, 'Age': 28},
    {'ID': 106, 'Name': 'Frank', 'Department': 'Finance', 'Salary': np.nan, 'Age': 40},
]
staff_df = pd.DataFrame.from_records(records)
print("Raw Staff Table:")
print(staff_df)
print("\nSchema Summary:")
staff_df.info()

print("\n=== 2. Missing Data Imputation ===")
print("Null counts by column:")
print(staff_df.isna().sum())

imputed_df = staff_df.fillna({
    'Salary': staff_df['Salary'].mean(),
    'Age': staff_df['Age'].median()
})
print("\nTable after imputation:")
print(imputed_df)

print("\n=== 3. Row Filtering ===")
subset_df = imputed_df.query("Department == 'IT' or Salary > 60000")
print("Filtered Staff (IT or Salary > 60000):")
print(subset_df)

print("\n=== 4. Aggregation via Groupby ===")
dept_summary = (
    imputed_df.groupby('Department', as_index=False)
    .agg(Salary=('Salary', 'mean'), Age=('Age', 'mean'))
)
print("Department Averages (Salary & Age):")
print(dept_summary)

print("\n=== 5. Relational Merge ===")
unit_meta = pd.DataFrame({
    'Department': ['HR', 'IT', 'Finance', 'Marketing'],
    'Location': ['Building A', 'Building B', 'Building C', 'Building D'],
    'Manager': ['Sarah', 'Mike', 'Karen', 'John']
})
combined_df = imputed_df.merge(unit_meta, on='Department', how='inner')
print("Enriched Staff Table:")
print(combined_df)

print("\n=== 6. CSV Serialization ===")
temp_csv = "staff_export.csv"

combined_df.to_csv(temp_csv, index=False)
print(f"Exported records to {temp_csv}")

reloaded_df = pd.read_csv(temp_csv)
print("Reloaded CSV contents:")
print(reloaded_df)

if os.path.isfile(temp_csv):
    os.remove(temp_csv)
    print(f"Removed temporary file {temp_csv}")

print("\nPandas operations completed.")
