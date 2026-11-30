import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(seed=42)
record_count = 200

sq_ft = np.clip(rng.normal(loc=1500, scale=400, size=record_count), 500, 4000)
rooms = rng.integers(low=1, high=6, size=record_count)
property_age = rng.integers(low=0, high=50, size=record_count)
city_distance = rng.uniform(low=1.0, high=30.0, size=record_count)

noise = rng.normal(loc=0, scale=15000, size=record_count)
valuation = 50000 + (150 * sq_ft) + (10000 * rooms) - (1200 * property_age) - (2000 * city_distance) + noise

housing_data = pd.DataFrame.from_dict({
    'SqFt': sq_ft,
    'Rooms': rooms,
    'PropertyAge': property_age,
    'CityDistance': city_distance,
    'Valuation': valuation
})

print("=== Housing Data Preview ===")
print(housing_data.head())
print("\nSchema Overview:")
housing_data.info()

predictors = housing_data.drop(columns=['Valuation'])
target = housing_data['Valuation']

train_x, test_x, train_y, test_y = train_test_split(
    predictors, target, test_size=0.2, random_state=42
)

regressor = LinearRegression()
regressor.fit(train_x, train_y)

predictions = regressor.predict(test_x)

abs_error = mean_absolute_error(test_y, predictions)
root_sq_error = np.sqrt(mean_squared_error(test_y, predictions))
r_squared = r2_score(test_y, predictions)

print("\n=== Learned Weights ===")
weights = dict(zip(predictors.columns, regressor.coef_))
for col, weight in weights.items():
    print(f"{col} -> {weight:.2f}")
print(f"Base Intercept -> {regressor.intercept_:.2f}")

print("\n=== Performance Results ===")
print(f"MAE: ${abs_error:,.2f}")
print(f"RMSE: ${root_sq_error:,.2f}")
print(f"R2 Score: {r_squared:.4f}")

print("\nProperty valuation pipeline finished.")
