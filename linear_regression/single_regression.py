import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset: Salary vs Years of Experience
x = np.array([
    1.1, 1.3, 1.5, 2.0, 2.2, 2.9, 3.0, 3.2, 3.2, 3.7,
    3.9, 4.0, 4.0, 4.1, 4.5, 4.9, 5.1, 5.3, 5.9, 6.0,
    6.8, 7.1, 7.9, 8.2, 8.7, 9.0, 9.5, 9.6, 10.3, 10.5
])

y = np.array([
    39343, 46205, 37731, 43525, 39891, 56642, 60150, 54445, 64445, 57189,
    63218, 55794, 56957, 57081, 61111, 67938, 66029, 83088, 81363, 93940,
    91738, 98273, 101302, 113812, 109431, 105582, 116969, 112635, 122391, 121872
])

n = len(x)

# 2. Required Summations
sum_x = np.sum(x)
sum_y = np.sum(y)
sum_x2 = np.sum(x**2)
sum_xy = np.sum(x*y)

# 3. Compute Regression Coefficients
m = (n*sum_xy - sum_x*sum_y) / (n*sum_x2 - sum_x**2) # Slope
c = (sum_y*sum_x2 - sum_x*sum_xy) / (n*sum_x2 - sum_x**2) # Intercept

print("Linear Regression Equation:")
print(f"Salary = {round(m, 2)} * YearsExperience + {round(c, 2)}")

# 4. Model Evaluation (R-Squared)
y_pred = m*x + c
ss_total = np.sum((y - np.mean(y))**2)
ss_residual = np.sum((y - y_pred)**2)
r_squared = 1 - (ss_residual / ss_total)

print("\nModel Performance")
print(f"R^2 Score: {round(r_squared, 4)}")

# 5. Visualization
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='blue', label='Actual Data')
plt.plot(x, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Linear Regression: Salary vs Years of Experience")
plt.legend()
plt.grid(True)
plt.show()