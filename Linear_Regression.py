'''
Assignment on Linear Regression: 
The following table shows the results of a recently conducted study on 
the correlation of the number of hours spent driving with the risk of 
developing acute backache. Find the equation of the best fit line for this 
data. 
'''
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 1. Define the data
x = np.array([10, 9, 2, 15, 10, 16, 11, 16]).reshape(-1, 1) # Reshaping required for scikit-learn
y = np.array([95, 80, 10, 50, 45, 98, 38, 93])

# 2. Create the linear regression model
model = LinearRegression()
model.fit(x, y)

# 3. Get the slope (m) and intercept (c)
slope = model.coef_[0]
intercept = model.intercept_

print(f"Equation of the best fit line: y = {slope:.3f}x + {intercept:.3f}")

# 4. Predict values for the regression line
y_pred = model.predict(x)

# 5. Plot the data points and the line of best fit
plt.scatter(x, y, color='blue', label='Actual Data (Risk Scores)')
plt.plot(x, y_pred, color='red', label='Line of Best Fit')
plt.title('Driving Hours vs. Backache Risk')
plt.xlabel('Number of hours spent driving (x)')
plt.ylabel('Risk score (y)')
plt.legend()
plt.grid(True)
plt.show()


