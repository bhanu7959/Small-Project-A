import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft
from sklearn.linear_model import LinearRegression

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Read data
data = pd.read_csv('sales7.csv')

# Add date columns assuming DayNumber 0 is Jan 1, 2021
start_date = pd.to_datetime('2021-01-01')
data['Date'] = start_date + pd.to_timedelta(data['DayNumber'], 'D')
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['DayOfYear'] = data['Date'].dt.dayofyear

# Calculate total items sold each day
data['ItemsSold'] = data['RevenueGrocery']/data['PriceGrocery'] + data['RevenueNongrocery']/data['PriceNongrocery']
data['AvgPrice'] = (data['PriceGrocery'] + data['PriceNongrocery'])/2

# Figure 1: Monthly average items sold and Fourier approximation
plt.figure(figsize=(12, 6))

# Monthly averages
monthly_avg = data.groupby('Month')['ItemsSold'].mean()
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
plt.bar(months, monthly_avg, alpha=0.7, label='Monthly Average')

# Fourier approximation for first year (2022)
year_data = data[data['Year'] == 2022]
N = len(year_data)
y = year_data['ItemsSold'].values

# Compute FFT
fft_result = fft(y)
frequencies = np.fft.fftfreq(N)

# Keep only first 8 terms (plus DC component)
num_terms = 8
fft_result[num_terms+1:-num_terms] = 0

# Inverse FFT to get approximation
approx = np.fft.ifft(fft_result)

plt.plot(year_data['DayOfYear'], approx.real, 'r-', label='Fourier Approximation (8 terms)')
plt.title('Monthly Average Daily Items Sold and Fourier Approximation')
plt.xlabel('Month/Day of Year')
plt.ylabel('Average Daily Items Sold')
plt.legend()
plt.grid(True)
plt.savefig('figure1.png')
plt.show()
plt.close()

# Figure 2: Price vs Items Sold with linear regression
plt.figure(figsize=(10, 6))

# Scatter plot
plt.scatter(data['AvgPrice'], data['ItemsSold'], alpha=0.5, label='Daily Data')

# Linear regression
X = data[['AvgPrice']]
y = data['ItemsSold']
model = LinearRegression().fit(X, y)
x_vals = np.linspace(data['AvgPrice'].min(), data['AvgPrice'].max(), 100)
y_vals = model.predict(x_vals.reshape(-1, 1))
plt.plot(x_vals, y_vals, 'r-', label=f'Linear Fit: y = {model.coef_[0]:.2f}x + {model.intercept_:.2f}')

# Calculate X and Y (last digit 6)
# X: Day of typical year with highest revenue
daily_revenue = data.groupby('DayOfYear')[['RevenueGrocery', 'RevenueNongrocery']].sum().sum(axis=1)
X = daily_revenue.idxmax()

# Y: Day of typical year with highest average prices
daily_prices = data.groupby('DayOfYear')['AvgPrice'].mean()
Y = daily_prices.idxmax()

plt.text(0.05, 0.95, f'X (Peak Revenue Day): {X}\nY (Peak Price Day): {Y}', 
         transform=plt.gca().transAxes, verticalalignment='top')

plt.title('Price vs Items Sold with Linear Regression')
plt.xlabel('Average Daily Price')
plt.ylabel('Total Items Sold')
plt.legend()
plt.grid(True)
plt.savefig('figure2.png')
plt.show()
plt.close()

print(f"X (Peak Revenue Day): {X}")
print(f"Y (Peak Price Day): {Y}")
