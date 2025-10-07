# Superstore Sales Analysis & Forecasting

## Project Overview
This project analyzes 3 years of daily sales data from a European superstore to uncover seasonal trends and pricing relationships. Using signal processing and statistical modeling, it provides actionable insights for business strategy and inventory planning.

## Dataset
The `sales7.csv` dataset contains 1,096 days of records with:
- `DayNumber`: Sequential day count
- `PriceGrocery`, `PriceNongrocery`: Average prices (€)
- `RevenueGrocery`, `RevenueNongrocery`: Daily revenues (€)

## Analysis & Methods
- **Data Processing**: Calculated total items sold and average prices from revenue data
- **Seasonal Analysis**: Applied Fourier series approximation (8-term) to identify annual sales patterns
- **Price-Quantity Relationship**: Performed linear regression to analyze correlation between prices and sales volume
- **Peak Identification**: Determined days with highest revenue and prices

## Key Findings
- **Seasonal Pattern**: Clear annual cycle with December peaks (holiday season) and February dips
- **Price-Quantity Correlation**: Unexpected positive relationship suggesting premium product dominance
- **Business Insights**: Peak revenue occurs on day 190 (July 9), peak prices on day 187 (July 6)

## Technologies Used
- Python, Pandas, NumPy
- Scikit-learn (Linear Regression)
- SciPy (FFT for Fourier Analysis)
- Matplotlib (Visualization)

## Files
- `24095576.py`: Main analysis script
- `sales7.csv`: Dataset
- `figure1.png`: Monthly averages with Fourier approximation
- `figure2.png`: Price vs items sold with regression line
