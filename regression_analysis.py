import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('NYC_Combine_NDVI_LST_Corrected.csv')

# Display dataset information
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Dataset Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst 10 rows:")
print(df.head(10))
print("\nData types:")
print(df.dtypes)
print("\nBasic statistics:")
print(df.describe())

# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# Variable assignment based on requirements
X = df['Value'].values.reshape(-1, 1)  # NDVI values as independent variable
y = df['NYC_LST_Celsuis'].values       # Temperature as dependent variable
weights = df['Count'].values           # Count as weights

print("\n" + "=" * 60)
print("VARIABLE ASSIGNMENT")
print("=" * 60)
print(f"Independent Variable (X): Value (NDVI) - Range: {X.min():.2f} to {X.max():.2f}")
print(f"Dependent Variable (y): NYC_LST_Celsuis - Range: {y.min():.2f} to {y.max():.2f}°C")
print(f"Weights: Count - Range: {weights.min():.2f} to {weights.max():.2f}")
print(f"Classes: NDVI_Class_5 - Unique values: {sorted(df['NDVI_Class_5'].unique())}")

# Create scatter plot before regression
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X, y, s=weights/10, alpha=0.6, c=df['NDVI_Class_5'], 
                     cmap='viridis', edgecolors='black', linewidth=0.5)
plt.xlabel('NDVI Value', fontsize=12)
plt.ylabel('Temperature (°C)', fontsize=12)
plt.title('NDVI vs Temperature (Size represents Count, Color represents Class)', fontsize=14)
plt.colorbar(scatter, label='NDVI Class')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'd:\RealMini\scatter_plot_before_regression.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 60)
print("WEIGHTED LINEAR REGRESSION MODEL")
print("=" * 60)

# Create and fit weighted linear regression model
model = LinearRegression()
model.fit(X, y, sample_weight=weights)

# Make predictions
y_pred = model.predict(X)

# Calculate metrics
r2 = r2_score(y, y_pred, sample_weight=weights)
mse = mean_squared_error(y, y_pred, sample_weight=weights)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y, y_pred, sample_weight=weights)

print(f"Regression Equation: y = {model.coef_[0]:.4f} * x + {model.intercept_:.4f}")
print(f"Coefficient (slope): {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"R² Score: {r2:.4f}")
print(f"Mean Squared Error: {mse:.4f}")
print(f"Root Mean Squared Error: {rmse:.4f}")
print(f"Mean Absolute Error: {mae:.4f}")

# Create regression plot
plt.figure(figsize=(12, 8))
plt.scatter(X, y, s=weights/10, alpha=0.6, c=df['NDVI_Class_5'], 
           cmap='viridis', edgecolors='black', linewidth=0.5, label='Data Points')
plt.plot(X, y_pred, 'r-', linewidth=2, label=f'Regression Line (R² = {r2:.3f})')
plt.xlabel('NDVI Value', fontsize=12)
plt.ylabel('Temperature (°C)', fontsize=12)
plt.title('Weighted Linear Regression: NDVI vs Temperature', fontsize=14)
plt.colorbar(label='NDVI Class')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'd:\RealMini\regression_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# Analysis by class
print("\n" + "=" * 60)
print("ANALYSIS BY NDVI CLASS")
print("=" * 60)
class_stats = df.groupby('NDVI_Class_5').agg({
    'Value': ['mean', 'std', 'count'],
    'NYC_LST_Celsuis': ['mean', 'std'],
    'Count': ['sum', 'mean']
}).round(4)
print(class_stats)

# Create box plot by class
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='NDVI_Class_5', y='NYC_LST_Celsuis')
plt.xlabel('NDVI Class', fontsize=12)
plt.ylabel('Temperature (°C)', fontsize=12)
plt.title('Temperature Distribution by NDVI Class', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'd:\RealMini\boxplot_by_class.png', dpi=300, bbox_inches='tight')
plt.show()

# Residual analysis
residuals = y - y_pred
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_pred, residuals, alpha=0.6, s=weights/10)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Temperature (°C)')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted Values')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Distribution of Residuals')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'd:\RealMini\residual_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Save results to CSV
results_df = df.copy()
results_df['Predicted_Temperature'] = y_pred
results_df['Residuals'] = residuals
results_df.to_csv(r'd:\RealMini\regression_results.csv', index=False)

# Save model summary
summary_data = {
    'Metric': ['R² Score', 'Mean Squared Error', 'Root Mean Squared Error', 'Mean Absolute Error', 'Coefficient', 'Intercept'],
    'Value': [r2, mse, rmse, mae, model.coef_[0], model.intercept_]
}
summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(r'd:\RealMini\model_summary.csv', index=False)

print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)
print("✓ scatter_plot_before_regression.png")
print("✓ regression_plot.png") 
print("✓ boxplot_by_class.png")
print("✓ residual_analysis.png")
print("✓ regression_results.csv")
print("✓ model_summary.csv")
print("\nAnalysis complete! All files saved in the same folder.")
