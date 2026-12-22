# ML Practical Projects
1.HousePricePrediction
# California House Price Prediction

This project implements a complete end-to-end Machine Learning workflow to predict house prices in California using a **Linear Regression** model. Below is an overview of the steps implemented in the notebook:

## Project Workflow & Steps Completed

### 1. Environment Setup & Library Imports
- Installed necessary scientific computing and visualization libraries: `numpy`, `pandas`, `seaborn`, and `matplotlib`.
- Imported key dependencies for data handling, plotting, processing, and evaluating model metrics.

### 2. Dataset Loading
- Loaded the classic **California Housing Dataset** from `sklearn.datasets` using `fetch_california_housing()`.
- Inspected the dataset structure, metadata, features (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`), and target value (`MedHouseVal`).

### 3. Data Wrangling & Preparation
- Structured the raw array data into a `pandas.DataFrame`.
- Added the target vector as the `Price` column in the dataframe.
- Verified data integrity by conducting a null value check (`dataset.isnull().sum()`), confirming a clean dataset with **0 missing values**.
- Produced descriptive statistical summaries (`dataset.describe()`).

### 4. Exploratory Data Analysis (EDA)
- Computed the pairwise correlation matrix (`dataset.corr()`) to identify critical relationships:
  - Identified strong positive correlation between `AveBedrms` and `AveRooms` (~0.85).
  - Identified strong negative correlation between `Latitude` and `Longitude` (~-0.92).
  - Found that `MedInc` (Median Income) holds the strongest positive correlation with `Price` (~0.69).
- Visualized pairwise distributions across all features utilizing a Seaborn `pairplot`.

### 5. Data Splitting & Feature Normalization
- Split the data into independent features ($X$) and dependent target ($y$).
- Segregated data into training and test sets using `train_test_split` with a 70/30 split ratio.
- Scaled and standardized features using `StandardScaler` to ensure zero-mean and unit-variance. 
  - Handled scaling properly by using `fit_transform` on training data, and only `transform` on testing/new data to avoid data leakage.
- Generated boxplots (`boxplotTrain.jpg` and `boxplotTestData.jpg`) to visualize the distribution of normalized training and testing features.

### 6. Model Training & Diagnostics
- Trained a `Linear Regression` model using Scikit-Learn on the normalized training data.
- Extracted the model parameters:
  - **Coefficients**: $\approx [0.849, 0.122, -0.299, 0.348, -0.0008, -0.041, -0.893, -0.868]$
  - **Intercept**: $\approx 2.069$
- Analyzed prediction residuals ($y_{test} - \hat{y}$) and plotted their distribution using a Kernel Density Estimate (KDE) plot to verify normal distribution assumptions.

### 7. Evaluation Metrics
Evaluated performance on test data using standard metrics:
- **Mean Squared Error (MSE)**: `0.5306`
- **Mean Absolute Error (MAE)**: `0.5272`
- **Root Mean Squared Error (RMSE)**: `0.7284`
- **R-squared ($R^2$)**: `0.5958` (Explains ~59.6% of the variance)
- **Adjusted R-squared**: `0.5952`

### 8. Model Export & Out-of-Sample Inference
- Saved the trained regression model as a serialized file (`model.pkl`) using Python's `pickle` library.
- Demonstrated loading the serialized model and preparing a raw, single out-of-sample data point (`housing.data[0]`) by shaping and scaling it correctly using the pre-fitted `scaler` before successfully passing it to `model.predict()`.

