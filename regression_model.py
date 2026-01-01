import pandas as pd
import sklearn.model_selection as train_test_split
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm

# Importing the dataset
data = pd.read_csv('C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task1/D600 Task 1 Dataset 1 Housing Information.csv')

# Defining the independent and dependent variables
dependent_variable = 'Price'
independent_variables = [
    'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace',
    'CrimeRate', 'SchoolRating', 'DistanceToCityCenter', 'RenovationQuality',
    'LocalAmenities', 'TransportAccess', 'Fireplace', 'Garage'
]

# Subset the data to include only the relevant columns
data = data[independent_variables + [dependent_variable]]

# Split the dataset into 70% training  and 30% testing
train, test = train_test_split.train_test_split(data, test_size=0.3, random_state=42)

# Save the training and testing datasets to CSV files
train.to_csv('C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task1/train.csv', index=False)
test.to_csv('C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task1/test.csv', index=False)

# Dropping missing values in the training set
train.dropna(inplace=True)

# Separate predictors and target variable in the training set
X_train = train[independent_variables]
y_train = train[dependent_variable]

# Ensuring y is numeric
y_train = pd.to_numeric(y_train, errors='coerce')

# Encoding categorical variables in the training set
X_train = pd.get_dummies(X_train, drop_first=True)
X_train = X_train.apply(pd.to_numeric, errors='coerce')

# Dropping missing values in the training set after encoding
X_train.dropna(inplace=True)
y_train = y_train.loc[X_train.index]  # Align y with X after dropping rows

# Feature selection using Recursive Feature Elimination (RFE)
estimator = LinearRegression()
selector = RFE(estimator, n_features_to_select=5, step=1)
selector = selector.fit(X_train, y_train)

# Using selected features
selected_columns = X_train.columns[selector.support_]
X_train_selected = X_train[selected_columns].astype('float64')
y_train = y_train.astype('float64')

# Adding constant for intercept
X_selected_with_const = sm.add_constant(X_train_selected)

# Fit the model using statsmodels
model = sm.OLS(y_train, X_selected_with_const).fit()

# Predicting on the test set
y_train_pred = model.predict(X_selected_with_const)

# Calculate Mean Squared Error (MSE) on the training set
mse_train = mean_squared_error(y_train, y_train_pred)

print("\n" * 2)
print(f'Mean Squared Error on training set: {mse_train:.3f}')

# Print the summary of the model
print("\n" * 2)
print(model.summary())

# Predicting on the test set
X_test = test[independent_variables]
y_test = test[dependent_variable]

# Encoding categorical variables in the test set
X_test = pd.get_dummies(X_test, drop_first=True)
X_test = X_test.apply(pd.to_numeric, errors='coerce')

# Aligning test set with training set
missing_cols = set(X_train.columns) - set(X_test.columns)
for col in missing_cols:
    X_test[col] = 0
X_test = X_test[X_train.columns]

# Select the same features as in the training set
X_test_selected = X_test[selected_columns].astype('float64')

# Adding constant for intercept
X_test_selected_with_const = sm.add_constant(X_test_selected)

# Predicting on the test set
y_test_pred = model.predict(X_test_selected_with_const)

# Calculate Mean Squared Error (MSE) on the test set
mse_test = mean_squared_error(y_test, y_test_pred)

print("\n" * 2)
print(f'Mean Squared Error on test set: {mse_test:.3f}')