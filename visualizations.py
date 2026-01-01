import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

data = pd.read_csv('C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task1/D600 Task 1 Dataset 1 Housing Information.csv')

#Converting binary variables to numeric
data['Garage'] = data['Garage'].map({'Yes': 1, 'No': 0})
data['Fireplace'] = data['Fireplace'].map({'Yes': 1, 'No': 0})

#Define selected variables for analysis
selected_columns = [
    'Price', 'SquareFootage', 'NumBathrooms', 'NumBedrooms', 'BackyardSpace',
    'CrimeRate', 'SchoolRating', 'DistanceToCityCenter', 'RenovationQuality',
    'LocalAmenities', 'TransportAccess', 'Fireplace', 'Garage'
]

#Create output folder for visualizations
output_dir = 'C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task1/Visualizations'
os.makedirs(output_dir, exist_ok=True)

#Univariate visualizations
for col in selected_columns:
    plt.figure(figsize=(10, 6))
    sns.histplot(data[col], bins=30, kde=True)
    plt.title(f'Univariate Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{col}_univariate_distribution.png")
    plt.close()

#Bivariate visualizations
for col in selected_columns:
    if col != 'Price':
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=data, x=col, y='Price')
        plt.title(f'Price vs {col}')
        plt.xlabel(col)
        plt.ylabel('Price')
        plt.tight_layout()
        plt.xlabel('Price')
        plt.savefig(f"{output_dir}/price_vs_{col}.png")
        plt.close()