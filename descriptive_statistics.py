import pandas as pd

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

#Generate deescriptive statistics
descriptive_stats = data[selected_columns].describe().T

#Adding mode, range, and count
descriptive_stats['Mode'] = data[selected_columns].mode().iloc[0]
descriptive_stats['Range'] = descriptive_stats['max'] - descriptive_stats['min']
descriptive_stats['Count'] = data[selected_columns].count()

#Displaying results
print(descriptive_stats)

#Saving results to CSV for screenshots
descriptive_stats.to_csv('C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task1/Descriptive_Statistics.csv')
