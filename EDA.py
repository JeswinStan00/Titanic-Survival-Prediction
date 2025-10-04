import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv('C:/Users/HP/Desktop/Titanic-Survival-Prediction/Titanic-Dataset.csv')
df


df.info()

df.isnull().sum()

df.describe()

df.nunique()

plt.figure(figsize=(10,10))
sns.countplot(x='Age',data=df)

plt.figure(figsize=(10,10))
sns.heatmap(df.drop(['PassengerId', 'Name', 'Sex', 'Ticket', 'Cabin', 'Embarked'],axis=1).corr(),annot=True)
plt.show()

plt.figure(figsize=(10,10))
sns.pairplot(df.drop(['PassengerId', 'Name', 'Sex', 'Ticket', 'Cabin', 'Embarked'],axis=1))
plt.show()

df['Age'] = df['Age'].fillna(df['Age'].mean())
df = pd.get_dummies(df, columns=['Sex'], drop_first=True) 


x=df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin', 'Embarked', 'Survived'],axis=1)
y=df['Survived']


df['Cabin']=df['Cabin'].replace('NaN','')
df['Cabin']=df['Cabin'].fillna('')
df

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Now split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Create and train model
model = LogisticRegression()
model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

# Plot results
plt.scatter(x_test['Age'], y_test, color='red', label='Actual')
plt.scatter(x_test['Age'], y_pred, color='blue', label='Predicted')
plt.xlabel('Age')
plt.ylabel('Survived')
plt.title('Actual vs. Predicted Survived based on Age')
plt.legend()
plt.show()
