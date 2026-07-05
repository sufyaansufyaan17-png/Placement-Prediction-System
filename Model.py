import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import joblib

df = pd.read_excel("Student_Data.xlsx")

#first things to check in the dataset 

pd.set_option("display.max_columns",None)
#print(df.head(10))

#print(df.shape)

#print(df.dtypes)
print(df.columns)

#checking for missing values
#print(df.isnull().sum())

#separating features between x and y 
x = df.drop(["Placement_Status"],axis = 1)
y = df["Placement_Status"]
print("\nthe features of x :")
print(x)
print("\nthe features of y :")
print(y)

x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=0.2,random_state=42)



pipeline = Pipeline([
    ("scaler",StandardScaler()),
    ("model",SVC())
    ])

params = {
    "model__kernel":["linear","poly","rbf"],
    "model__C":[1,0.1,10]
    }
random = RandomizedSearchCV(estimator=pipeline,param_distributions=params,n_iter=5,cv =5,random_state=42)

random.fit(x_train,y_train)
#print(random.best_params_)
print("\nscore of the model in training dataset :")
print(random.best_score_*100,"%")


prediction = random.predict(x_test)
accuracy = accuracy_score(y_test,prediction)
cm = confusion_matrix(y_test,prediction)
print("\naccuracy score of the model in test dataset  :")
print(accuracy*100,"%")

#calssification report 
print(classification_report(y_test,prediction))
print("\nthe confusion matrix as follows :")
print(cm)

joblib.dump(random,"Placement_model.joblib")
print("the model is saved successfully ")

