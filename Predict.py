import joblib
import pandas as pd

model = joblib.load("Placement_model.joblib")
print("model loaded successfully ...!!!")

print("="*50)
print("placement predicting model by ZYTRON")
print("="*50)
print("enter your required details ")
CGPA = float(input("\nenter your CGPA : "))
projects = int(input("\nenter your no of projects :"))
internships = int(input("\nhow many internships have you finished :"))
coding_skills = int(input("\nhow much coding skills you have :"))
aptitude = int(input("\nenter your aptitude score :"))
communication = int(input("\nenter your communication score :"))
certification = int(input("\nhow many certifications have you done :"))
github = int(input("\nhow many github reposts you have :"))
attendence = int(input("\nenter your attendence percentage :"))
leadership = int(input("\nenter your leadership score out of 10 :"))

data = [[CGPA,projects,internships,coding_skills,aptitude,communication,certification,github,attendence,leadership]]
df = pd.DataFrame(data)

prediction = model.predict(df)

if prediction ==[1]:
    print("you will be likely get selected .. all the very best ...!!!!!")
else:
    print("you wont likely get selected improve yourself and try again ...")
    