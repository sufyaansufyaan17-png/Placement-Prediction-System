from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("Placement_model.joblib")


class StudentInput(BaseModel):
    CGPA: float
    projects: int
    internships: int
    coding_skills: int
    aptitude: int
    communication: int
    certification: int
    github: int
    attendence: int
    leadership: int


@app.get("/")
def home():
    return {"message": "Placement Prediction API is Running Successfully!"}


@app.post("/predict")
def predict(data: StudentInput):

    input_data = [[
        data.CGPA,
        data.projects,
        data.internships,
        data.coding_skills,
        data.aptitude,
        data.communication,
        data.certification,
        data.github,
        data.attendence,
        data.leadership
    ]]

    input_df = pd.DataFrame(input_data, columns=model.feature_names_in_)

    prediction = model.predict(input_df)

    if prediction[0] == 1:
        result = "Placed"
        message = "Congratulations! The student has a high chance of placement."
    else:
        result = "Not Placed"
        message = "The student should improve skills before placement."

    return {
        "prediction": result,
        "message": message
        }