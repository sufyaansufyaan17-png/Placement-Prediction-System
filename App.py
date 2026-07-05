from flask import Flask , render_template , request
import pandas as pd
import joblib 

model = joblib.load("Placement_Model.joblib")

app = Flask(__name__)

@app.route("/", methods =["GET","POST"])

def home():
    result = None
    if request.method=="POST":
        CGPA = float(request.form["CGPA"])
        projects = int(request.form["projects"])
        internships = int(request.form["internships"])
        coding_skills = int(request.form["coding_skills"])
        aptitude = int(request.form["aptitude"])
        communication = int(request.form["communication"])
        certification = int(request.form["certification"])
        github = int(request.form["github"])
        attendence = int(request.form["attendence"])
        leadership = int(request.form["leadership"])
        data = [[CGPA,projects,internships,coding_skills,aptitude,communication,certification,github,attendence,leadership]]
        df = pd.DataFrame(data, columns=[
            "CGPA",
            "Projects",
            "Internships",
            "CodingSkills",
            "Aptitude",
            "CommunicationSkills",
            "Certifications",
            "GithubProjects",
            "Attendance",
            "LeadershipSkills"
            ])
        prediction = model.predict(df)

        if prediction[0] == 1:
            result = "Placement Chances : HIGH ✅"
        else:
            result = "Placement Chances : LOW ❌"
    return render_template("index.html",result=result)

        
    
app.run(debug = True,use_reloader= False)


    

