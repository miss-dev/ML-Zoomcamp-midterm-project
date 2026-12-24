import requests

url = 'http://localhost:9696/predict'

student = {
    'hours_studied': 5,
    'previous_scores': 85,
    'extracurricular_activities': 'Yes',
    'sleep_hours': 7,
    'sample_question_papers_practiced': 2
}

response = requests.post(url, json=student).json()
print(response)
