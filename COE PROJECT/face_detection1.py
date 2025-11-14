import cv2 as cv
import numpy as np
import os

players = ["ronaldo", "messi", "neymar"]
dir = r"C:\Users\jeyak\Downloads\photos"

haar_frontal = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")
haar_profile = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_profileface.xml")

labels = []
features = []

def create_train():
    for player in players:
        path = os.path.join(dir, player)
        label = players.index(player)
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            img_array = cv.imread(img_path)
            if img_array is None:
                continue
            gray = cv.cvtColor(img_array, cv.COLOR_BGR2GRAY)
            
            faces = haar_frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

            if len(faces) == 0:
                faces = haar_profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
            
            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                features.append(roi)
                labels.append(label)

create_train()
features = np.array(features, dtype="object")
labels = np.array(labels)

print("Number of faces detected:", len(features))
print("Number of labels collected:", len(labels))

face_reco = cv.face.LBPHFaceRecognizer_create()
face_reco.train(features, labels)
face_reco.save("face_trained.yml")
np.save("features.npy", features)
np.save("labels.npy", labels)

print("Training completed successfully!")





            
            
    

