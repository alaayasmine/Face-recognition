
import cv2 #OpenCv: pour la webcam et traitement d'image
import numpy as np #Numpy : calculs numeriques (distance entre visages)
import face_recognition #Face_recognition: detecter et encoder les visages
import os #Os: acceder aux fichier et dossiers
from datetime import datetime #Datetime: enregistrer real time

#Image folder contient le nom du dossier ou sont stocker les images
image_folder = 'ImagesAttendance' 
known_images = [] 
known_names = [] 
myList = os.listdir(image_folder) 

#Loading known images
for filename in myList:
	image = cv2.imread(f'{image_folder}/{filename}') 
	known_images.append(image) 
	name = os.path.splitext(filename)[0] 
	known_names.append(name) 

#Encoding known faces
def findEncodings(known_images): 
	encodeList = [] 
	for image in known_images: 
		image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
		encodings = face_recognition.face_encodings(image_rgb)
		if encodings: 
			encode = face_recognition.face_encodings(image_rgb)[0] 
			encodeList.append(encode)

	return encodeList

#Encoding known faces
def markAttendance(name):
    with open('Attendance.csv', 'a+') as f: 
        f.seek(0)  
        myDataList = f.readlines()  
        nameList = [line.split(',')[0] for line in myDataList]  
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%Y-%m-%d %H:%M:%S')
            f.write(f'{name}, {dtString}\n')
	
#encodage des visages connus
encodeListKnown = findEncodings(known_images)

#demarrer webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
	print("Impossible to open Webcam")
	exit()

while True:
	success, img = cap.read()
	if not success or img is None:
		print("Image non-captured")
		break 
	
	imgS = cv2.resize(img, (0, 0), fx= 0.25, fy=0.25)
	imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

	faceCurFrame = face_recognition.face_locations(imgS)
	encodesCurFrame = face_recognition.face_encodings(imgS, faceCurFrame)

	for encodeFace, faceLoc in zip(encodesCurFrame, faceCurFrame):
		matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
		faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
		matchIndex = np.argmin(faceDis)

		if matches[matchIndex]:
			name = known_names[matchIndex].upper()
			y1, x2, y2, x1 = faceLoc
			y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4
			cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
			cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
			cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
			markAttendance(name)
	cv2.imshow('Webcam', img)
	if cv2.waitKey(1) & 0xFF == ord('q'):
		break

cap.release()
cv2.destroyAllWindows()

	
		