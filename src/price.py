import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import glob
import random
import os
import pandas as pd

# Load the CSV file
df = pd.read_csv('fiyat.csv')
# Print the first few rows of the dataset
print(df.head())
print(df.columns)
print(df.columns.name)
model = YOLO('yolov8n.pt')

image_path = 'dataset/valid/images/20240422_120353.jpg'
image = cv2.imread(image_path)
image=cv2.resize(image,(600,600))

# Load the trained model.
model = YOLO('models/yolov8s/best.pt')

# Predict.
# Perform detection on image
results = model.predict(image)

result = results[0]

# print('result: ', result.names)

fiyat_listesi = []
total_fiyat = 0
# Get indexes of all the rows
for box in result.boxes:
    # Find the coordinate of top left corner of bounding box
    # print(box.xyxy[0].tolist())
    x1 = int(box.xyxy[0].tolist()[0])
    y1 = int(box.xyxy[0].tolist()[1])
    # Find the coordinate of right bottom corner of bounding box
    x2 = int(box.xyxy[0].tolist()[2])
    y2 = int(box.xyxy[0].tolist()[3])

    # Find label name
    class_name = result.names[box.cls[0].item()]

    # Find confidance score of the model
    conf = round(box.conf[0].item(), 2)
    text = class_name + ' ' + str(conf)

    cv2.rectangle(image, (x1,y1), (x2,y2), (255,255,0), 2)
    cv2.putText(image, text, (x1,y1-5), cv2.FONT_HERSHEY_PLAIN, 2,
                (255,255,0), 2)

    fiyat = df.loc[df['name'] == class_name, 'price'].values
    fiyat_listesi.append([class_name, fiyat[0]])
    total_fiyat += fiyat[0]

print(fiyat_listesi)
print(total_fiyat)

cv2.imshow('IMAGE', image)
cv2.waitKey(0)