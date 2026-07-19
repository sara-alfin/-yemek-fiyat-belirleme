import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
import glob
import random
import os
import pandas as pd

# Load the CSV file
df = pd.read_csv('fiyat.csv')
# Print the first few rows of the dataset
# print(df.head())


# Download model
model = YOLO('models/yolov8s/best.pt')

img = cv2.imread('dataset/train/images/20240422_120347.jpg')
img = cv2.resize(img, (600, 600))

# Perform detection on image
results = model.predict(img)

result = results[0]

# print('result: ', result.names)

# Define the width of the white section (e.g., 100 pixels)
white_section_width = 500

# Get the dimensions of the original image
height, width, channels = img.shape

# Create a white section (a numpy array of ones multiplied by 255 for white)
white_section = np.ones((height, white_section_width, channels), dtype=np.uint8) * 255


fiyat_listesi = []
total_fiyat = 0
# Get indexes of all the rows
for box_ind, box in enumerate(result.boxes):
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

    cv2.rectangle(img, (x1,y1), (x2,y2), (255,255,0), 2)
    cv2.putText(img, text, (x1,y1-5), cv2.FONT_HERSHEY_PLAIN, 2,
                (255,255,0), 2)

    fiyat = df.loc[df['name'] == class_name, 'price'].values
    fiyat_listesi.append([class_name, fiyat[0]])
    fiyat_text = class_name + ' ' + str(fiyat[0])
    total_fiyat += fiyat[0]

    cv2.putText(white_section, class_name, (25, (box_ind+1)*25), cv2.FONT_HERSHEY_PLAIN, 2,
                (255,0,0), 2)
    cv2.putText(white_section, str(fiyat[0]), (400, (box_ind+1)*25), cv2.FONT_HERSHEY_PLAIN, 2,
                (255,0,0), 2)


print(fiyat_listesi)
print(total_fiyat)
total_text = 'Total' + ' ' + str(total_fiyat)

cv2.putText(white_section, 'Total', (25, (len(result.boxes)+2) * 25), cv2.FONT_HERSHEY_PLAIN, 2,
            (0, 0, 255), 2)
cv2.putText(white_section, str(total_fiyat), (400, (len(result.boxes)+2) * 25), cv2.FONT_HERSHEY_PLAIN, 2,
            (0, 0, 255), 2)

# Concatenate the original image with the white section horizontally
new_image = np.hstack((img, white_section))

cv2.imshow('IMAGE', new_image)
cv2.waitKey(0)