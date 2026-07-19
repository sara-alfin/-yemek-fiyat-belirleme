# https://github.com/spmallick/learnopencv/blob/master/Train-YOLOv8-on-Custom-Dataset-A-Complete-Tutorial/yolov8_fine_tuning.ipynb
# https://learnopencv.com/train-yolov8-on-custom-dataset/

import zipfile
import requests
import cv2
import matplotlib.pyplot as plt
import glob
import random
import os

"""
# move images to images directory and xml files to labels dirctory
all_images = []
files_path = 'dataset/train'
image_paths = 'dataset/train/images/'
label_paths = 'dataset/train/labels/'
all_images.extend(glob.glob(files_path + '/*.jpg'))
all_images.extend(glob.glob(files_path + '/*.JPG'))

# Move each file to the destination directory
for file_name in all_images:
    src_path = file_name
    dst_path = os.path.join(image_paths, os.path.basename(file_name))
    print(src_path)
    print(dst_path)
    os.rename(src_path, dst_path)

all_images = []
files_path = 'dataset/valid'
image_paths = 'dataset/valid/images/'
label_paths = 'dataset/valid/labels/'
all_images.extend(glob.glob(files_path + '/*.jpg'))
all_images.extend(glob.glob(files_path + '/*.JPG'))

# Move each file to the destination directory
for file_name in all_images:
    src_path = file_name
    dst_path = os.path.join(image_paths, os.path.basename(file_name))
    print(src_path)
    print(dst_path)
    os.rename(src_path, dst_path)
"""

# Function to convert bounding boxes in YOLO format to xmin, ymin, xmax, ymax.
def yolo2bbox(bboxes):
    xmin, ymin = bboxes[0]-bboxes[2]/2, bboxes[1]-bboxes[3]/2
    xmax, ymax = bboxes[0]+bboxes[2]/2, bboxes[1]+bboxes[3]/2
    return xmin, ymin, xmax, ymax


def plot_box(image, bboxes, labels):
    # Need the image height and width to denormalize
    # the bounding box coordinates
    h, w, _ = image.shape
    for box_num, box in enumerate(bboxes):
        x1, y1, x2, y2 = yolo2bbox(box)
        # Denormalize the coordinates.
        xmin = int(x1 * w)
        ymin = int(y1 * h)
        xmax = int(x2 * w)
        ymax = int(y2 * h)

        thickness = max(2, int(w / 275))

        cv2.rectangle(
            image,
            (xmin, ymin), (xmax, ymax),
            color=(0, 0, 255),
            thickness=thickness
        )
    return image


# Function to plot images with the bounding boxes.
def plot(image_paths, label_paths, num_samples):
    all_images = []
    all_images.extend(glob.glob(image_paths + '/*.jpg'))
    all_images.extend(glob.glob(image_paths + '/*.JPG'))

    all_images.sort()

    num_images = len(all_images)

    plt.figure(figsize=(15, 12))
    for i in range(num_samples):
        j = random.randint(0, num_images - 1)
        image_name = all_images[j]
        image_name = '.'.join(image_name.split(os.path.sep)[-1].split('.')[:-1])
        image = cv2.imread(all_images[j])
        with open(os.path.join(label_paths, image_name + '.txt'), 'r') as f:
            bboxes = []
            labels = []
            label_lines = f.readlines()
            for label_line in label_lines:
                # label = label_line[0]
                # bbox_string = label_line[2:]
                label, *bbox_string = label_line.split(' ')
                print(label, bbox_string)
                # x_c, y_c, w, h = bbox_string.split(' ')
                x_c, y_c, w, h = bbox_string
                x_c = float(x_c)
                y_c = float(y_c)
                w = float(w)
                h = float(h)
                bboxes.append([x_c, y_c, w, h])
                labels.append(label)
        result_image = plot_box(image, bboxes, labels)
        plt.subplot(2, 2, i + 1)
        plt.imshow(result_image[:, :, ::-1])
        plt.axis('off')
    plt.subplots_adjust(wspace=1)
    plt.tight_layout()
    plt.show()

# Visualize a few training images.
plot(
    image_paths='dataset/train/images/',
    label_paths='dataset/train/labels/',
    num_samples=4,
)
