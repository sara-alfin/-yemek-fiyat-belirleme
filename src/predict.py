from ultralytics import YOLO
import matplotlib.pyplot as plt
import glob
import random
import os

model = YOLO('yolov8n.pt')

# Training.
# Load the trained model.
model = YOLO('models/yolov8s/best.pt')

# Predict.
results = model.predict(
    source='dataset/valid/images',
    conf=0.5,  # confidence threshold
    iou=0.5,  # IoU threshold
    save=True,  # save the output images
    save_dir='output'  # directory to save the output images
)

# Plot and visualize images in a 2x2 grid.
def visualize(result_dir, num_samples=4):
    """
    Function accepts a list of images and plots
    them in a 2x2 grid.
    """
    plt.figure(figsize=(20, 12))
    image_names = glob.glob(os.path.join(result_dir, '*.jpg'))
    random.shuffle(image_names)
    for i, image_name in enumerate(image_names):
        image = plt.imread(image_name)
        plt.subplot(2, 2, i+1)
        plt.imshow(image)
        plt.axis('off')
        if i == num_samples-1:
            break
    plt.tight_layout()
    plt.show()

visualize('dataset/train/labels/')