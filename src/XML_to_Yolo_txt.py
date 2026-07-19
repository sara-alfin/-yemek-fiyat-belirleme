import pathlib
import xml.etree.ElementTree as ET
import csv
import os
import glob

# Load the label map file
label_map = {}
with open('label_map.pbtxt', 'r') as f:
    for line in f:
        if line.startswith('  id:'):
            class_id = int(line.split(':')[1].strip())
        elif line.startswith('  name:'):
            class_label = line.split(':')[1].strip().replace('"', '')
            label_map[class_label] = class_id

def convert_xml_to_yolo(xml_file, output_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    fname_out = (xml_file[:-4] + '.txt')

    with open(fname_out, "w") as f:

        for obj in root.findall('object'):
            name = obj.find('name').text
            class_id = label_map[name]
            xmlbox = obj.find('bndbox')
            b = (int(xmlbox.find('xmin').text), int(xmlbox.find('xmax').text),
                 int(xmlbox.find('ymin').text), int(xmlbox.find('ymax').text))
            yolo_format = convert_to_yolo_format(b, root.find('size'))
            f.write(str(class_id) + " " + " ".join([("%.6f" % a) for a in yolo_format]) + '\n')
            # f.write(str(class_id) + " " + " ".join([str(a) for a in yolo_format]) + '\n')


def convert_to_yolo_format(bbox, size):
    dw = 1.0 / int(size.find('width').text)
    dh = 1.0 / int(size.find('height').text)
    x = (bbox[0] + bbox[1]) / 2.0 - 1
    y = (bbox[2] + bbox[3]) / 2.0 - 1
    w = bbox[1] - bbox[0]
    h = bbox[3] - bbox[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def save_to_file(class_id, yolo_format, output_dir):
    with open(os.path.join(output_dir, f"{class_id}.txt"), 'w') as f:
        f.write(" ".join([str(a) for a in yolo_format]) + '\n')

if __name__ == "__main__":
    train_label_paths = 'dataset/train/labels/'
    val_labl_paths= 'dataset/valid/labels/'

    for folder_path in [train_label_paths, val_labl_paths]:
        for xml_file in glob.glob(folder_path + '/*.xml'):
            convert_xml_to_yolo(xml_file, folder_path)
