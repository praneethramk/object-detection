import numpy as np
import glob
import cv2 
from img_proceesing import rotate_image, pool2d
import random 
from sklearn.cluster import KMeans 
from tqdm import tqdm

kmeans = KMeans(n_clusters=2, random_state=42)
img_paths = glob.glob("/home/adarsh_r/BTP_yolo/images/raw/*.jpg")

root_path = "/home/adarsh_r/BTP_yolo/syn_images/"

for path in img_paths: 
    for i in tqdm(range(5), desc='populating'): 
        angle = random.randint(1, 91)
        img = cv2.imread(path)
        rotated_img = rotate_image(img, angle=angle) 
        flat_img = rotated_img.reshape(-1, 1)
        kmeans.fit(flat_img) 
        labels = kmeans.labels_.reshape(img.shape) 
        print(labels.shape)
        break
        # seg_img = (labels * 255).astype(np.uint8)
        # cv2.imwrite(root_path + str(i) + '_' + str(angle) + '.jpg', seg_img) 

print("images populated sucessfully!")



# use edge detection filters: Sobel, Hough transformtion
# try to use multichannel YOLO model
# Yolo with 3 channels 1. gray image. 2. clustered image 3. preprocessed image with edge detection.
# sam 