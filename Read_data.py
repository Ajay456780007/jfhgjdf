import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import cv2
from Feature_Extraction.Deep_Structural_pattern import Deep_Structural_Pattern
from Feature_Extraction.Hybrid_deep_pixel_flowmap import hybrid_deep_pixel_flowmap
from Feature_Extraction.deep_edge_based_text_pattern import deep_edge_based_text_pattern


def Preprocessing(DB, save=True):
    if DB == "CKPLUS":
        # This line indicates that the preprocessing is started for CKPLUS dataset.
        print("Preprocessing Starts for CKPLUS dataset ...........👍🏽")

        # Initializes folder paths for CKPLUS dataset.
        folder_path1 = "Dataset/CKPLUS/ck/CK+48/anger/"
        folder_path2 = "Dataset/CKPLUS/ck/CK+48/contempt/"
        folder_path3 = "Dataset/CKPLUS/ck/CK+48/disgust/"
        folder_path4 = "Dataset/CKPLUS/ck/CK+48/fear/"
        folder_path5 = "Dataset/CKPLUS/ck/CK+48/happy/"
        folder_path6 = "Dataset/CKPLUS/ck/CK+48/sadness/"
        folder_path7 = "Dataset/CKPLUS/ck/CK+48/surprise/"

        # Reads the image names in the folders
        image_names1 = [f for f in os.listdir(folder_path1)]
        image_names2 = [f for f in os.listdir(folder_path2)]
        image_names3 = [f for f in os.listdir(folder_path3)]
        image_names4 = [f for f in os.listdir(folder_path4)]
        image_names5 = [f for f in os.listdir(folder_path5)]
        image_names6 = [f for f in os.listdir(folder_path6)]
        image_names7 = [f for f in os.listdir(folder_path7)]

        # Initializes empty lists to store the data and labels
        data1, data2, data3, data4, data5, data6, data7 = [], [], [], [], [], [], []
        labels1, labels2, labels3, labels4, labels5, labels6, labels7 = [], [], [], [], [], [], []

        # Loops over the
        for i in image_names1:
            img_path= os.path.join(folder_path1, i)
            img = cv2.imread(img_path)

