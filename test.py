#Step 1: Import Required Libraries

import numpy as np  # Numerical computing with arrays and mathematical functions.
import pandas as pd  # Data manipulation and analysis with tabular data.
import matplotlib.pyplot as plt  # Creating charts and other visualizations.
import seaborn as sns  # Statistical data visualization built on Matplotlib.

import string  # String manipulation and operations.
import nltk  # Natural Language Toolkit for text processing and analysis.
from nltk.corpus import stopwords  # Accessing a list of common stop words for text processing.
from wordcloud import WordCloud # Generating word clouds for visualizing text data.
nltk.download('stopwords')  # Downloading the stopwords dataset from NLTK.


import os # Operating system interfaces for file and directory management.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" # Suppressing TensorFlow logging messages to reduce clutter in the output.
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0" # Disabling oneDNN optimizations in TensorFlow to avoid potential issues with certain operations.

import tensorflow as tf # Deep learning framework for building and training neural networks.
from tensorflow.keras.preprocessing.text import Tokenizer  # Tokenizing text data for deep learning models.
from tensorflow.keras.preprocessing.sequence import pad_sequences  # Padding sequences to ensure uniform input size for models.
import sklearn as sk  # Machine learning library for data analysis and modeling.
from sklearn.model_selection import train_test_split # Splitting data into training and testing sets.
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # Callbacks for controlling training behavior in Keras models.

import warnings 
warnings.filterwarnings('ignore')  # Suppressing warnings to keep the output clean.

#Step 2: Load the Dataset
data = pd.read_csv('Emails.csv')  # Loading the email dataset from a CSV file into a Pandas DataFrame.
# data.info() # Displaying information about the DataFrame, including column names, data types, and non-null counts.
# print(data.head())  # Displaying the first few rows of the DataFrame to get an overview of the data.
# print(data.shape)  # Displaying the shape of the DataFrame, which indicates the number of rows and columns.
sns.countplot(x='label', data=data, palette=['blue', 'orange'])  # Use a different color for each label.
plt.show()  # Displaying the plot.