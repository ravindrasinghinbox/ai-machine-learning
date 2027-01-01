#Step 1: Import Required Libraries

import numpy as np  # Numerical computing with arrays and mathematical functions.
import pandas as pd  # Data manipulation and analysis with tabular data.
import matplotlib.pyplot as plt  # Creating charts and other visualizations.
import seaborn as sns  # Statistical data visualization built on Matplotlib.

import string  # String manipulation and operations.
import nltk  # Natural Language Toolkit for text processing and analysis.
from nltk.corpus import stopwords  # Accessing a list of common stop words for text processing.
from wordcloud import WordCloud # Generating word clouds for visualizing text data.
# try:
#     nltk.data.find("corpora/stopwords")
# except LookupError:
#     if not nltk.download("stopwords", quiet=True):
#         raise RuntimeError("Failed to download the NLTK stopwords corpus.")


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
# sns.countplot(x='label', data=data, palette=['blue', 'orange'])  # Use a different color for each label.
# plt.show()  # Displaying the plot.

#Step 3: Balance the dataset
ham_msg = data[data['label'] == 'ham']  # Filtering the DataFrame to get all rows where the label is 0 (ham emails).
spam_msg = data[data['label'] == 'spam']  # Filtering the DataFrame to get all rows where the label is 1 (spam emails).
# print(ham_msg.shape)  # Displaying the shape of the ham messages DataFrame.
# print(ham_msg.head())  # Displaying the first few rows of the ham messages DataFrame.
# print(spam_msg.shape)  # Displaying the shape of the spam messages DataFrame.
# print(spam_msg.head())  # Displaying the first few rows of the spam messages DataFrame.

ham_balance_data =  ham_msg.sample(n=spam_msg.shape[0], random_state=42)  # Randomly sampling ham messages to match the number of spam messages for balancing.
# print(ham_balance_data.head())  # Displaying the shape of the balanced ham messages DataFrame.

# combined balance data
balanced_data  = pd.concat([ham_balance_data, spam_msg]).reset_index(drop=True)  # Concatenating the balanced ham messages with the original ham messages and resetting the index.
# print(balanced_data .shape)  # Displaying the shape of the final balanced DataFrame.

# visualization of balanced data
# sns.countplot(x='label', data=balanced_data, palette=['orange','skyblue'])  # Creating a count plot to visualize the distribution of labels in the balanced dataset.
# plt.title('Balanced Dataset')  # Adding a title to the plot.
# plt.xticks(ticks=[0,1], labels=['Ham (Not Spam)', 'Spam'])  # Labeling the x-axis of the plot.
# plt.show()  # Displaying the plot.

#Step 4: Clear text data
# nltk.download('punkt_tab')
# nltk.download('wordnet')
# nltk.download('averaged_perceptron_tagger_eng')
# from nltk.tokenize import word_tokenize  # Importing the word_tokenize function for splitting text into individual words.
# from nltk.stem import WordNetLemmatizer  # Importing the WordNetLemmatizer for reducing words to their base form (lemmatization).

# lemmatizer = WordNetLemmatizer()  # Creating an instance of the WordNetLemmatizer.
# text = "The children are running towards a better place."  # Sample text for lemmatization.
# tokens = word_tokenize(text)
# # lemmatized_words = [lemmatizer.lemmatize(word)  for word in tokens]  # Lemmatizing each token in the sample text.
# # print("Original Words", tokens)  # Printing the original tokens before lemmatization.
# # print("Lemmatized Words", lemmatized_words)  # Printing the lemmatized words after processing.
# from nltk import pos_tag  # Importing the pos_tag function for part-of-speech tagging of tokens.
# tagged_tokens = pos_tag(tokens)  # Part-of-speech tagging for the tokens to provide context for lemmatization.
# print("Tagged Tokens", tagged_tokens)  # Printing the tokens along with their part-of-speech tags.

# lemmatized_sentence = []
# for word, tag in tagged_tokens:
#     if word.lower() == 'are' or  word.lower() == 'is' or word.lower() == 'am':
#         lemmatized_sentence.append(word)  # Lemmatize as a verb
#     else:
#         if tag.startswith('NN'):  # If the token is a noun
#             lemmatized_sentence.append(lemmatizer.lemmatize(word, pos='n'))  # Lemmatize as a noun
#         elif tag.startswith('VB'):  # If the token is a verb
#             lemmatized_sentence.append(lemmatizer.lemmatize(word, pos='v'))  # Lemmatize as a verb
#         elif tag.startswith('JJ'):  # If the token is an adjective
#             lemmatized_sentence.append(lemmatizer.lemmatize(word, pos='a'))  # Lemmatize as an adjective
#         else:
#             lemmatized_sentence.append(lemmatizer.lemmatize(word))  # Default lemmatization
# print('Original Sentence:', text)  # Printing the original sentence before lemmatization.
# print('Lemmatized Sentence:', ' '.join(lemmatized_sentence))  # Printing the lemmatized sentence after processing.

balanced_data['text'] = balanced_data['text'].str.replace('Subject','')  # Removing the word 'Subject' from the text column in the balanced dataset.

# print(balanced_data['text'].head())  # Displaying the first few rows of the text column after removing 'Subject'.

# Checking punctuations and removing it.
punctuations_list = string.punctuation  # Getting a list of punctuation characters from the string module.
def remove_punctuations(text):
    temp = str.maketrans('', '', punctuations_list)
    return text.translate(temp)

[]
balanced_data['text'] = balanced_data['text'].apply(remove_punctuations)
# print(punctuations_list)  # Printing the list of punctuation characters.
# print(balanced_data['text'].head())  # Displaying the first few rows of the text column after removing punctuation.

# it explain about maketrans and translate function
# text = "a!b?c"
# table = str.maketrans('d', 'e', 'abc')
# print(table)
# print(text.translate(table))

# Remove stopwords 
def remove_stopwords(text):
    stop_words = stopwords.words('english')  # Getting a list of English stop words from the NLTK corpus.
    words = text.split()  # Splitting the text into individual words.
    filtered_words = [word for word in words if word.lower() not in stop_words]  # Filtering out stop words from the list of words.
    return ' '.join(filtered_words)

balanced_data['text'] = balanced_data['text'].apply(lambda text: remove_stopwords(text))  # Applying the remove_stopwords function to the text column in the balanced dataset.
# print(balanced_data['text'].head())  # Displaying the first few rows of the text column after removing stop words.

#visualization of word cloud
def plot_word_cloud(data, type):
    email_corpus = ' '.join(data['text'])  # Joining all the text data into a single string for word cloud generation.
    wc = WordCloud(width=800, height=400, background_color='black', max_words=10).generate(email_corpus)  # Creating a WordCloud object and generating the word cloud from the email corpus.
    plt.figure(figsize=(24, 7))  # Setting the figure size for the plot.
    plt.imshow(wc, interpolation='bilinear')  # Smooths the image by blending nearby pixels when scaling it.
    plt.title(f'Word Cloud for {type} Emails')  # Adding a title to the plot.
    plt.axis('off')  # Turning off the axis for a cleaner look.
    plt.show()  # Displaying the plot.

# plot_word_cloud(balanced_data[balanced_data['label'] == 'ham'], type='Non-Spam')  # Plotting the word cloud for ham emails.
# plot_word_cloud(balanced_data[balanced_data['label'] == 'spam'], type='Spam')  # Plotting the word cloud for spam emails.
# mydata = pd.DataFrame({'text': ['ok','my','check','check','today','today','today','offer','offer','offer','offer','free','free','free','free','free']})  # Creating a sample DataFrame with text data for testing the word cloud function.

# plot_word_cloud(mydata, type='Non-Spam')  # Plotting the word cloud for the sample data.

#Step 6: Tokenization and Padding

mydata = pd.DataFrame({'text': ['test','test','ok','checked','empty'],'label':['A','B','C','D','E']})  # Creating a sample DataFrame with text data and labels for testing the tokenization and padding process.

train_X, test_X, train_Y, test_Y = train_test_split(mydata['text'],mydata['label'], test_size=0.2, random_state=42)  # Splitting the balanced dataset into training and testing sets with an 80-20 split.

# print(balanced_data['text'].shape)  # Displaying the shape of the balanced data.
# print(train_X.shape)  # Displaying the shape of the training features.
# print(test_X.shape)  # Displaying the shape of the testing features.
# print(train_Y.shape)  # Displaying the shape of the training labels.
# print(test_Y.shape)  # Displaying the shape of the testing labels.

# print(train_X.head())  # Displaying the head() of the training features.
# print(test_X.head())  # Displaying the head() of the testing features.
# print(train_Y.head())  # Displaying the head() of the training labels.
# print(test_Y.head())  # Displaying the shape of the testing labels.

tokenizer = Tokenizer() # Creating an instance of the Tokenizer class from Keras for converting text into sequences of integers.
tokenizer.fit_on_texts(train_X) # Builds a word-to-integer vocabulary from the training texts for later sequence conversion.

train_sequences = tokenizer.texts_to_sequences(train_X)  # Converting the training text data into sequences of integers based on the fitted tokenizer.
test_sequences = tokenizer.texts_to_sequences(test_X)  # Converting the testing text data into sequences of integers based on the fitted tokenizer.

print(train_sequences[:5])  # Displaying the first 5 sequences of the training data after tokenization.
print(test_sequences[:5])   # Displaying the first 5 sequences of the testing data after tokenization.  


max_len = 10 # Setting the maximum length forr padding sequences to ensure uniform input size for the model.
train_sequences = pad_sequences(train_sequences, maxlen=max_len, padding='post', truncating='post')  # Padding the training sequences to the maximum length, adding zeros at the end if necessary, and truncating longer sequences.
test_sequences = pad_sequences(test_sequences, maxlen=max_len, padding='post', truncating='post')  # Padding the testing sequences to the maximum length, adding zeros at the end if necessary, and truncating longer sequences.

# print(train_sequences[:2])  # Displaying the first 2 padded sequences of the training data.
# print(test_sequences[:2])   # Displaying the first 2 padded sequences of the testing data.
