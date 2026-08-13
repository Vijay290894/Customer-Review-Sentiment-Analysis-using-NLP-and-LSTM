Customer Review Sentiment Analysis using NLP and LSTM
1. Project Overview
Customer reviews contain valuable information about customer opinions and experiences. However, manually analyzing a large number of reviews is time-consuming and difficult to scale.
This project develops a Natural Language Processing (NLP) and Deep Learning based sentiment classification system to automatically classify customer reviews into two categories:
•	Positive Sentiment
•	Negative Sentiment
The project uses the IMDB Movie Review Dataset available through the TensorFlow/Keras built-in datasets and implements an LSTM (Long Short-Term Memory) neural network for sentiment classification.
________________________________________
2. Project Objective
The main objectives of this project are:
•	Understand and preprocess text data for NLP.
•	Convert textual data into numerical representations.
•	Explore traditional NLP techniques such as Bag of Words and TF-IDF.
•	Understand Word Embedding representations.
•	Develop an LSTM-based sentiment classification model.
•	Train and validate the deep learning model.
•	Evaluate model performance using multiple classification metrics.
•	Analyze the impact of sequence length, embeddings, LSTM memory and overfitting.
•	Demonstrate sentiment prediction on new customer reviews.
________________________________________
3. Dataset Details
Dataset Source
TensorFlow/Keras Built-in IMDB Dataset
The dataset can be loaded using:
from tensorflow.keras.datasets import imdb

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=10000
)
Dataset Description
Attribute	Details
Dataset	IMDB Movie Reviews
Total Reviews	50,000
Training Samples	25,000
Testing Samples	25,000
Vocabulary	Top 10,000 words
Problem Type	Binary Classification
Target 0	Negative
Target 1	Positive
The dataset contains movie reviews labeled as either positive or negative.
________________________________________
4. Project Workflow
IMDB Dataset
      |
      v
Data Understanding
      |
      v
Text Preprocessing
      |
      v
Tokenization / Word Indexing
      |
      v
Sequence Generation
      |
      v
Sequence Padding
      |
      v
Train / Validation Split
      |
      +-------------------+
      |                   |
      v                   v
BoW / TF-IDF        Word Embedding
                          |
                          v
                     LSTM Model
                          |
                          v
                    Binary Output
                          |
                          v
                 Model Evaluation
                          |
                          v
             Performance Analysis
________________________________________
5. Data Preprocessing
The following preprocessing steps were performed before training the LSTM model.
5.1 Dataset Loading
The IMDB dataset was loaded using TensorFlow/Keras.
from tensorflow.keras.datasets import imdb

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=10000
)
5.2 Vocabulary Limitation
The vocabulary was restricted to the top 10,000 most frequently occurring words.
This helps reduce the size of the input space and improves computational efficiency.
5.3 Tokenization and Word Indexing
The reviews are represented as sequences of integer values.
For example:
Review:
"The movie was excellent"

Numerical representation:
[1, 20, 16, 25, ...]
Each integer corresponds to a word index in the IMDB vocabulary.
5.4 Sequence Generation
Each review is represented as a sequence of integer-encoded words.
Since different reviews contain different numbers of words, the sequences have different lengths.
5.5 Padding
The sequences were padded to a fixed length of:
200 words
Example:
from tensorflow.keras.preprocessing.sequence import pad_sequences

X_train_pad = pad_sequences(
    X_train,
    maxlen=200,
    padding="post",
    truncating="post"
)
Padding ensures that every input sequence has the same dimensions before being passed to the LSTM model.
5.6 Train-Validation Split
The original 25,000 training samples were divided into:
•	20,000 training samples
•	5,000 validation samples
The separate 25,000-test dataset was retained for final model evaluation.
________________________________________
6. Text Representation
Three NLP representation techniques were explored.
6.1 Bag of Words
Bag of Words represents a document based on the frequency of words appearing in the document.
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer(
    max_features=5000,
    stop_words="english"
)

X_bow = vectorizer.fit_transform(sample_reviews)
Advantages
•	Simple to implement.
•	Easy to understand.
•	Useful for traditional machine learning models.
Limitations
•	Does not understand word order.
•	Does not capture semantic relationships.
•	Produces sparse and high-dimensional representations.
________________________________________
6.2 TF-IDF
TF-IDF assigns importance to words based on their frequency within a document and across the complete collection of documents.
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_tfidf = tfidf_vectorizer.fit_transform(sample_reviews)
Advantages
•	Reduces the importance of frequently occurring common words.
•	Gives higher importance to informative words.
•	Useful for traditional NLP classification models.
Limitations
•	Does not fully understand word context.
•	Does not capture sequential relationships between words.
•	Produces sparse representations.
________________________________________
6.3 Word Embedding
The LSTM model uses an Embedding layer to convert word indexes into dense numerical vectors.
The embedding layer learns meaningful representations of words during model training.
Example:
Word ID
   |
   v
Embedding Layer
   |
   v
Dense Vector
Word embeddings provide a more useful representation for deep learning-based NLP models.
________________________________________
7. LSTM Model Architecture
The sentiment classification model uses the following architecture:
Input Sequence
       |
       v
Embedding Layer
       |
       v
LSTM Layer
       |
       v
Dropout Layer
       |
       v
Dense Layer
       |
       v
Sigmoid Output
       |
       v
Positive / Negative

Model Configuration
Layer	Configuration
Embedding	Vocabulary Size = 10,000
Embedding Dimension	128
LSTM Units	128
Dropout	0.5
Dense	1 neuron
Activation	Sigmoid
Optimizer	Adam
Loss Function	Binary Cross-Entropy
Model Implementation
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

model = Sequential([
    Embedding(
        input_dim=10000,
        output_dim=128
    ),

    LSTM(128),

    Dropout(0.5),

    Dense(
        1,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
________________________________________
8. Model Training
The model was trained using the following configuration:
Parameter	Value
Vocabulary Size	10,000
Sequence Length	200
Embedding Dimension	128
LSTM Units	128
Batch Size	64
Maximum Epochs	10
Optimizer	Adam
Loss	Binary Cross-Entropy
Early Stopping	Enabled
Early stopping was implemented to reduce overfitting and restore the best-performing model weights.
from tensorflow.keras.callbacks import EarlyStopping

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)
________________________________________
9. Training Results
The model training performance was monitored using training and validation accuracy and loss.
Training Accuracy
Actual Result:
Training Accuracy: [UPDATE AFTER TRAINING]
Validation Accuracy: [UPDATE AFTER TRAINING]
Training Loss
Training Loss: [UPDATE AFTER TRAINING]
Validation Loss: [UPDATE AFTER TRAINING]
Training Visualization
The project includes the following visualizations:
•	Training vs Validation Accuracy
•	Training vs Validation Loss
These graphs are used to determine whether the model is learning effectively and whether overfitting is occurring.
________________________________________
10. Model Evaluation
The trained model was evaluated using the separate IMDB test dataset.
The following metrics were calculated:
•	Accuracy
•	Precision
•	Recall
•	F1 Score
•	Confusion Matrix
Evaluation Results
Metric	Score
Accuracy	[UPDATE]
Precision	[UPDATE]
Recall	[UPDATE]
F1 Score	[UPDATE]
The actual values should be updated after running the final model.
________________________________________
11. Confusion Matrix
The confusion matrix is used to understand the number of correctly and incorrectly classified reviews.
                 Predicted
              Negative Positive


Actual
Negative         TN       FP

Positive         FN       TP
The project generates a heatmap visualization of the confusion matrix.
________________________________________
12. Performance Analysis
12.1 Impact of Sequence Length
The sequence length determines how many words from each review are passed to the LSTM model.
Experiments can be performed using:
100 words
200 words
300 words
A smaller sequence length reduces computational requirements but may remove important information from longer reviews.
A larger sequence length retains more contextual information but increases computational cost and may increase the risk of overfitting.
The selected sequence length for the main model is:
200 words
________________________________________
12.2 Importance of the Embedding Layer
The Embedding layer converts integer word indexes into dense numerical vectors.
Instead of treating each word as an independent integer, the embedding layer learns a representation that can capture relationships between words.
This makes the representation more suitable for deep learning and sequential NLP tasks.
________________________________________
12.3 Effect of LSTM Memory Cells
LSTM networks are designed to handle sequential information.
Unlike a basic feed-forward neural network, LSTM can retain useful information from previous words in a sequence.
This is particularly useful for sentiment analysis because word order and context can influence the meaning of a review.
For example:
"The movie was not good."
The word “not” changes the meaning of “good”.
LSTM can use sequence information to learn such contextual relationships.
________________________________________
12.4 Overfitting
Overfitting occurs when the model performs very well on training data but performs poorly on unseen validation or test data.
Possible indicators include:
Training Accuracy ↑
Validation Accuracy → / ↓
and:
Training Loss ↓
Validation Loss ↑
To reduce overfitting, this project uses:
•	Dropout
•	Early Stopping
•	Validation Dataset
•	Limited model complexity
Additional techniques that could be explored include:
•	L2 regularization
•	Bidirectional LSTM
•	Reducing LSTM units
•	Increasing training data
•	Learning-rate tuning
________________________________________
13. Example Predictions
The trained model can be used to classify new reviews.
Example
Input:
"The movie was amazing and excellent. I really enjoyed it."

Prediction:
Positive
Another example:
Input:
"The movie was boring and disappointing."

Prediction:
Negative
The prediction function returns both the predicted sentiment and the model’s probability.
________________________________________
14. Limitations
The project has several limitations:
1.	The dataset consists of movie reviews and may not represent reviews from other industries.
2.	The model performs binary sentiment classification.
3.	Sarcasm and irony can be difficult to classify correctly.
4.	The model may struggle with complex contextual language.
5.	The dataset contains English-language reviews.
6.	Longer sequences increase computational requirements.
7.	LSTM models can require more training time than traditional machine learning approaches.
8.	Performance may decrease when the model is applied to a different domain without retraining or fine-tuning.
________________________________________
15. Future Improvements
The project can be improved by exploring:
•	Bidirectional LSTM
•	GRU networks
•	CNN + LSTM architectures
•	Pre-trained Word2Vec embeddings
•	GloVe embeddings
•	Transformer-based models
•	BERT
•	DistilBERT
•	Hyperparameter tuning
•	Learning-rate optimization
•	Data augmentation
•	Multi-class sentiment classification
A transformer-based model such as BERT could potentially provide stronger contextual understanding than a basic LSTM architecture.
________________________________________
16. Technologies Used
Programming Language
•	Python
Libraries
•	NumPy
•	Pandas
•	Matplotlib
•	Seaborn
•	Scikit-learn
•	TensorFlow
•	Keras
Machine Learning / NLP
•	Natural Language Processing
•	Tokenization
•	Bag of Words
•	TF-IDF
•	Word Embeddings
•	Recurrent Neural Networks
•	LSTM
•	Binary Classification
________________________________________

17. Project Structure

Customer-Review-Sentiment-Analysis/
│
├── README.md
│
├── notebooks/
│   └── Customer_Review_Sentiment_LSTM.ipynb
│
├── src/
│   └── sentiment_analysis.py
│
├── models/
│   └── customer_sentiment_lstm.keras
│
├── results/
│   ├── training_accuracy.png
│   ├── training_loss.png
│   ├── confusion_matrix.png
│   └── actual_vs_predicted.png
│
└── requirements.txt
________________________________________
18. How to Run the Project
Step 1 – Clone the Repository
git clone [YOUR_GITHUB_REPOSITORY_LINK]
Step 2 – Install Dependencies
pip install -r requirements.txt
Step 3 – Run the Notebook
Open:
notebooks/Customer_Review_Sentiment_LSTM.ipynb
Run all cells sequentially.
________________________________________
19. Requirements
Example requirements.txt:
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
________________________________________
20. Conclusion
This project demonstrates an end-to-end NLP and deep learning workflow for binary sentiment classification.
The project begins with the IMDB dataset and performs data preparation, sequence generation and padding. Traditional NLP techniques such as Bag of Words and TF-IDF are explored and compared with the embedding-based representation used by the LSTM model.
The LSTM model learns sequential patterns from review text and classifies reviews as positive or negative. Model performance is evaluated using Accuracy, Precision, Recall, F1 Score and a Confusion Matrix.
The project also analyzes sequence length, embedding representations, LSTM memory and overfitting. The results demonstrate how deep learning can be applied to text classification problems and provide a foundation for more advanced NLP approaches such as Bidirectional LSTM and Transformer-based models.
________________________________________
