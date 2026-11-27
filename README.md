# Book Recommendation Engine using K-Nearest Neighbors (KNN)

## 📖 Overview
This project is a Book Recommendation System built in Python using the **K-Nearest Neighbors (KNN)** algorithm. It uses the famous **Book-Crossings dataset**, which contains over 1.1 million ratings (on a scale of 1-10) for 270,000 books by 90,000 users. 

The goal of this engine is to recommend books that are highly similar to a given book by measuring the cosine similarity between user rating vectors.

## 🛠️ Technologies Used
* **Python 3**
* **Pandas** & **NumPy** (Data manipulation and matrix creation)
* **Scikit-Learn** (`NearestNeighbors` for the KNN algorithm)
* **SciPy** (`csr_matrix` for sparse matrix conversion)
* **Google Colaboratory** (Development environment)

## ⚙️ How It Works (The Pipeline)

1. **Data Loading & Merging**: The ratings dataset (`BX-Book-Ratings.csv`) is merged with the books metadata dataset (`BX-Books.csv`) using the unique `isbn` as the key.
2. **Data Cleaning & Filtering**: To ensure statistical significance and remove "noise" from casual readers, the data is filtered using two strict rules:
   * Remove all users who have made fewer than 200 ratings.
   * Remove all books that have received fewer than 100 ratings.
3. **Matrix Construction**: A pivot table (matrix) is created where **rows are Book Titles** and **columns are Users**. The values are the ratings. Missing values are filled with `0`. 
4. **Sparse Matrix Conversion**: Because the vast majority of users have not read the vast majority of books, the matrix is highly sparse. It is converted using `scipy.sparse.csr_matrix` to save memory and speed up computation.
5. **KNN Model Training**: A `NearestNeighbors` model is trained using **Cosine Similarity** (`metric='cosine'`). Cosine similarity is ideal here because it measures the angle between rating vectors, making it robust against users who rate everything highly versus users who rate everything strictly.

## 🚀 The `get_recommends()` Function

The core of the project is the `get_recommends(book_title)` function. 

### How it works:
* It accepts a book title as a string.
* It finds the row index of that book in our trained model.
* It uses `model.kneighbors()` to find the **6 closest books** (the closest one is always the book itself).
* It skips the book itself and formats the remaining 5 neighbors into a list of lists: `[[Book Title, Distance], ...]`.
* **Ordering**: The results are sorted in descending order of distance (farthest/most different to closest/most similar) to match the specific test requirements of the freeCodeCamp challenge.

### Example Usage:
```python
get_recommends("The Queen of the Damned (Vampire Chronicles (Paperback))")
