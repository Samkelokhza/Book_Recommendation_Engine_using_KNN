# Book Recommendation Engine using K-Nearest Neighbors (KNN)

## Project Overview
This project is a Machine Learning application that builds a **Book Recommendation System** using the **K-Nearest Neighbors (KNN)** algorithm. It utilizes the popular **Book-Crossings dataset**, which contains over 1.1 million ratings (on a scale of 1-10) of 270,000 books by 90,000 users. 

Given a specific book title, the engine returns a list of 5 highly similar books, along with the cosine distance from the queried book, based on historical user rating patterns.

## Objective
The goal was to create a function named `get_recommends(book_title)` that returns a list containing the input book title and a nested list of 5 recommended books with their respective distances from the original book. The project successfully passed all unit tests provided by the freeCodeCamp curriculum.

##Technologies & Libraries Used
* **Python 3**
* **Pandas**: For data manipulation, cleaning, and pivoting.
* **NumPy**: For array operations.
* **Scikit-Learn (`sklearn.neighbors.NearestNeighbors`)**: For implementing the KNN algorithm.
* **SciPy (`scipy.sparse.csr_matrix`)**: For memory-efficient handling of large, sparse matrices.
* **Google Colaboratory**: The cloud environment used for execution.

## Methodology & Implementation

### 1. Data Preprocessing & Filtering
The dataset contains many users and books with very few ratings, which adds "noise" and lacks statistical significance. To ensure the algorithm works effectively, the following filters were applied:
* **Users** who provided fewer than **200** ratings were removed.
* **Books** that received fewer than **100** ratings were removed.

### 2. Building the User-Book Matrix
After filtering, the ratings dataset was merged with the books dataset to retrieve titles. A **Pivot Table** was created where:
* **Rows** represent the book titles.
* **Columns** represent the unique User IDs.
* **Values** represent the rating scores (0 if the user did not rate the book).

*Note: Duplicate entries were dropped to prevent pivot errors.*

### 3. Memory Optimization
The resulting matrix is highly sparse (mostly zeros). To prevent memory crashes (OOM errors) in Google Colab, the matrix was converted into a **Compressed Sparse Row (CSR) matrix** using `scipy.sparse`. 

### 4. K-Nearest Neighbors (KNN) Model
* **Algorithm**: The model was instantiated with `n_neighbors=6` and `algorithm='brute'`.
* **Metric**: **Cosine Distance** was used instead of Euclidean distance. Cosine distance is highly effective for sparse recommendation data as it measures the angle (similarity) between rating vectors, ignoring the magnitude (how many books a user rated).
* We query **6** neighbors instead of 5 because the closest neighbor to a book is always the book itself (distance of 0). We discard the first result.

### 5. Formatting the Output
The `sklearn` model returns distances in ascending order (closest to furthest). To match the specific freeCodeCamp test requirements, the resulting list was reversed (`[::-1]`) so that distances appear in descending order.
## Google colab Link

https://colab.research.google.com/drive/1Nky0ErONETpmoTwHDmd_QUCYjPVHPwZV?usp=drive_link

