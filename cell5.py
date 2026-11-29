def get_recommends(book=""):
    # Get the vector for the requested book
    book_vector = book_user_matrix.loc[book].values.reshape(1, -1)
    
    # Find the 6 nearest neighbors
    distances, indices = model.kneighbors(book_vector)
    
    # Build the list of recommendations
    recommended_books = []
    for i in range(1, 6):
        rec_title = book_user_matrix.index[indices[0][i]]
        rec_distance = float(distances[0][i])
        recommended_books.append([rec_title, rec_distance])
        
    # Reverse the list so the distances are descending (closest book at the bottom)
    # This is required to match the freeCodeCamp test output format exactly.
    recommended_books = recommended_books[::-1]
    
    return [book, recommended_books]