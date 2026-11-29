# 1. Filter users who have given at least 200 ratings
user_counts = df_ratings['user'].value_counts()
users_to_keep = user_counts[user_counts >= 200].index

# 2. Filter books that have received at least 100 ratings (from the ORIGINAL dataset, not the filtered one)
book_counts = df_ratings['isbn'].value_counts()
books_to_keep = book_counts[book_counts >= 100].index

# 3. Apply both filters to the ratings dataframe
df_ratings_filtered = df_ratings[
    (df_ratings['user'].isin(users_to_keep)) & 
    (df_ratings['isbn'].isin(books_to_keep))
]

# 4. Merge with book titles
df_merged = df_ratings_filtered.merge(df_books, on='isbn')

# 5. Drop duplicate ratings (prevents pivot table errors)
df_merged = df_merged.drop_duplicates(subset=['title', 'user'])

# 6. Create the pivot table
book_user_matrix = df_merged.pivot_table(index='title', columns='user', values='rating').fillna(0)

# 7. Convert to sparse matrix and fit KNN
book_user_sparse = csr_matrix(book_user_matrix.values)
model = NearestNeighbors(n_neighbors=6, metric='cosine', algorithm='brute')
model.fit(book_user_sparse)