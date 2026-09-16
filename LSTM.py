import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

# --- 1. Load và chuẩn bị dữ liệu ---
df = pd.read_csv('master_dataset_for_train.csv')

# ------------------------------------------------------------
# Mapping ID gốc -> index số nguyên
#
# Neural Network không thể trực tiếp sử dụng các ID dạng string
# hoặc ID không liên tục, vì vậy cần chuyển chúng thành index.
#
# Ví dụ:
# user_id = ["A", "B", "C"]
# sẽ được chuyển thành:
# {"A": 0, "B": 1, "C": 2}
# ------------------------------------------------------------

user_map = {x: i for i, x in enumerate(df["user_id"].unique())}
movie_map = {x: i for i, x in enumerate(df["movie_id"].unique())}
inverse_movie_map = {i: x for x, i in movie_map.items()}

df["user_idx"] = df["user_id"].map(user_map)
df["movie_idx"] = df["movie_id"].map(movie_map)

df = df.sort_values(by=["user_idx", "timestamp"])
SEQ_LEN = 10 

# --- 2. Tạo chuỗi kèm Negative Sampling cho LSTM ---
def create_sequential_negative_samples(df, window_size, num_negatives=4):
    user_groups = df.groupby("user_idx")["movie_idx"].apply(list)
    all_movies = np.array(list(movie_map.values()))
    
    X_seq, X_movie, y_labels = [], [], []
    
    print(f"Đang tạo Sequences và Negative Samples (Tỉ lệ 1:{num_negatives})...")
    for u, items in user_groups.items():
        if len(items) > window_size:
            pos_set = set(items)
            for i in range(len(items) - window_size):
                seq = items[i : i + window_size]
                pos_next = items[i + window_size]
                
                # 1. Mẫu dương (Positive Sample - nhãn 1)
                X_seq.append(seq)
                X_movie.append(pos_next)
                y_labels.append(1)
                
                # 2. Mẫu âm (Negative Samples - nhãn 0)
                possible_negs = np.setdiff1d(all_movies, list(pos_set))
                if len(possible_negs) > 0:
                    sampled_negs = np.random.choice(
                        possible_negs, 
                        size=min(len(possible_negs), num_negatives), 
                        replace=False
                    )
                    for neg in sampled_negs:
                        X_seq.append(seq)
                        X_movie.append(neg)
                        y_labels.append(0)
                        
    return np.array(X_seq), np.array(X_movie), np.array(y_labels)

X_seq, X_movie, y = create_sequential_negative_samples(df, SEQ_LEN, num_negatives=4)

# Chia Train / Val / Test
# Chia theo cặp (X_seq, X_movie) chung một mảng index để không bị lệch
indices = np.arange(len(y))
train_idx, temp_idx = train_test_split(indices, test_size=0.2, random_state=42)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)

X_seq_train, X_movie_train, y_train = X_seq[train_idx], X_movie[train_idx], y[train_idx]
X_seq_val, X_movie_val, y_val = X_seq[val_idx], X_movie[val_idx], y[val_idx]
X_seq_test, X_movie_test, y_test = X_seq[test_idx], X_movie[test_idx], y[test_idx]

# --- 3. Xây dựng mô hình LSTM cải tiến (Two-Tower / Matching Style) ---
num_movies = len(movie_map)
EMBED_DIM = 64

def build_improved_lstm_model():
    # Nhánh 1: Đầu vào là chuỗi lịch sử xem phim
    seq_input = layers.Input(shape=(SEQ_LEN,), name="movie_sequence")
    x = layers.Embedding(input_dim=num_movies, output_dim=EMBED_DIM, mask_zero=True)(seq_input)
    x = layers.LSTM(128, return_sequences=False)(x)
    seq_vector = layers.Dense(64, activation="relu")(x) # Vector đại diện cho ngữ cảnh user
    
    # Nhánh 2: Đầu vào là bộ phim cần dự đoán (Candidate Movie)
    movie_input = layers.Input(shape=(1,), name="candidate_movie")
    m = layers.Embedding(input_dim=num_movies, output_dim=EMBED_DIM)(movie_input)
    movie_vector = layers.Flatten()(m) # Vector đại diện cho bộ phim
    
    # Kết hợp hai nhánh bằng phép toán tương đồng (Dot product hoặc Concatenate + Dense)
    # Ở đây dùng Concatenate giống NCF nhưng có nhánh LSTM xử lý chuỗi
    combined = layers.Concatenate()([seq_vector, movie_vector])
    z = layers.BatchNormalization()(combined)
    z = layers.Dropout(0.3)(z)
    z = layers.Dense(64, activation="relu")(z)
    z = layers.Dropout(0.2)(z)
    z = layers.Dense(32, activation="relu")(z)
    
    # Output nhị phân (0 hoặc 1)
    outputs = layers.Dense(1, activation="sigmoid")(z)

    model = tf.keras.Model(inputs=[seq_input, movie_input], outputs=outputs)
    return model

model = build_improved_lstm_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
    loss="binary_crossentropy", 
    metrics=["accuracy"]
)

early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("Bắt đầu huấn luyện LSTM cải tiến...")
model.fit(
    [X_seq_train, X_movie_train], y_train, 
    validation_data=([X_seq_val, X_movie_val], y_val), 
    epochs=15, 
    batch_size=512,
    callbacks=[early_stopping]
)

# --- 4. Đánh giá Hit Rate chuẩn xác ---
def evaluate_hit_rate_improved(model, X_seq_test, X_movie_test, y_test, k=10):
    print(f"Đang tính toán Hit Rate @ {k} cho LSTM cải tiến...")
    
    # Lọc ra các mẫu dương trong tập test để kiểm tra
    pos_indices = np.where(y_test == 1)[0]
    
    # Lấy mẫu ngẫu nhiên tối đa 500 user/chuỗi test để đánh giá cho nhanh
    if len(pos_indices) > 500:
        pos_indices = np.random.choice(pos_indices, 500, replace=False)
        
    all_movies = np.array(list(movie_map.values()))
    hits = 0
    
    for idx in pos_indices:
        seq = X_seq_test[idx]
        true_movie = X_movie_test[idx]
        
        # Dự đoán điểm cho TẤT CẢ các phim trong hệ thống dựa trên chuỗi lịch sử `seq`
        seq_batch = np.tile(seq, (len(all_movies), 1))
        preds = model.predict([seq_batch, all_movies], batch_size=1024, verbose=0).flatten()
        
        # Lấy Top K phim có điểm cao nhất
        top_k_indices = preds.argsort()[::-1][:k]
        top_k_movies = all_movies[top_k_indices]
        
        if true_movie in top_k_movies:
            hits += 1
            
    return hits / len(pos_indices)

hr_10 = evaluate_hit_rate_improved(model, X_seq_test, X_movie_test, y_test, k=10)
hr_50 = evaluate_hit_rate_improved(model, X_seq_test, X_movie_test, y_test, k=50)

print("-" * 30)
print(f"KẾT QUẢ ĐÁNH GIÁ LSTM CẢI TIẾN:")
print(f"Hit Rate @ 10: {hr_10:.4f}")
print(f"Hit Rate @ 50 : {hr_50:.4f}")
print("-" * 30)