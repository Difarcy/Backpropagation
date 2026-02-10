import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# 1. Load Data
df = pd.read_csv('dataset/data_tanaman.csv')
X = df[['Kelembaban_Tanah', 'Suhu_Udara', 'Kelembaban_Udara']].values
y = df['Status_Penyiraman'].values

# 2. Bagi Data (80% Latih, 20% Uji)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Normalisasi
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Latih Model
clf = MLPClassifier(hidden_layer_sizes=(10,), activation='logistic', solver='sgd', 
                    learning_rate_init=0.1, max_iter=1000, random_state=42)
clf.fit(X_train_scaled, y_train)

# 5. Prediksi Data Uji
y_pred = clf.predict(X_test_scaled)

# 6. Hitung Confusion Matrix & Akurasi
cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)

print("\n" + "="*40)
print("     HASIL EVALUASI MODEL JST")
print("="*40)
print(f"Jumlah Data Uji : {len(y_test)} sampel")
print(f"Akurasi Model   : {acc*100:.2f} %")
print("-" * 40)
print("CONFUSION MATRIX:")
print(f"[[TN, FP],")
print( f" [FN, TP]]")
print("-" * 40)
print(f"True Negative (TN)  : {cm[0][0]} (Benar: TIDAK PERLU)")
print(f"False Positive (FP) : {cm[0][1]} (Salah: Harusnya TIDAK, dibilang PERLU)")
print(f"False Negative (FN) : {cm[1][0]} (Salah: Harusnya PERLU, dibilang TIDAK)")
print(f"True Positive (TP)  : {cm[1][1]} (Benar: PERLU SIRAM)")
print("="*40)

# Cetak Tabel Format Jurnal
print("\n[TIPS: Salin Tabel Ini ke Jurnal]")
print("| Kelas Prediksi \\ Kelas Asli | Tidak Perlu (0) | Perlu (1) |")
print("|-----------------------------|-----------------|-----------|")
print(f"| Prediksi: Tidak Perlu (0)   | {cm[0][0]} (Benar)     | {cm[1][0]} (Salah)   |")
print(f"| Prediksi: Perlu Siram (1)   | {cm[0][1]} (Salah)     | {cm[1][1]} (Benar)   |")
print("="*40 + "\n")
