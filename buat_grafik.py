import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns

# 1. Load Data
df = pd.read_csv('dataset/data_tanaman.csv')
X = df[['Kelembaban_Tanah', 'Suhu_Udara', 'Kelembaban_Udara']].values
y = df['Status_Penyiraman'].values

# 2. Normalisasi
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# 3. Latih Model (Backpropagation)
# Kita set max_iter=200 saja biar kurvanya kelihatan tajam turunnya
clf = MLPClassifier(hidden_layer_sizes=(10,), activation='logistic', solver='sgd', 
                    learning_rate_init=0.1, max_iter=1000, random_state=42)
clf.fit(X_scaled, y)

# 4. Buat Grafik Loss Curve
plt.figure(figsize=(8, 5))
plt.plot(clf.loss_curve_, color='blue', linewidth=2, label='Training Loss')
plt.title('Grafik Penurunan Error (Loss) Selama Pelatihan', fontsize=14)
plt.xlabel('Iterasi (Epoch)', fontsize=12)
plt.ylabel('Nilai Error (MSE)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()

# 5. Simpan Gambar
plt.savefig('grafik_loss.png', dpi=300)
print("Gambar grafik_loss.png berhasil dibuat!")
plt.show()
