from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
import os

app = Flask(__name__)
UPLOAD_FOLDER = 'dataset'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ==========================================
# 1. LATIH MODEL (Sama seperti sebelumnya)
# ==========================================
try:
    df_train = pd.read_csv('dataset/data_tanaman.csv')
    X = df_train[['Kelembaban_Tanah', 'Suhu_Udara', 'Kelembaban_Udara']].values
    y = df_train['Status_Penyiraman'].values
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    clf = MLPClassifier(hidden_layer_sizes=(10,), activation='logistic', solver='sgd', 
                        learning_rate_init=0.1, max_iter=1000, random_state=42)
    clf.fit(X_scaled, y)
    print("Model Siap Digunakan!")
    
except Exception as e:
    print("Gagal melatih model:", e)
    clf = None

# ==========================================
# 2. ROUTE UTAMA (INPUT MANUAL)
# ==========================================
@app.route('/', methods=['GET', 'POST'])
def index():
    hasil = None
    warna = None
    input_data = {}

    if request.method == 'POST':
        try:
            t = float(request.form['tanah'])
            s = float(request.form['suhu'])
            u = float(request.form['udara'])
            
            input_data = {'tanah': t, 'suhu': s, 'udara': u}
            
            # Prediksi Single Data
            if clf:
                # Trik scaling: gabung data user dengan data latih, transform, ambil yg terakhir
                input_array = np.array([[t, s, u]])
                temp_X = np.vstack([X, input_array])
                temp_scaled = scaler.fit_transform(temp_X)
                user_scaled = temp_scaled[-1].reshape(1, -1)
                
                prediction = clf.predict(user_scaled)[0]
                proba = clf.predict_proba(user_scaled)[0]
                
                if prediction == 1:
                    hasil = f"PERLU DISIRAM ({proba[1]*100:.1f}%)"
                    warna = "danger"
                else:
                    hasil = f"TIDAK PERLU ({proba[0]*100:.1f}%)"
                    warna = "success"
                
        except Exception as e:
            hasil = f"Error: {e}"
            warna = "warning"

    return render_template('index.html', hasil=hasil, warna=warna, input=input_data, mode="manual")

# ==========================================
# 3. ROUTE UPLOAD CSV (PREDIKSI BATCH)
# ==========================================
@app.route('/upload', methods=['GET', 'POST'])
def upload_csv():
    tabel_html = None
    pesan = None
    
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
            
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
            
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded_test.csv')
            file.save(filepath)
            
            try:
                # Baca CSV yang diupload
                df_test = pd.read_csv(filepath)
                
                # Cek kolom wajib (Fitur Numerik)
                feature_cols = ['Kelembaban_Tanah', 'Suhu_Udara', 'Kelembaban_Udara']
                
                if not all(col in df_test.columns for col in feature_cols):
                    pesan = "Error: CSV Wajib punya kolom: Kelembaban_Tanah, Suhu_Udara, Kelembaban_Udara"
                else:
                    # Ambil hanya fitur numerik untuk prediksi
                    X_test = df_test[feature_cols].values
                    
                    # Trik scaling batch
                    X_combined = np.vstack([X, X_test])
                    X_combined_scaled = scaler.fit_transform(X_combined)
                    X_test_scaled = X_combined_scaled[len(X):]
                    
                    predictions = clf.predict(X_test_scaled)
                    
                    # Tambahkan hasil ke DataFrame asli (biar nama tanaman tetap ada)
                    df_test['HASIL_SISTEM'] = ['PERLU SIRAM' if p==1 else 'TIDAK PERLU' for p in predictions]
                    
                    # Convert ke HTML Table
                    tabel_html = df_test.to_html(classes='table table-striped table-hover', index=False)
                    pesan = f"Berhasil memprediksi {len(df_test)} data tanaman!"
                    
            except Exception as e:
                pesan = f"Gagal memproses file: {e}"

    return render_template('index.html', tabel=tabel_html, pesan=pesan, mode="upload")

if __name__ == '__main__':
    app.run(debug=True, port=5000)
