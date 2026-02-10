from pyngrok import ngrok
import time

# 1. Masukkan Token Anda
NGROK_AUTH_TOKEN = "39CQOSanMZFS8KO5ITOl8CXsag1_6oQDC1wXNfG4trBbEcqZE"

print("-" * 50)
print("MENGHUBUNGKAN APLIKASI KE INTERNET (NGROK)...")
print("-" * 50)

# 2. Config Token Otomatis
ngrok.set_auth_token(NGROK_AUTH_TOKEN)

# 3. Jalankan Tunnel ke Port 5000 (Flask)
public_url = ngrok.connect(5000).public_url

print("\nBERHASIL! APLIKASI ANDA ONLINE DI:")
print(f"👉 {public_url} 👈")
print("\n(Jangan tutup jendela ini agar website tetap jalan)")
print("-" * 50)

# Loop selamanya agar script tidak mati
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nMenutup Ngrok...")
    ngrok.kill()
