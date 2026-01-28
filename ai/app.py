import os
import pickle
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

# Load model dan encoder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_bmi = pickle.load(
    open(os.path.join(BASE_DIR, "kategori_bmi_knn.pkl"), "rb")
)
model_risk = pickle.load(open(os.path.join(BASE_DIR, "risiko_knn.pkl"), "rb"))
encoder = pickle.load(open(os.path.join(BASE_DIR, "gender_encoder.pkl"), "rb"))

# Fungsi keterangan kategori BMI
def keterangan_bmi(kategori):
    keterangan = {
        "Underweight (Kurang Berat Badan)": "Berat badan kurang dari normal, perhatikan pola makan dan nutrisi.",
        "Normal": "Berat badan normal, pertahankan gaya hidup sehat.",
        "Overweight (Pra-obesitas)": "Berat badan sedikit berlebih, perhatikan pola makan dan olahraga.",
        "Obesitas Kelas I": "Obesitas ringan, disarankan kontrol berat badan dan olahraga teratur.",
        "Obesitas Kelas II": "Obesitas sedang, perlu perhatian serius terhadap kesehatan dan diet.",
        "Obesitas Kelas III": "Obesitas berat, sangat disarankan konsultasi medis segera."
    }
    return keterangan.get(kategori, "")

# Fungsi keterangan risiko
def keterangan_risiko(risiko):
    keterangan = {
        "Rendah": "Risiko kesehatan relatif rendah.",
        "Sedang": "Risiko kesehatan sedang, perlu perhatian pada pola makan dan olahraga.",
        "Tinggi": "Risiko kesehatan tinggi, disarankan konsultasi dengan profesional kesehatan."
    }
    return keterangan.get(risiko, "")

# Fungsi prediksi BMI dan Risiko
def prediksi_bmi_risk(age, gender, berat, tinggi_cm):
    try:
        tinggi_m = tinggi_cm / 100
        bmi = berat / (tinggi_m ** 2)
        gender_encoded = encoder.transform([gender.lower()])[0]
        data = np.array([[age, gender_encoded, bmi]])
        kategori = model_bmi.predict(data)[0]
        risiko = model_risk.predict(data)[0]
        return bmi, kategori, risiko
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return None, None, None

# Fungsi tombol prediksi
def tombol_prediksi():
    try:
        age = int(entry_usia.get())
        gender = combo_gender.get()
        berat = float(entry_berat.get())
        tinggi = float(entry_tinggi.get())

        bmi, kategori, risiko = prediksi_bmi_risk(age, gender, berat, tinggi)
        if bmi is not None:
            output_bmi.config(text=f"{bmi:.2f}")
            output_kategori.config(text=f"{kategori}\n{keterangan_bmi(kategori)}")
            output_risiko.config(text=f"{risiko}\n{keterangan_risiko(risiko)}")
    except ValueError:
        messagebox.showerror("Input Error", "Harap masukkan angka yang valid untuk usia, berat, dan tinggi.")

# =========================
# GUI dengan Tkinter
# =========================
root = tk.Tk()
root.title("Prediksi BMI dan Risiko Obesitas")

# Ukuran window
root.geometry("400x400")
root.resizable(False, False)

# Labels dan Entries
tk.Label(root, text="Usia (tahun):").pack(pady=5)
entry_usia = tk.Entry(root)
entry_usia.pack()

tk.Label(root, text="Gender:").pack(pady=5)
combo_gender = ttk.Combobox(root, values=["male", "female"])
combo_gender.pack()
combo_gender.current(0)

tk.Label(root, text="Berat badan (kg):").pack(pady=5)
entry_berat = tk.Entry(root)
entry_berat.pack()

tk.Label(root, text="Tinggi badan (cm):").pack(pady=5)
entry_tinggi = tk.Entry(root)
entry_tinggi.pack()

# Tombol prediksi
btn_prediksi = tk.Button(root, text="Prediksi", command=tombol_prediksi)
btn_prediksi.pack(pady=10)

# Output
tk.Label(root, text="BMI:").pack()
output_bmi = tk.Label(root, text="-")
output_bmi.pack()

tk.Label(root, text="Kategori BMI:").pack()
output_kategori = tk.Label(root, text="-", wraplength=350)
output_kategori.pack()

tk.Label(root, text="Risiko Obesitas:").pack()
output_risiko = tk.Label(root, text="-", wraplength=350)
output_risiko.pack()

# Jalankan GUI
root.mainloop()
