import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import pickle

# ==========================
# Load dataset
# ==========================
df = pd.read_csv("insurance.csv")

# ==========================
# Kategori BMI (target 1)
# ==========================
def bmi_to_category(bmi):
    if bmi < 18.5:
        return "Underweight (Kurang Berat Badan)"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight (Pra-obesitas)"
    elif bmi < 35:
        return "Obesitas Kelas I"
    elif bmi < 40:
        return "Obesitas Kelas II"
    else:
        return "Obesitas Kelas III"

df["kategori_bmi"] = df["bmi"].apply(bmi_to_category)

# ==========================
# Risiko obesitas (target 2)
# ==========================
def bmi_to_risk(bmi):
    if bmi < 25:
        return "Rendah"
    elif bmi < 30:
        return "Sedang"
    else:
        return "Tinggi"

df["risiko"] = df["bmi"].apply(bmi_to_risk)

# ==========================
# Fitur
# ==========================
X = df[["age", "sex", "bmi"]]

# Encode gender
encoder = LabelEncoder()
X["sex"] = encoder.fit_transform(X["sex"])

# Target
y_bmi = df["kategori_bmi"]
y_risk = df["risiko"]

# ==========================
# Split data
# ==========================
X_train_bmi, X_test_bmi, y_train_bmi, y_test_bmi = train_test_split(
    X, y_bmi, test_size=0.2, random_state=42
)
X_train_risk, X_test_risk, y_train_risk, y_test_risk = train_test_split(
    X, y_risk, test_size=0.2, random_state=42
)

# ==========================
# Latih model
# ==========================
model_bmi = KNeighborsClassifier(n_neighbors=5)
model_bmi.fit(X_train_bmi, y_train_bmi)

model_risk = KNeighborsClassifier(n_neighbors=5)
model_risk.fit(X_train_risk, y_train_risk)

# ==========================
# Evaluasi model
# ==========================
def evaluasi_model(model, X_test, y_test, nama_target):
    y_pred = model.predict(X_test)
    print(f"\n--- Evaluasi Model: {nama_target} ---")
    print("Akurasi:", accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(pd.DataFrame(confusion_matrix(y_test, y_pred, labels=y_test.unique()),
                       index=y_test.unique(), columns=y_test.unique()))
    print("\nLaporan Klasifikasi:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Statistik distribusi prediksi
    distribusi = pd.Series(y_pred).value_counts(normalize=True) * 100
    print("\nDistribusi Prediksi (%):")
    print(distribusi)

evaluasi_model(model_bmi, X_test_bmi, y_test_bmi, "Kategori BMI")
evaluasi_model(model_risk, X_test_risk, y_test_risk, "Risiko Obesitas")

# ==========================
# Simpan model dan encoder
# ==========================
pickle.dump(model_bmi, open("kategori_bmi_knn.pkl", "wb"))
pickle.dump(model_risk, open("risiko_knn.pkl", "wb"))
pickle.dump(encoder, open("gender_encoder.pkl", "wb"))

# ==========================
# Simpan dataset dengan prediksi
# ==========================
df["prediksi_kategori_bmi"] = model_bmi.predict(X)
df["prediksi_risiko"] = model_risk.predict(X)
df.to_csv("insurance_prediksi.csv", index=False)
print("\nDataset dengan prediksi tersimpan di 'insurance_prediksi.csv'")
