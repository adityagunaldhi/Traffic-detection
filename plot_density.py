import pandas as pd
import matplotlib.pyplot as plt

# ==========================
# LOAD DATA
# ==========================
csv_path = "./output/logs/traffic_log.csv"
df = pd.read_csv(csv_path)

df['period_start'] = pd.to_datetime(df['period_start'])

# ==========================
# LOS MAPPING
# ==========================
LOS_MAP = {
    'A': 'Arus Bebas',
    'B': 'Arus Stabil, Hambatan Minim',
    'C': 'Arus Stabil',
    'D': 'Arus Mendekati tidak stabil',
    'E': 'Mendekati Kapasitas Maksimum',
    'F': 'Arus Macet'
}
df['traffic_state'] = df['LOS'].map(LOS_MAP)

# ==========================
# PLOT (PAKAI INDEX)
# ==========================
x = range(len(df))   # 🔑 bukan waktu langsung

plt.figure(figsize=(10,5))
plt.plot(x, df['density_veh_per_km'], marker='o', linewidth=2)

# Annotation
for i, (y, label) in enumerate(zip(df['density_veh_per_km'], df['traffic_state'])):
    plt.annotate(label, (i, y),
                 textcoords="offset points",
                 xytext=(0,8),
                 ha='center',
                 fontsize=8)

# X tick = jam asli
plt.xticks(
    ticks=x,
    labels=df['period_start'].dt.strftime('%H:%M'),
    rotation=45
)

plt.xlabel("Waktu Pengamatan")
plt.ylabel("Kepadatan (kendaraan/km)")
plt.title("Grafik Kepadatan Lalu Lintas Berbasis Kamera CCTV")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
