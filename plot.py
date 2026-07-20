import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import csv
import pandas as pd
def load_instrument_csv(path):
    timestamps = []
    data = []
    with open(path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            timestamps.append(float(row[0]))
            data.append([float(row[2]), float(row[3]), float(row[4])])
    return np.array(timestamps), np.array(data)

def load_acc_df(acc_file):
    df = pd.read_csv(acc_file)
    df = df.sort_values("Timpstemp").reset_index(drop=True)
    df.columns = [c.strip() for c in df.columns.tolist()]
    df[["Accel_x", "Accel_y", "Accel_z"]] = df[["Accel_x", "Accel_y", "Accel_z"]].rolling(window=15, center=True, min_periods=1).mean()
    return df

# Load gyro data
gyro_file = "AGZ_subset/Log Files/RawAccel.csv"
t_gyro, data = load_instrument_csv(gyro_file)


DATA_FILE = "AGZ_subset/Log Files/OnboardPose.csv"
acc_df = load_acc_df(DATA_FILE)
data = acc_df[["Accel_x", "Accel_y", "Accel_z"]].to_numpy()

# 3D scatter plot
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(data[:,0], data[:,1], data[:,2], c=np.linspace(0,1,len(data)), cmap='viridis', s=5)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Scatter Plot')
plt.show()

print(data.min(axis=0))