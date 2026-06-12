import numpy as np
import matplotlib.pyplot as plt
import csv

def load_instrument_csv(path):
    timestamps = []
    data = []
    with open(path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            timestamps.append(float(row[0]))
            data.append(np.array([float(row[4]), float(row[5]), float(row[6])]))
    return np.array(timestamps), np.array(data)

# Load gyro data
gyro_file = "AGZ_subset/Log Files/GroundTruthAGL.csv"
t_gyro, gyro = load_instrument_csv(gyro_file)

# Convert timestamps to seconds (relative)
t_gyro = (t_gyro - t_gyro[0]) * 1e-6  # adjust scale if needed

# Plot
plt.figure(figsize=(12,6))

plt.plot(t_gyro, gyro[:,0], label='Gyro X')
plt.plot(t_gyro, gyro[:,1], label='Gyro Y')
plt.plot(t_gyro, gyro[:,2], label='Gyro Z')

plt.xlabel('Time (s)')
plt.ylabel('Angular velocity (rad/s)')
plt.title('Gyroscope Measurements Over Time')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()