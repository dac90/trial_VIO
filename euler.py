import numpy as np
import matplotlib.pyplot as plt

# Euler angles in degrees
omega, phi, kappa = 95.538828, -73.283629, 9.170787

# Convert to radians
omega, phi, kappa = np.deg2rad([omega, phi, kappa])

# Rotation matrices (OPK convention)
Rx = np.array([[1,0,0],
               [0,np.cos(omega),-np.sin(omega)],
               [0,np.sin(omega), np.cos(omega)]])
Ry = np.array([[np.cos(phi),0,np.sin(phi)],
               [0,1,0],
               [-np.sin(phi),0,np.cos(phi)]])
Rz = np.array([[np.cos(kappa),-np.sin(kappa),0],
               [np.sin(kappa), np.cos(kappa),0],
               [0,0,1]])

R_wo = Rz @ Ry @ Rx
R_ow = R_wo.T

R_bo = np.array([[1, 0, 0],
                 [0, 0, -1],
                 [0, 1, 0]])

theta = np.deg2rad(-30)
R_delta = np.array([
    [np.cos(theta), -np.sin(theta), 0],
    [np.sin(theta),  np.cos(theta), 0],
    [0,              0,             1]
])

#R = ().T
#R_bw = R @ R_bc
#R_bw = R_bw @ R_delta
R = R_ow @ R_bo
# Local basis vectors
basis_local = np.eye(3)   # columns: ex, ey, ez

# Transform basis
basis_world = R @ basis_local

# --- Plot sphere ---
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')

# Sphere mesh
u, v = np.mgrid[0:2*np.pi:60j, 0:np.pi:30j]
x = np.cos(u)*np.sin(v)
y = np.sin(u)*np.sin(v)
z = np.cos(v)
ax.plot_surface(x, y, z, color='lightblue', alpha=0.3)

# Plot transformed basis vectors
colors = ['r', 'g', 'b']
labels = ['X axis', 'Y axis', 'Z axis']

for i in range(3):
    ax.quiver(
        0, 0, 0,
        basis_world[0, i],
        basis_world[1, i],
        basis_world[2, i],
        color=colors[i],
        linewidth=3,
        arrow_length_ratio=0.1,
        label=labels[i]
    )

# Axes labels and formatting
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_box_aspect([1,1,1])
ax.set_title('Rotated Local Axes on Unit Sphere')
ax.legend()

plt.show()