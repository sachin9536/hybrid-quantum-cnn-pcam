
import os
import torch
import h5py
import pennylane as qml
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

print("✅ Verifying Environment...")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device: {torch.cuda.get_device_name(0)}")

# Paths
H5_DIR = "./pcam_h5/extracted_h5"
RAW_GZ_DIR = "./pcam_h5/raw_gz"

# Check files
files = [
    "train_x.h5", "train_y.h5",
    "valid_x.h5", "valid_y.h5",
    "test_x.h5", "test_y.h5"
]

missing = []
for f in files:
    if not os.path.exists(os.path.join(H5_DIR, f)):
        missing.append(f)

if missing:
    print(f"⚠️ Missing extracted files: {missing}")
    print("   Note: The notebook will extract them from .gz files if they exist in raw_gz.")
else:
    print("✅ All H5 files present.")

# Check Raw GZ files
gz_files = [
    "camelyonpatch_level_2_split_train_x.h5.gz",
    "camelyonpatch_level_2_split_train_y.h5.gz",
    "camelyonpatch_level_2_split_valid_x.h5.gz",
    "camelyonpatch_level_2_split_valid_y.h5.gz",
    "camelyonpatch_level_2_split_test_x.h5.gz",
    "camelyonpatch_level_2_split_test_y.h5.gz"
]
missing_gz = []
for f in gz_files:
    if not os.path.exists(os.path.join(RAW_GZ_DIR, f)):
        missing_gz.append(f)

if missing_gz:
    print(f"⚠️ Missing GZ files: {missing_gz}")
else:
    print("✅ All GZ files present.")

# Dummy Model Check
print("✅ Checking Model Construction...")
try:
    N_QUBITS = 5
    dev = qml.device("lightning.qubit", wires=N_QUBITS)
    
    def qcnn_block(params):
        pairs1 = [(0,1), (2,3)]
        pairs2 = [(1,2), (3,4)]
        for (a,b) in pairs1:
            qml.CNOT(wires=[a,b])
            qml.RY(params[a], wires=a)
            qml.RZ(params[b], wires=b)
        for (a,b) in pairs2:
            qml.CNOT(wires=[a,b])
            qml.RY(params[a+5], wires=a)
            qml.RZ(params[b+5], wires=b)

    @qml.qnode(dev, interface="torch", diff_method="adjoint")
    def quantum_net(inputs, weights):
        qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)
        qcnn_block(weights[0])
        qcnn_block(weights[1])
        return qml.expval(qml.PauliZ(0))

    weight_shapes = {"weights": (2, 10)}
    qlayer = qml.qnn.TorchLayer(quantum_net, weight_shapes)
    
    print("✅ Quantum Layer constructed successfully.")
except Exception as e:
    print(f"❌ Error constructing Quantum Layer: {e}")

print("✅ Setup verification complete.")
