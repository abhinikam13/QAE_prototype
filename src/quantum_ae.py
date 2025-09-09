# File: src/quantum_ae.py

# import pandas as pd
# import numpy as np
# from scipy.optimize import minimize
# import matplotlib.pyplot as plt

# from qiskit import QuantumCircuit
# from qiskit.circuit import ParameterVector
# from qiskit.circuit.library import TwoLocal
# from qiskit.primitives import Sampler
# from qiskit_machine_learning.neural_networks import SamplerQNN

# # -------------------------------
# # Load preprocessed PCA data
# # -------------------------------
# df = pd.read_csv(r"data/preprocessed_data.csv")  # must contain PC1,PC2,PC3
# X = df[['PC1','PC2','PC3']].values

# # -------------------------------
# # QAE circuit + SamplerQNN setup
# # -------------------------------
# num_qubits = 3
# input_params = ParameterVector('x', num_qubits)

# # Create circuit with Ry encoding
# qc = QuantumCircuit(num_qubits)
# for i in range(num_qubits):
#     qc.ry(input_params[i], i)

# # TwoLocal ansatz (trainable)
# ansatz = TwoLocal(num_qubits=num_qubits,
#                   rotation_blocks=['ry', 'rz'],
#                   entanglement_blocks='cz',
#                   reps=1)  # reduced reps for speed
# qc.append(ansatz, range(num_qubits))

# # Sampler backend
# sampler = Sampler()

# # Split parameters into input_params and weight_params
# all_params = qc.parameters
# weight_params = list(all_params - set(input_params))

# # Create SamplerQNN
# qnn = SamplerQNN(
#     circuit=qc,
#     input_params=input_params,
#     weight_params=weight_params,
#     sampler=sampler
# )
# print("Quantum Neural Network ready!")

# # -------------------------------
# # Function to compute quantum score
# # -------------------------------
# def quantum_score_fn(x, weights):
#     """Compute anomaly score = 1 - P(|000>)"""
#     x = np.array(x).reshape(1, -1)  # batch of 1
#     probs = qnn.forward(x, weights)  # shape: (batch, 2^num_qubits)
#     prob_000 = probs[0][0]
#     return 1 - prob_000

# # -------------------------------
# # Objective function for COBYLA
# # -------------------------------
# def objective(weights, X_batch):
#     # Compute mean quantum score over batch
#     return np.mean([quantum_score_fn(x, weights) for x in X_batch])

# # -------------------------------
# # Hackathon: reduce dataset size for speed
# # -------------------------------
# np.random.seed(42)
# num_samples = min(200, len(X))
# X_small = X[np.random.choice(len(X), num_samples, replace=False)]

# # Initialize weights
# init_weights = np.random.uniform(0, 2*np.pi, len(weight_params))

# # -------------------------------
# # Train QAE with COBYLA
# # -------------------------------
# print("Training Quantum Autoencoder...")
# res = minimize(fun=lambda w: objective(w, X_small),
#                x0=init_weights,
#                method='COBYLA',
#                options={'maxiter': 15})
# trained_weights = res.x
# print("Training finished!")

# # -------------------------------
# # Compute anomaly scores for all data
# # -------------------------------
# df['quantum_score'] = [quantum_score_fn(x, trained_weights) for x in X]

# # -------------------------------
# # Save results
# # -------------------------------
# df.to_csv(r"data/quantum_anomaly_scores.csv", index=False)
# print("Anomaly scores saved to data/quantum_anomaly_scores.csv")

# # -------------------------------
# # Optional: top anomalies + visualization
# # -------------------------------
# top_anomalies = df.sort_values('quantum_score', ascending=False).head(10)
# print("Top anomalies:")
# print(top_anomalies)

# plt.figure(figsize=(8,6))
# plt.scatter(df['PC1'], df['PC2'], c=df['quantum_score'], cmap='hot', s=50)
# plt.colorbar(label='Quantum Anomaly Score')
# plt.xlabel('PC1')
# plt.ylabel('PC2')
# plt.title('Quantum Anomaly Detection')
# plt.show()
