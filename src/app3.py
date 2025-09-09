import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import TwoLocal
from qiskit.primitives import Sampler
from qiskit_machine_learning.neural_networks import SamplerQNN

st.set_page_config(page_title="Quantum Autoencoder Anomaly Detection", layout="wide")
st.title("Quantum Autoencoder – Transaction Anomaly Detection")

# -------------------------------
# PCA helper
# -------------------------------
def compute_pca_if_missing(df):
    if not all(col in df.columns for col in ['PC1','PC2','PC3']):
        st.info("PCA columns not found. Computing PCA automatically...")
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        X_scaled = StandardScaler().fit_transform(df[numeric_cols])
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X_scaled)
        df['PC1'], df['PC2'], df['PC3'] = X_pca[:,0], X_pca[:,1], X_pca[:,2]
        st.success("PCA completed!")
    return df

# -------------------------------
# Mock Quantum Autoencoder
# -------------------------------
def quantum_reconstruct(weights):
    return np.sin(weights[:3])

def loss_fn(weights, X):
    recon = quantum_reconstruct(weights)
    return np.mean((X - recon)**2)

def train_mock_qae(X_train, max_iter=100):
    init_weights = np.random.rand(6)
    res = minimize(fun=lambda w: loss_fn(w, X_train),
                   x0=init_weights,
                   method='COBYLA',
                   options={'maxiter': max_iter})
    return res.x

# -------------------------------
# Qiskit-based QAE
# -------------------------------
def build_qae_qnn(num_qubits=3, reps=1):
    input_params = ParameterVector('x', num_qubits)
    qc = QuantumCircuit(num_qubits)
    for i in range(num_qubits):
        qc.ry(input_params[i], i)
    ansatz = TwoLocal(num_qubits=num_qubits,
                      rotation_blocks=['ry','rz'],
                      entanglement_blocks='cz',
                      reps=reps)
    qc.append(ansatz, range(num_qubits))
    sampler = Sampler()
    all_params = qc.parameters
    weight_params = list(all_params - set(input_params))
    qnn = SamplerQNN(circuit=qc,
                     input_params=input_params,
                     weight_params=weight_params,
                     sampler=sampler)
    return qnn, weight_params

def quantum_score_fn(x, weights, qnn):
    x = np.array(x).reshape(1,-1)
    probs = qnn.forward(x, weights)
    prob_000 = probs[0][0]
    return 1 - prob_000

def train_qae(X, qnn, weight_params, maxiter=15):
    init_weights = np.random.uniform(0, 2*np.pi, len(weight_params))
    def objective(weights):
        return np.mean([quantum_score_fn(x, weights, qnn) for x in X])
    res = minimize(objective, init_weights, method='COBYLA', options={'maxiter': maxiter})
    return res.x

# -------------------------------
# Compute anomaly scores (combined)
# -------------------------------
def compute_anomaly_scores(df, percentile_threshold=92, weight_mock=0.7, weight_qiskit=0.3):
    X_all = df[['PC1','PC2','PC3']].values
    
    if 'Class' in df.columns:
        X_train = X_all[df['Class']==0]
    else:
        X_train = X_all

    # Subsample for faster training
    if len(X_train) > 200:
        idx = np.random.choice(len(X_train), 200, replace=False)
        X_train = X_train[idx]

    # Mock QAE
    opt_weights_mock = train_mock_qae(X_train)
    reconstructed = quantum_reconstruct(opt_weights_mock)
    scores_mock = np.mean((X_all - reconstructed)**2, axis=1)

    # Qiskit QAE
    try:
        qnn, weight_params = build_qae_qnn()
        trained_weights = train_qae(X_train, qnn, weight_params)
        scores_qiskit = np.array([quantum_score_fn(x, trained_weights, qnn) for x in X_all])
    except Exception as e:
        st.warning(f"Qiskit QAE failed: {e}")
        scores_qiskit = np.zeros_like(scores_mock)

    # Normalize and combine
    scores_mock = (scores_mock - np.min(scores_mock)) / (np.max(scores_mock) - np.min(scores_mock))
    scores_qiskit = (scores_qiskit - np.min(scores_qiskit)) / (np.max(scores_qiskit) - np.min(scores_qiskit))
    combined_scores = weight_mock * scores_mock + weight_qiskit * scores_qiskit
    df['quantum_score'] = combined_scores

    # Anomaly threshold
    threshold = np.percentile(combined_scores, percentile_threshold)
    df['is_anomaly'] = combined_scores > threshold

    # Accuracy if Class exists
    if 'Class' in df.columns:
        df['predicted_class'] = df['is_anomaly'].astype(int)
        accuracy = accuracy_score(df['Class'], df['predicted_class'])
    else:
        accuracy = None

    return df, accuracy

# -------------------------------
# File upload
# -------------------------------
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")

    df = compute_pca_if_missing(df)

    st.info("Running Hybrid Quantum Autoencoder (Mock + Qiskit)...")
    df, accuracy = compute_anomaly_scores(df, percentile_threshold=92)
    st.success("Hybrid Quantum Autoencoder completed!")

    if accuracy is not None:
        st.subheader(f"Accuracy on labeled data: {accuracy*100:.2f}%")

    # Highlight top anomalies
    df_sorted = df.sort_values('quantum_score', ascending=False)
    top_anomalies = df_sorted[df_sorted['is_anomaly']]

    def highlight_anomaly(row):
        color = 'background-color: red' if row['is_anomaly'] else ''
        return [color]*len(row)

    st.subheader("All Transactions (Top anomalies highlighted in red)")
    st.dataframe(df_sorted.style.apply(highlight_anomaly, axis=1))

    st.subheader("Top Anomalous Transactions")
    display_cols = ['Amount','oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest','Class','quantum_score','is_anomaly']
    existing_cols = [col for col in display_cols if col in df.columns]
    st.dataframe(top_anomalies[existing_cols])

    st.subheader("Anomaly Score Distribution")
    plt.figure(figsize=(10,5))
    sns.histplot(df['quantum_score'], bins=50, kde=True, color='red')
    st.pyplot(plt)

    st.subheader("3D PCA Scatter Plot (colored by quantum_score)")
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(df['PC1'], df['PC2'], df['PC3'], c=df['quantum_score'], cmap='coolwarm')
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_zlabel('PC3')
    plt.colorbar(sc, label='Combined Quantum Score')
    st.pyplot(fig)

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download CSV with Quantum Scores & Anomaly Flag",
        data=csv,
        file_name='hybrid_quantum_anomaly_scores.csv',
        mime='text/csv'
    )
