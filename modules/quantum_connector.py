"""
QUASAR - IBM Quantum Connector Module

This module handles connection to IBM Quantum Platform, circuit creation,
execution on real hardware (or simulators), and result visualization.
"""

import os
import matplotlib.pyplot as plt
import numpy as np

# Qiskit Imports
from qiskit import QuantumCircuit
from qiskit.visualization import plot_histogram
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_aer import AerSimulator
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

def connect_and_run(api_token=None):
    """
    Connects to IBM Quantum, creates a Bell State circuit, and runs it.
    Falls back to local AerSimulator if no token is provided.

    Args:
        api_token (str): IBM Quantum API Token.

    Returns:
        dict: Counts of the measurement results (e.g., {'00': 512, '11': 512}).
    """
    print("\n[Quantum] Initializing Quantum Circuit (Bell State)...")
    
    # 1. Create a Quantum Circuit
    # Bell State: |00> + |11>
    qc = QuantumCircuit(2)
    qc.h(0)          # Hadamard gate on qubit 0
    qc.cx(0, 1)      # CNOT gate (control=0, target=1)
    qc.measure_all() # Measure all qubits

    print("[Quantum] Circuit created:")
    print(qc)

    # 2. Setup Backend (Real or Simulator)
    service = None
    backend = None
    use_cloud_sampler = False

    if api_token:
        try:
            print(f"[Quantum] Authenticating with IBM Quantum (Token: {api_token[:4]}...)...")
            # Save account if not already saved (optional, but good for persistence)
            # QiskitRuntimeService.save_account(channel="ibm_quantum", token=api_token, overwrite=True)
            
            service = QiskitRuntimeService(channel="ibm_quantum", token=api_token)
            
            # Find the least busy operational backend
            print("[Quantum] Select least busy backend...")
            backend = service.least_busy(simulator=False, operational=True)
            print(f"[Quantum] Usage backend: {backend.name}")
            use_cloud_sampler = True
            
        except Exception as e:
            print(f"[Quantum] Warning: Connection failed ({e}). Falling back to local simulator.")
            backend = None

    if backend is None:
        print("[Quantum] Using Local Aer Simulator.")
        backend = AerSimulator()
        use_cloud_sampler = False

    # 3. Transpile & Run
    print(f"[Quantum] Transpiling for backend: {backend.name if hasattr(backend, 'name') else 'AerSimulator'}")
    
    # Transpilation
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_circuit = pm.run(qc)
    
    # Execution
    print("[Quantum] Submitting job...")
    
    try:
        if use_cloud_sampler:
            # Cloud Execution (Qiskit Runtime)
            # SamplerV2 initialized with mode=backend
            sampler = Sampler(mode=backend)
            job = sampler.run([isa_circuit])
            print(f"[Quantum] Job ID: {job.job_id()}")
            result = job.result()
        else:
            # Local Execution (Aer / Statevector)
            # Use StatevectorSampler or Aer's Sampler. 
            # For AerSimulator backend, we can use built-in run or Primitives.
            # To stay consistent with V2 primitives:
            from qiskit.primitives import StatevectorSampler
            sampler = StatevectorSampler()
            # StatevectorSampler runs on 'pubs' (Primitive Unified Blocs)
            # For local StatevectorSampler, we don't strictly need transpilation to ISA if it's simple, 
            # but it's good practice.
            job = sampler.run([isa_circuit])
            result = job.result()

        # 4. Extract Counts
        # PubResult -> DataBin -> BitArray -> Counts
        pub_result = result[0] 
        counts = pub_result.data.meas.get_counts()
        
        print(f"[Quantum] Results: {counts}")
        return counts

    except Exception as e:
        print(f"[Quantum] Execution Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def plot_results(counts, output_path):
    """
    Plots the measurement counts as a histogram and saves to file.

    Args:
        counts (dict): Measurement counts.
        output_path (str): Path to save the image.
    """
    print(f"[Quantum] Generating histogram at {output_path}...")
    
    # Use Matplotlib directly for better control or Qiskit's plot_histogram
    # Qiskit's plot_histogram returns a matplotlib figure
    fig = plot_histogram(counts, title="Quantum Circuit Results (Bell State)")
    
    # Save
    fig.savefig(output_path)
    plt.close(fig)
    print("[Quantum] Plot saved.")
