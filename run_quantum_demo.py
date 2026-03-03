"""
Standalone script to test IBM Quantum Integration.
Run this to verify that the quantum_connector module works correctly.
"""

import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from modules import quantum_connector
    print("[Test] Module imported successfully.")
except ImportError as e:
    print(f"[Test] Failed to import module: {e}")
    print("Ensure you have installed requirements: pip install -r requirements.txt")
    sys.exit(1)

def main():
    print("--- QUASAR Quantum Demo Test ---")
    
    # Test with no token (Expect Local Simulator)
    print("\n[Test 1] Testing with Local Simulator (No Token)...")
    try:
        counts = quantum_connector.connect_and_run(api_token=None)
        if counts:
            print(f"[Test 1] Success! Counts: {counts}")
            
            output_path = "output/test_quantum_plot.png"
            os.makedirs("output", exist_ok=True)
            quantum_connector.plot_results(counts, output_path)
            
            if os.path.exists(output_path):
                print(f"[Test 1] Plot created at: {output_path}")
            else:
                print(f"[Test 1] Failed to create plot.")
        else:
            print("[Test 1] No counts returned.")
    except Exception as e:
        print(f"[Test 1] Failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
