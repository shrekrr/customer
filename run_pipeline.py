import os
import subprocess
import argparse
from pathlib import Path
import sys

# Ordered list of notebooks based on README.md instructions
NOTEBOOKS_TO_RUN = [
    "01_data_generation.ipynb",
    "02_eda_and_funnel_analysis.ipynb",
    "03_ml_dropoff_predictor.ipynb",
    "04_ab_test_simulation.ipynb",
    "05_cohort_and_rfm_analysis.ipynb",
    "06_plotly_dashboard.ipynb",
    "07_model_scoring_pipeline.ipynb",
    "08_user_clustering.ipynb",
]

def run_notebook(notebook_path: Path):
    """
    Executes a jupyter notebook in place, overriding old outputs with fresh ones.
    """
    print(f"\n{'='*60}")
    print(f"Starting Execution: {notebook_path.name}")
    print(f"{'='*60}")
    
    # We use jupyter nbconvert to execute the notebook in place
    command = [
        sys.executable, "-m", "jupyter", "nbconvert", 
        "--to", "notebook", 
        "--execute", 
        "--inplace", 
        str(notebook_path)
    ]
    
    try:
        # Run command and pipe output to terminal continuously
        subprocess.run(command, check=True)
        print(f"[OK] Successfully executed {notebook_path.name}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error executing {notebook_path.name}. Pipeline stopped.")
        print(e)
        return False
    except FileNotFoundError:
        print("[ERROR] 'jupyter nbconvert' command not found. Ensure jupyter is installed and in your PATH.")
        return False

def main():
    parser = argparse.ArgumentParser(description="Run the Customer Journey Analyzer Pipeline Fresh")
    parser.add_argument("--skip-data-gen", action="store_true", 
                        help="Skip 01_data_generation.ipynb if data already exists to save time")
    args = parser.parse_args()

    # Determine project paths
    project_root = Path(__file__).parent
    notebooks_dir = project_root / "notebooks"
    
    if not notebooks_dir.exists():
        print(f"[ERROR] Notebooks directory not found at {notebooks_dir}")
        return
        
    print(f"[INFO] Initializing fresh pipeline run from {notebooks_dir} ...\n")

    for nb_name in NOTEBOOKS_TO_RUN:
        
        # Skip generation logic if requested
        if nb_name == "01_data_generation.ipynb" and args.skip_data_gen:
            print(f"[SKIP] Skipping {nb_name} as --skip-data-gen was provided.")
            continue
            
        nb_path = notebooks_dir / nb_name
        
        if not nb_path.exists():
            print(f"[ERROR] Cannot find notebook: {nb_name} in {notebooks_dir}")
            return
            
        success = run_notebook(nb_path)
        if not success:
            print("\n[STOP] Pipeline halted due to an error.")
            break
            
    print("\n[DONE] Pipeline execution complete.")

if __name__ == "__main__":
    main()
