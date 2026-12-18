import subprocess
import sys


def run_script(script_path):
    print(f"\nRunning: {script_path}")

    subprocess.run(
        [sys.executable, script_path],
        check=True,
    )


if __name__ == "__main__":
    run_script(
        "experiments/02_velocity_analysis/train_straight.py"
    )

    run_script(
        "experiments/02_velocity_analysis/train_polynomial.py"
    )

    run_script(
        "experiments/02_velocity_analysis/evaluate_velocity.py"
    )