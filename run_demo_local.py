import subprocess
import sys


def run(cmd):
    print("\nRunning:", " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    run([sys.executable, "src/infer_local.py"])
    run([sys.executable, "src/evaluate_local.py"])
    run([sys.executable, "src/diff3ds_visual_demo.py"])

    print("\nDemo completed successfully.")
    print("Check the outputs/ folder.")


if __name__ == "__main__":
    main()