"""One-shot local setup. Run this once after unzipping and before deploying.

    python setup.py

It checks every required file is present, confirms your .env has a key, builds the Chroma
store, runs calibration and tells you the exact ABSTAIN_FLOOR to paste back. If anything is
missing it stops with a specific message rather than failing halfway through a build.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REQUIRED = [
    "_bootstrap.py", "01_documents.py", "02_preprocessing.py", "03_chunking.py",
    "04_vector_representation.py", "05_create_chroma_store.py", "06_retrieve_context.py",
    "07_prompting.py", "08_memory.py", "09_assistant.py", "streamlit_app.py",
    "calibrate.py", "requirements.txt", ".env.example", ".gitignore",
    "eval/negatives.txt", "eval/generate_splits.py", "eval/export_ground_truth.py",
    "eval/generate_negative_ground_truth.py",
]


def step(msg):
    print("\n" + "=" * 60 + f"\n{msg}\n" + "=" * 60)


def main():
    step("1/5  checking files")
    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    if missing:
        print("MISSING - download these before continuing:")
        for m in missing:
            print("   -", m)
        sys.exit(1)
    print(f"all {len(REQUIRED)} required files present")

    csvs = list((ROOT / "data").glob("*.csv")) if (ROOT / "data").exists() else []
    if not csvs:
        print("\nMISSING: put the Bitext CSV in data/ before building the store.")
        sys.exit(1)
    print(f"dataset: {csvs[0].name}")

    step("2/5  checking .env")
    env = ROOT / ".env"
    if not env.exists():
        print("No .env found. Copy .env.example to .env and paste your GROQ_API_KEY, "
              "then run this again.")
        sys.exit(1)
    body = env.read_text(encoding="utf-8")
    if "GROQ_API_KEY=" not in body or not body.split("GROQ_API_KEY=")[1].splitlines()[0].strip():
        print("GROQ_API_KEY is empty in .env. Fill it in and run this again.")
        sys.exit(1)
    print(".env has a key")

    step("3/5  installing requirements")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                   check=True)

    step("4/7  validating the corpus/dev/test split")
    # This has to happen before the build: 01_documents.py reads only the rows labelled
    # `corpus`, and building from the full CSV would put held-out answers in the index.
    split_args = ["--force"] if not (ROOT / "eval" / "splits.jsonl").exists() else []
    subprocess.run([sys.executable, "eval/generate_splits.py"] + split_args, check=True)

    step("5/7  building the vector store  (downloads models on first run, 10-20 min on CPU)")
    subprocess.run([sys.executable, "05_create_chroma_store.py", "--reset"], check=True)

    step("6/7  exporting ground truth for the rebuilt corpus")
    subprocess.run([sys.executable, "eval/export_ground_truth.py"], check=True)
    subprocess.run([sys.executable, "eval/generate_negative_ground_truth.py"], check=True)

    step("7/7  calibrating the abstention gate on the dev split")
    subprocess.run([sys.executable, "calibrate.py"], check=True)

    step("done")
    print("calibrate.py has already written ABSTAIN_FLOOR into .env. Then:")
    print("   streamlit run streamlit_app.py")
    print("\nTo reproduce the full evaluation:")
    print("   python eval/run_ground_truth_pipeline.py --all")
    print("\nTo deploy: commit everything INCLUDING chroma_db/, push to GitHub,")
    print("then deploy on share.streamlit.io (branch 'main', secrets: GROQ_API_KEY + ABSTAIN_FLOOR).")


if __name__ == "__main__":
    main()
