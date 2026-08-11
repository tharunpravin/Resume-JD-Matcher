import sys

def check_setup():
    print("Checking Resume-JD Matcher setup...\n")

    passed = True
    spacy_ok = False

    # Check spacy
    try:
        import spacy
        spacy_ok = True
        print("[PASS] spacy is installed")
    except ImportError:
        print("[FAIL] spacy is missing. Run: pip install -r requirements.txt")
        passed = False

    # Check sentence-transformers
    try:
        import sentence_transformers  # noqa: F401
        print("[PASS] sentence-transformers is installed")
    except ImportError:
        print("[FAIL] sentence-transformers is missing. Run: pip install -r requirements.txt")
        passed = False

    # Check spaCy model (only if spacy itself loaded)
    if spacy_ok:
        import spacy as _spacy
        if _spacy.util.is_package("en_core_web_sm"):
            print("[PASS] en_core_web_sm model is installed")
        else:
            print("[FAIL] en_core_web_sm model is missing. Run: python -m spacy download en_core_web_sm")
            passed = False
    else:
        print("[SKIP] en_core_web_sm check skipped (spacy not installed)")

    print()
    if passed:
        print("All checks passed! Run the app with: streamlit run app.py")
        sys.exit(0)
    else:
        print("Fix the issues above, then try again.")
        sys.exit(1)

if __name__ == "__main__":
    check_setup()

