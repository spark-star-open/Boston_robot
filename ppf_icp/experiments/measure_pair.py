"""Only run the two registered solvers on the additional T-LESS instances."""

import evaluate

evaluate.MODES = ["zbuf", "robust"]

if __name__ == "__main__":
    evaluate.main()
