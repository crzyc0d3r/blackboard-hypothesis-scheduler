"""Compare greedy token selection with evidence-driven interpretation."""
import argparse
from .control import Controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=12)
    args = parser.parse_args()
    if args.budget < 0:
        parser.error("budget must be nonnegative")
    tokens = [{"pair": 0.57, "pear": 0.43}, {"tree": 0.96}]
    print("Greedy:", " ".join(max(row, key=row.get) for row in tokens))
    control = Controller()
    for i, alternatives in enumerate(tokens):
        for label, confidence in alternatives.items():
            control.observe(i, label, confidence)
    stop, result = control.run(args.budget)
    for source, h, rating in control.trace:
        print(f"{source:8} {h.key[2]:12} confidence={h.confidence:.3f} score={rating:.3f}")
    print("Stop:", stop, "| reading:", result.key[2] if result else "unresolved")


if __name__ == "__main__":
    main()
