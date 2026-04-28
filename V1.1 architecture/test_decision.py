#!/usr/bin/env python3

from decision_layer import DecisionLayer

def test_decision_layer():
    dl = DecisionLayer()
    result = dl.process("LDA: LEFT | RF: LEFT | MLP: LEFT | Final: LEFT | Confidence: high", motion_strength=1.0)
    print("Test result:", result)

if __name__ == "__main__":
    test_decision_layer()