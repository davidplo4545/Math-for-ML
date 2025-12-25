"""
First Integrals Discovery - Verification Module

Verify discovered first integrals using symbolic and numerical methods.
"""

import sympy as sp
from sympy import symbols, diff, simplify
import random
from typing import List, Tuple, Dict

class FirstIntegralVerifier:
    """Verify first integrals"""

    def __init__(self, n_vars: int):
        self.n_vars = n_vars
        self.vars = symbols(' '.join([f'x{i}' for i in range(n_vars)]))
        if n_vars == 1:
            self.vars = [self.vars]

    def symbolic_verification(self, system_str: List[str], integral_str: str):
        """Verify dI/dt = ∇I · f = 0 symbolically"""
        try:
            f = [sp.sympify(eq) for eq in system_str]
            I = sp.sympify(integral_str)

            gradient = [diff(I, var) for var in self.vars]
            dI_dt = sum(gradient[i] * f[i] for i in range(self.n_vars))
            dI_dt_simplified = simplify(dI_dt)

            if dI_dt_simplified == 0 or dI_dt_simplified.equals(0):
                return True, "Symbolic: PASSED"
            else:
                return False, f"Symbolic: FAILED (dI/dt = {dI_dt_simplified})"

        except Exception as e:
            return False, f"Symbolic: ERROR ({str(e)})"

    def numerical_verification(self, system_str: List[str], integral_str: str, 
                              n_points: int = 100, tolerance: float = 1e-6):
        """Verify conservation numerically"""
        try:
            f = [sp.sympify(eq) for eq in system_str]
            I = sp.sympify(integral_str)

            gradient = [diff(I, var) for var in self.vars]
            dI_dt = sum(gradient[i] * f[i] for i in range(self.n_vars))

            max_error = 0.0
            failed_points = 0

            for _ in range(n_points):
                point = {var: random.uniform(-2, 2) for var in self.vars}

                try:
                    val = abs(float(dI_dt.subs(point)))
                    max_error = max(max_error, val)

                    if val > tolerance:
                        failed_points += 1
                except:
                    continue

            if failed_points == 0:
                return True, f"Numerical: PASSED (max error: {max_error:.2e})"
            else:
                return False, f"Numerical: FAILED ({failed_points}/{n_points} points)"

        except Exception as e:
            return False, f"Numerical: ERROR ({str(e)})"

    def verify(self, system_str: List[str], integral_str: str) -> Dict:
        """Complete verification"""
        symbolic_valid, symbolic_msg = self.symbolic_verification(system_str, integral_str)
        numerical_valid, numerical_msg = self.numerical_verification(system_str, integral_str)

        return {
            'symbolic_valid': symbolic_valid,
            'symbolic_message': symbolic_msg,
            'numerical_valid': numerical_valid,
            'numerical_message': numerical_msg,
            'overall_valid': symbolic_valid or numerical_valid
        }


def evaluate_dataset(dataset_file: str, n_vars: int = 2):
    """Evaluate a dataset"""
    import json

    verifier = FirstIntegralVerifier(n_vars)

    with open(dataset_file, 'r') as f:
        data = json.load(f)

    print(f"\nEvaluating {len(data)} examples from {dataset_file}...")

    valid_count = 0
    for i, example in enumerate(data):
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i + 1}/{len(data)}")

        result = verifier.verify(example['system'], example['integral'])
        if result['overall_valid']:
            valid_count += 1

    accuracy = 100 * valid_count / len(data)
    print(f"\nResults: {valid_count}/{len(data)} valid ({accuracy:.1f}%)")

    return accuracy


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1:
        dataset_file = sys.argv[1]
        evaluate_dataset(dataset_file)
    else:
        print("Usage: python verification.py <dataset_file>")
