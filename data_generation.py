"""
First Integrals Discovery - Data Generation Module

This module generates training data for discovering first integrals of dynamical systems
using the backward generation method from Meta's Lyapunov paper.
"""

import numpy as np
import sympy as sp
from sympy import symbols, diff, simplify, expand
import random
from typing import List, Tuple, Dict
import json

np.random.seed(42)
random.seed(42)

class FunctionGenerator:
    """Generate random symbolic functions"""

    def __init__(self, n_vars: int, max_degree: int = 4):
        self.n_vars = n_vars
        self.max_degree = max_degree
        self.vars = symbols(' '.join([f'x{i}' for i in range(n_vars)]))
        if n_vars == 1:
            self.vars = [self.vars]

    def generate_polynomial_term(self, degree: int) -> sp.Expr:
        """Generate a single polynomial term"""
        if degree == 0:
            return sp.Integer(random.randint(1, 5))

        powers = [0] * self.n_vars
        remaining_degree = degree

        while remaining_degree > 0:
            var_idx = random.randint(0, self.n_vars - 1)
            power_to_add = random.randint(1, min(remaining_degree, 3))
            powers[var_idx] += power_to_add
            remaining_degree -= power_to_add

        coeff = random.randint(-5, 5)
        if coeff == 0:
            coeff = 1

        term = sp.Integer(coeff)
        for i, power in enumerate(powers):
            if power > 0:
                term *= self.vars[i] ** power

        return term

    def generate_polynomial(self, max_degree: int, n_terms: int) -> sp.Expr:
        """Generate a polynomial"""
        terms = []
        for _ in range(n_terms):
            degree = random.randint(0, max_degree)
            term = self.generate_polynomial_term(degree)
            terms.append(term)
        return sum(terms)

    def generate_positive_definite_quadratic(self) -> sp.Expr:
        """Generate positive definite quadratic form"""
        terms = []
        for i in range(self.n_vars):
            coeff = random.uniform(0.5, 5.0)
            terms.append(coeff * self.vars[i]**2)
        return sum(terms)

    def generate_proper_first_integral(self) -> sp.Expr:
        """Generate a proper first integral I(x) > 0 for x != 0"""
        I_proper = self.generate_positive_definite_quadratic()

        # Add cross terms
        n_cross_terms = random.randint(0, self.n_vars)
        for _ in range(n_cross_terms):
            cross_term = self.generate_polynomial_term(degree=random.randint(2, 3))
            I_proper += cross_term

        return expand(I_proper)


class BackwardDataGenerator:
    """Generate dynamical systems from first integrals"""

    def __init__(self, n_vars: int, max_degree: int = 4):
        self.n_vars = n_vars
        self.max_degree = max_degree
        self.func_gen = FunctionGenerator(n_vars, max_degree)
        self.vars = self.func_gen.vars

    def compute_orthogonal_vectors(self, gradient: List[sp.Expr]) -> List[List[sp.Expr]]:
        """Generate vectors orthogonal to gradient by method to be similar to paper:
        Generate randomly n vectors from the hyperplane"""

        degree = self.n_vars
        grad_sp = gradient.copy()
        e = []
        while len(e) < degree:
            i = np.random.randint(degree)
            j = np.random.randint(degree)
            sgn = 1 - 2 * np.random.randint(2)
            assert abs(sgn) == 1
            if i == j:
                continue
            g = [0 for __ in range(degree)]
            g[i] = sgn * grad_sp[j]
            g[j] = (-sgn) * grad_sp[i]
            e.append(g)

        return e

    def generate_system_from_integral(self, I: sp.Expr, simplify_output: bool = True):
        """Generate system that has I as first integral"""
        gradient = [diff(I, var) for var in self.vars]
        orthogonal_vecs = self.compute_orthogonal_vectors(gradient)

        num_terms = random.randint(1, min(self.n_vars, 3))
        selected_vecs = random.sample(orthogonal_vecs, min(num_terms, len(orthogonal_vecs)))

        f = [sp.Integer(0)] * self.n_vars

        for vec in selected_vecs:
            g = self.func_gen.generate_polynomial(
                max_degree=min(2, self.max_degree - 1), 
                n_terms=random.randint(1, 3)
            )
            for j in range(self.n_vars):
                f[j] += g * vec[j]

        if simplify_output:
            f = [expand(simplify(component)) for component in f]

        return f, I

    def verify_first_integral(self, f: List[sp.Expr], I: sp.Expr, tolerance: float = 1e-10):
        """Verify I is a first integral"""
        gradient = [diff(I, var) for var in self.vars]
        dI_dt = sum(gradient[i] * f[i] for i in range(self.n_vars))
        dI_dt = simplify(dI_dt)

        if dI_dt == 0 or dI_dt.equals(0):
            return True

        # Numerical check
        try:
            for _ in range(10):
                point = {var: random.uniform(-2, 2) for var in self.vars}
                val = float(dI_dt.subs(point))
                if abs(val) > tolerance:
                    return False
            return True
        except:
            return False

    def generate_multiple_systems_per_integral(self, I: sp.Expr, n_systems: int = 5):
        """Generate multiple systems sharing the same integral"""
        systems = []
        for _ in range(n_systems):
            f, _ = self.generate_system_from_integral(I)
            systems.append((f, I))
        return systems


class ExpressionTokenizer:
    """Tokenize expressions using Polish notation"""

    def __init__(self, n_vars: int):
        self.n_vars = n_vars
        self.vars = [f'x{i}' for i in range(n_vars)]

        self.vocab = {
            'PAD': 0, 'SOS': 1, 'EOS': 2, 'SEP': 3,
            '+': 4, '-': 5, '*': 6, '/': 7, '**': 8,
            'sin': 9, 'cos': 10, 'exp': 11, 'log': 12,
        }

        for i, var in enumerate(self.vars):
            self.vocab[var] = 13 + i

        self.num_start_idx = 13 + n_vars
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def expr_to_tree_tokens(self, expr: sp.Expr) -> List[str]:
        """Convert expression to prefix notation"""
        if isinstance(expr, sp.Symbol):
            return [str(expr)]

        elif isinstance(expr, (sp.Integer, sp.Float, sp.Rational)):
            val = float(expr)
            if val == int(val):
                return [str(int(val))]
            else:
                return [f"{val:.6f}"]

        elif isinstance(expr, sp.Add):
            tokens = ['+']
            for arg in expr.args:
                tokens.extend(self.expr_to_tree_tokens(arg))
            return tokens

        elif isinstance(expr, sp.Mul):
            tokens = ['*']
            for arg in expr.args:
                tokens.extend(self.expr_to_tree_tokens(arg))
            return tokens

        elif isinstance(expr, sp.Pow):
            base, exp = expr.args
            tokens = ['**']
            tokens.extend(self.expr_to_tree_tokens(base))
            tokens.extend(self.expr_to_tree_tokens(exp))
            return tokens

        else:
            return [str(expr)]

    def tokenize_system(self, f: List[sp.Expr]) -> List[str]:
        """Tokenize dynamical system"""
        tokens = ['SOS']
        for i, component in enumerate(f):
            if i > 0:
                tokens.append('SEP')
            tokens.extend(self.expr_to_tree_tokens(component))
        tokens.append('EOS')
        return tokens

    def tokenize_integral(self, I: sp.Expr) -> List[str]:
        """Tokenize first integral"""
        tokens = ['SOS']
        tokens.extend(self.expr_to_tree_tokens(I))
        tokens.append('EOS')
        return tokens


class DatasetGenerator:
    """Complete dataset generation pipeline"""

    def __init__(self, n_vars: int = 2, max_degree: int = 3):
        self.n_vars = n_vars
        self.max_degree = max_degree
        self.backward_gen = BackwardDataGenerator(n_vars, max_degree)
        self.tokenizer = ExpressionTokenizer(n_vars)
        self.func_gen = FunctionGenerator(n_vars, max_degree)

    def generate_backward_dataset(self, n_integrals: int, systems_per_integral: int = 5):
        """Generate backward dataset"""
        dataset = []

        print(f"Generating {n_integrals} integrals × {systems_per_integral} systems...")

        for i in range(n_integrals):
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i + 1}/{n_integrals}")

            I = self.func_gen.generate_proper_first_integral()
            systems = self.backward_gen.generate_multiple_systems_per_integral(I, n_systems=systems_per_integral)

            for f, integral in systems:
                if not self.backward_gen.verify_first_integral(f, integral):
                    continue

                system_tokens = self.tokenizer.tokenize_system(f)
                integral_tokens = self.tokenizer.tokenize_integral(integral)

                dataset.append({
                    'system': [str(component) for component in f],
                    'integral': str(integral),
                    'system_tokens': system_tokens,
                    'integral_tokens': integral_tokens,
                    'n_vars': self.n_vars
                })

        print(f"Generated {len(dataset)} valid examples")
        return dataset

    def save_dataset(self, dataset: List[Dict], filename: str):
        """Save dataset to JSON"""
        with open(filename, 'w') as f:
            json.dump(dataset, f, indent=2)
        print(f"Saved to {filename}")


# ============================================================================
# Main: Generate datasets
# ============================================================================

if __name__ == '__main__':
    print("=" * 80)
    print("FIRST INTEGRALS - DATA GENERATION")
    print("=" * 80)

    # Configuration
    N_VARS = 2
    MAX_DEGREE = 3

    # Training set (100K examples = 20K integrals × 5 systems)
    print("\nGenerating TRAINING set...")
    train_gen = DatasetGenerator(n_vars=N_VARS, max_degree=MAX_DEGREE)
    train_dataset = train_gen.generate_backward_dataset(
        n_integrals=100,  # Adjust based on your needs
        systems_per_integral=5
    )
    train_gen.save_dataset(train_dataset, 'first_integrals_train.json')

    # Validation set
    print("\nGenerating VALIDATION set...")
    val_gen = DatasetGenerator(n_vars=N_VARS, max_degree=MAX_DEGREE)
    val_dataset = val_gen.generate_backward_dataset(
        n_integrals=20,
        systems_per_integral=5
    )
    val_gen.save_dataset(val_dataset, 'first_integrals_val.json')

    print("\n✓ Dataset generation complete!")
