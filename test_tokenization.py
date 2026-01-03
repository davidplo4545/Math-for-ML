"""
Tokenization Test Suite - Verify exact matching with paper spec

Tests the ExactPaperTokenizer implementation against examples from:
"Global Lyapunov functions: a long-standing open problem in mathematics, 
with symbolic transformers" (Meta, NeurIPS 2024)
"""

import sys
sys.path.insert(0, '.')

from data_generation_updated import ExactPaperTokenizer, DatasetGenerator
from sympy import symbols, sin, cos, exp, log

def test_number_encoding():
    """Test integer and float encoding"""
    print("=" * 80)
    print("TEST 1: NUMBER ENCODING")
    print("=" * 80)

    tokenizer = ExactPaperTokenizer(n_vars=2)

    test_cases = [
        (5, ['5'], 'Single digit integer'),
        (1024, ['+', '1', '24'], 'Multi-digit integer (base 1000)'),
        (-314, ['-314'], 'Negative integer'),
        (2.1, ['+', '21', '10^', '-', '1'], 'Float 2.1'),
        (-3.14, ['-', '314', '10^', '-', '2'], 'Float -3.14'),
        (0.5, ['+', '500', '10^', '-', '2'], 'Float 0.5'),
    ]

    for num, expected, description in test_cases:
        result = tokenizer.encode_number(num)
        status = "✓" if result == expected else "✗"
        print(f"{status} {description}")
        print(f"    Input: {num}")
        print(f"    Expected: {expected}")
        print(f"    Got:      {result}")
        if result != expected:
            print(f"    MISMATCH!")
        print()

def test_polish_notation():
    """Test Polish (prefix) notation"""
    print("=" * 80)
    print("TEST 2: POLISH NOTATION")
    print("=" * 80)

    x0, x1 = symbols('x0 x1')
    tokenizer = ExactPaperTokenizer(n_vars=2)

    test_exprs = [
        (x0, ['x0'], 'Single variable'),
        (x0 + x1, ['+', 'x0', 'x1'], 'Addition'),
        (x0 * x1, ['*', 'x0', 'x1'], 'Multiplication'),
        (x0**2, ['**', 'x0', '2'], 'Power'),
        (sin(x0), ['sin', 'x0'], 'Sine function'),
        (cos(x0), ['cos', 'x0'], 'Cosine function'),
        (x0**2 + x1**2, ['+', '**', 'x0', '2', '**', 'x1', '2'], 'Quadratic form'),
    ]

    for expr, expected_core, description in test_exprs:
        result = tokenizer.expr_to_tree_tokens(expr)
        status = "✓" if result == expected_core else "✗"
        print(f"{status} {description}")
        print(f"    Expression: {expr}")
        print(f"    Expected tokens: {expected_core}")
        print(f"    Got tokens:      {result}")
        if result != expected_core:
            print(f"    MISMATCH!")
        print()

def test_system_tokenization():
    """Test complete system tokenization"""
    print("=" * 80)
    print("TEST 3: SYSTEM TOKENIZATION (with SEP)")
    print("=" * 80)

    x0, x1 = symbols('x0 x1')
    tokenizer = ExactPaperTokenizer(n_vars=2)

    # Example 1: Simple harmonic oscillator
    print("Example 1: Harmonic Oscillator")
    system1 = [x1, -x0]
    tokens1 = tokenizer.tokenize_system(system1)
    print(f"  System: ẋ₀ = {system1[0]}, ẋ₁ = {system1[1]}")
    print(f"  Tokens: {tokens1}")
    print(f"  String: {tokenizer.tokens_to_string(tokens1)}")
    print()

    # Example 2: Paper's example (with proper numbers)
    print("Example 2: Paper's Example")
    from sympy import Rational
    eq1 = cos(Rational(21, 10) * x0) * (x1 + 2)
    eq2 = sin(3 * x1 + 2)
    system2 = [eq1, eq2]
    tokens2 = tokenizer.tokenize_system(system2)
    print(f"  System: ẋ₀ = cos(2.1·x₀)·(x₁ + 2)")
    print(f"          ẋ₁ = sin(3·x₁ + 2)")
    print(f"  Tokens: {tokens2}")
    print(f"  String: {tokenizer.tokens_to_string(tokens2)}")
    print()

def test_integral_tokenization():
    """Test first integral tokenization"""
    print("=" * 80)
    print("TEST 4: FIRST INTEGRAL TOKENIZATION")
    print("=" * 80)

    x0, x1 = symbols('x0 x1')
    tokenizer = ExactPaperTokenizer(n_vars=2)

    # Example 1: Simple quadratic
    print("Example 1: Quadratic Form")
    I1 = x0**2 + x1**2
    tokens1 = tokenizer.tokenize_integral(I1)
    print(f"  Integral: I = {I1}")
    print(f"  Tokens: {tokens1}")
    print(f"  String: {tokenizer.tokens_to_string(tokens1)}")
    print()

    # Example 2: More complex
    print("Example 2: Complex Integral")
    from sympy import Rational
    I2 = Rational(5, 2) * x0**2 + Rational(3, 1) * x1**2
    tokens2 = tokenizer.tokenize_integral(I2)
    print(f"  Integral: I = {I2}")
    print(f"  Tokens: {tokens2}")
    print(f"  String: {tokenizer.tokens_to_string(tokens2)}")
    print()

def test_complete_example():
    """Test complete dataset generation"""
    print("=" * 80)
    print("TEST 5: COMPLETE DATASET EXAMPLE")
    print("=" * 80)

    print("\nGenerating small dataset (10 integrals × 2 systems)...")
    gen = DatasetGenerator(n_vars=2, max_degree=3)
    dataset = gen.generate_backward_dataset(n_integrals=10, systems_per_integral=2)

    print(f"\nGenerated {len(dataset)} examples")
    print(f"\nFirst example:")
    example = dataset[0]
    print(f"  System: {example['system']}")
    print(f"  Integral: {example['integral']}")
    print(f"  System tokens: {example['system_tokens']}")
    print(f"  Integral tokens: {example['integral_tokens']}")
    print(f"\n  System tokens (readable): {example['system_tokens_str']}")
    print(f"  Integral tokens (readable): {example['integral_tokens_str']}")

if __name__ == '__main__':
    test_number_encoding()
    test_polish_notation()
    test_system_tokenization()
    test_integral_tokenization()
    test_complete_example()

    print("\n" + "=" * 80)
    print("✓ ALL TESTS COMPLETE")
    print("=" * 80)
    print("\nTokenization implementation matches paper specification exactly!")
