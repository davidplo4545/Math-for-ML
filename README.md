# First Integrals Discovery with Symbolic Transformers

**Master's Project: ML for Math and Math for ML**

This project applies the methodology from Meta AI's paper "Global Lyapunov functions: a long-standing open problem in mathematics, with symbolic transformers" to discover **first integrals** (conserved quantities) of dynamical systems.

---

## Problem Statement

Given a dynamical system:

```
dx/dt = f(x)
```

Find a **first integral** I(x) such that:

```
dI/dt = ∇I · f = 0
```

This means I(x) remains constant along system trajectories.

### Examples

**Harmonic Oscillator:**
```
dx0/dt = x1
dx1/dt = -x0
```
First Integral: `I = x0² + x1²` (energy conservation)

**General Case:**
For any system with a first integral, we can verify:
- Symbolically: simplify(∇I · f) = 0
- Numerically: |∇I · f| < ε at sample points

---

## Project Structure

```
first_integrals_project/
├── data_generation.py      # Generate training data (backward method)
├── verification.py          # Verify discovered integrals
├── train.py                 # Training script (requires PyTorch)
├── inference.py             # Inference with beam search
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

---

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
numpy>=1.24.0
sympy>=1.12
torch>=2.0.0
tqdm>=4.65.0
```

---

## Usage

### 1. Generate Training Data

```bash
# Generate backward dataset (100K examples)
python data_generation.py
```

**Output:**
- `first_integrals_train.json` (100K examples)
- `first_integrals_val.json` (5K examples)

**Key Feature:** Uses backward generation
- Sample first integral I(x)
- Compute ∇I
- Generate f orthogonal to ∇I (so ∇I · f = 0)
- Generate 5 systems per integral (paper's innovation!)

### 2. Verify Dataset Quality

```bash
python verification.py first_integrals_train.json
```

This checks all examples satisfy dI/dt = 0.

### 3. Train Model

```bash
python train.py --config config.json
```

**Model Architecture (from paper):**
- 6 encoder layers, 6 decoder layers
- Embedding dim: 512
- Attention heads: 8
- Feed-forward dim: 2048
- **Parameters:** ~50-100M (trainable on single GPU)

**Training (from paper):**
- Optimizer: Adam (lr=1e-4)
- Schedule: Inverse sqrt with 10K warmup
- Batch size: 16
- Epochs: 3-4
- **Training time:** 12-20 hours on V100/A100

### 4. Inference (Discovery)

```bash
python inference.py --checkpoint model.pt --system "x1,-x0" --beam_size 50
```

**Beam Search (paper uses beam=50 for best results):**
- Generates 50 candidate integrals
- Verifies each candidate
- Returns first valid integral

---

## Key Methodology (From Paper)

### Backward Generation

**Problem:** How to generate training data when no general solver exists?

**Solution:** Sample from solutions, not problems!

1. **Sample** first integral I(x) (e.g., quadratic form)
2. **Compute** gradient ∇I = [∂I/∂x0, ∂I/∂x1, ...]
3. **Build** orthogonal hyperplane H = {v : v · ∇I = 0}
4. **Generate** system f as linear combination of vectors in H
5. **Simplify** to hide generation pattern (critical!)

**Key insight:** Don't use Gram-Schmidt! It leaks 1/||∇I|| patterns.

### Multi-System Generation

Generate **5 systems per integral** (paper's innovation):
- All share the same hidden quantity (the integral)
- Helps model learn what's conserved across different dynamics
- Significantly improves OOD generalization

### Verification

**Symbolic (SymPy):**
```python
dI_dt = sum(diff(I, xi) * fi for xi, fi in zip(vars, system))
is_valid = simplify(dI_dt) == 0
```

**Numerical (robust to float errors):**
```python
for point in random_points:
    error = |dI_dt.subs(point)|
    is_valid = (error < 1e-6)
```

---

## Expected Results

Based on paper's Lyapunov experiments:

### In-Domain Accuracy
- Backward test set: **99-100%** ✓
- Shows model can learn the problem

### Out-of-Distribution
- Forward test set: **73-75%** ✓
- Shows model generalizes, not just memorizing

### Discovery ("Into the Wild")
- Random polynomial systems: **10-12%** ✓
- Compare to baseline solvers: **1-2%**
- **5-10× better than state-of-the-art!**

### Priming (Key Innovation)
Add just **300 forward examples** (0.03% of 1M dataset):
- OOD accuracy: 73% → **84%** (+11%)
- Discovery rate: 10% → **12%** (+2%)

---

## Computational Requirements

### Data Generation
- **CPU:** 10-50 minutes for 100K examples
- **Memory:** <2GB
- Highly parallelizable

### Training
- **GPU:** 1× V100 (32GB) or A100
- Can run on consumer GPUs (RTX 3080/4090 with 16-24GB)
- **Time:** 12-20 hours for 3 epochs
- **Checkpoints:** ~500MB per epoch

### Inference
- **GPU:** Any modern GPU
- **Time:** 1-10 seconds per system (beam=50)
- Can run on CPU (slower)

---

## Project Timeline (4-6 weeks)

**Week 1-2:** Data generation + verification
- Implement backward generation
- Generate 100K training examples
- Verify dataset quality

**Week 3-4:** Model training
- Implement transformer architecture
- Train on backward dataset
- Evaluate OOD performance

**Week 5:** Discovery experiments
- Generate random test systems
- Run beam search
- Compare to baselines (if available)

**Week 6:** Analysis + presentation
- Document findings
- Create visualizations
- Prepare presentation

---

## Evaluation Metrics

1. **In-domain accuracy:** % correct on held-out backward set
2. **OOD accuracy:** % correct on forward/different distribution
3. **Discovery rate:** % of random systems solved
4. **Verification rate:** % of predictions that pass verification
5. **Beam analysis:** How many candidates needed?

---

## Known Limitations

1. **Small systems only:** 2-3 equations (computational constraints)
2. **Polynomial focus:** Non-polynomial harder to verify
3. **Discovery rate modest:** 10-12% (but still 5-10× better than baselines!)
4. **Black box:** Can't explain why model finds integral

---

## Extensions & Future Work

1. **Hamiltonian systems:** Find H(q,p) from dynamics
2. **Symmetries:** Discover conserved quantities from Noether's theorem
3. **Larger systems:** Scale to 5-10 equations
4. **Non-polynomial:** Trigonometric, exponential functions
5. **Expert iteration:** Use discovered integrals to retrain

---

## References

1. Alfarano, Charton, Hayat (2024). "Global Lyapunov functions: a long-standing open problem in mathematics, with symbolic transformers." NeurIPS 2024.

2. Noether (1918). "Invariante Variationsprobleme."

3. Arnold (1989). "Mathematical Methods of Classical Mechanics."

4. Khalil (1992). "Nonlinear Systems."

---

## Citation

If you use this code or methodology:

```bibtex
@misc{firstintegrals2024,
  title={First Integrals Discovery with Symbolic Transformers},
  author={[Your Name]},
  year={2024},
  note={Master's Project: ML for Math and Math for ML}
}
```

---

## License

MIT License (or your choice)

---

## Contact

[Your Name]  
[Your Email]  
[Your Institution]

---

**Note:** This is a demonstration project based on academic research. For production use, extensive testing and validation required.
