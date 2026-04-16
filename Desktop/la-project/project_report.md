# Face Recognition using Eigenfaces
### Linear Algebra Mini-Project — Report

---

## 1. Introduction

**Eigenfaces** is a classic technique that applies **Principal Component Analysis (PCA)** to recognize human faces. It was introduced by Turk & Pentland (1991) and remains one of the clearest examples of how Linear Algebra directly powers computer vision.

The core insight: rather than comparing raw pixel values (which are very high-dimensional and noisy), we **project every face into a compact subspace** defined by the most important **eigenvectors** of the face dataset. Recognition then becomes a simple nearest-neighbour search in this low-dimensional space.

---

## 2. Dataset

| Property | Value |
|---|---|
| Dataset | **Olivetti Faces** (AT&T) |
| Images | 400 grayscale images |
| Subjects | 40 people × 10 images each |
| Resolution | 64 × 64 pixels |
| Vector dimension | **d = 4096** |

Each image is pre-aligned and set to identical size, making it ready for the mathematical pipeline.

---

## 3. Step-by-step Pipeline

### Step 1 — Matrix Representation of Image Data

**What we do:**
Each 64×64 pixel image is **flattened** into a single column vector of length **d = 4096**. All N images become the columns of matrix **A**:

$$A \in \mathbb{R}^{d \times N} \quad (4096 \times 400)$$

**Linear Algebra connection:**
- Each image is a **point in ℝ^4096** — a high-dimensional vector space.
- The set of all face images forms a **subspace** of this enormous space; in practice, faces cluster near a low-dimensional "face manifold".
- **Vector space** concept: images satisfy closure under addition and scalar multiplication.

---

### Step 2 — Mean Centering

**What we do:**
Compute the **mean face** vector (the average of all columns), then subtract it from every column:

$$\boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^N \mathbf{a}_i \qquad \tilde{A} = A - \boldsymbol{\mu}\mathbf{1}^T$$

**Linear Algebra connection:**
- This **translates the origin** of our coordinate system to the centroid of the data cloud.
- Without mean centering, the covariance matrix would capture the mean itself as a spurious principal component — not the *variation* among faces.
- The mean face is the **orthogonal projection** of all face vectors onto the direction of the all-ones vector.

---

### Step 3 — Covariance Matrix Computation (Snapshots Method)

**The naive approach:**
The true covariance is $C = \frac{1}{N}\tilde{A}\tilde{A}^T$ — a **4096 × 4096** matrix. That is 16.7 million entries. Impractical.

**The Snapshots trick:**
Instead, compute the surrogate **L = \frac{1}{N}\tilde{A}^T\tilde{A}** of shape **N × N** (400 × 400).

**Why it works (the key eigenvalue identity):**
If $\mathbf{v}$ is an eigenvector of $L$ with eigenvalue $\lambda$, then $\mathbf{u} = \tilde{A}\mathbf{v}$ is an eigenvector of $C$ with the **same** eigenvalue $\lambda$:

$$C(\tilde{A}\mathbf{v}) = \frac{1}{N}\tilde{A}\tilde{A}^T(\tilde{A}\mathbf{v}) = \tilde{A}\underbrace{\left[\frac{1}{N}\tilde{A}^T\tilde{A}\right]}_{L}\mathbf{v} = \tilde{A}(\lambda \mathbf{v}) = \lambda(\tilde{A}\mathbf{v})$$

**Linear Algebra connection:**
- $C$ and $L$ share non-zero eigenvalues — this is a fundamental result in **spectral theory**.
- The covariance matrix captures the **directions of maximum variance** in the data.

---

### Step 4 — Eigenvalues and Eigenvectors (Eigenfaces)

**What we do:**
Solve $L\mathbf{v}_i = \lambda_i \mathbf{v}_i$ for the surrogate matrix, then project back:

$$\mathbf{u}_i = \tilde{A}\mathbf{v}_i \quad \text{(pixel-space eigenvector)} \qquad \hat{\mathbf{u}}_i = \frac{\mathbf{u}_i}{\|\mathbf{u}_i\|}$$

The $\hat{\mathbf{u}}_i$ vectors are the **Eigenfaces** — they look like eerie ghostly faces and represent the **principal directions** of variation across the original images.

**Linear Algebra connection:**

| Concept | Role in Eigenfaces |
|---|---|
| **Eigenvalue** $\lambda_i$ | Amount of facial variation that eigenface $i$ captures |
| **Eigenvector** $\hat{\mathbf{u}}_i$ | A "ghostly face image" — a principal direction |
| **Orthogonality** | $\hat{\mathbf{u}}_i \cdot \hat{\mathbf{u}}_j = \delta_{ij}$ — all eigenfaces are mutually perpendicular |
| **Orthonormal basis** | The top-K eigenfaces $\{\hat{\mathbf{u}}_1, \ldots, \hat{\mathbf{u}}_K\}$ form a new basis for "face space" |

---

### Step 5 — Dimensionality Reduction (Selecting Top-K Eigenfaces)

**What we do:**
Sort eigenvalues in descending order. Keep only the **K largest eigenvectors** to form the reduced basis matrix:

$$U_K = [\hat{\mathbf{u}}_1 \; \hat{\mathbf{u}}_2 \; \cdots \; \hat{\mathbf{u}}_K] \in \mathbb{R}^{d \times K}$$

**Linear Algebra connection:**
- Larger eigenvalue → direction explains more data variance → more "important" for recognition.
- We exploit the **spectral theorem**: the top eigenvectors are the **optimal** low-dimensional basis in the least-squares sense.
- This is exactly PCA: we pick the **K best basis vectors** and discard the rest (noise).
- Typical choice: K ≈ 50–100 captures 90%+ of facial variance.

---

### Step 6 — Projection into Eigenface Space

**What we do:**
**Change of basis** — express every (centered) face in the new eigenface coordinate system:

$$\mathbf{w}_i = U_K^T \tilde{\mathbf{a}}_i \in \mathbb{R}^K$$

All N training faces in matrix form:

$$W = U_K^T \tilde{A} \in \mathbb{R}^{K \times N}$$

Each column of $W$ is the **face descriptor** — a compact K-dimensional fingerprint of a face.

For a new test image: $\mathbf{w}_{test} = U_K^T (\mathbf{a}_{test} - \boldsymbol{\mu})$

**Linear Algebra connection:**
- $U_K^T$ is a **linear transformation** (matrix multiplication = change of basis).
- This is the **analysis formula**: decompose a face in terms of the eigenface basis.
- **Reconstruction** (synthesis): $\hat{\mathbf{a}} = \boldsymbol{\mu} + U_K\mathbf{w}$ recovers an approximation of the original face.
- The reconstruction residual $\|\mathbf{a} - \hat{\mathbf{a}}\|$ measures how "face-like" a query image is.

---

### Step 7 — Recognition using Euclidean Distance

**What we do:**
For each test face descriptor $\mathbf{w}_{test}$, compute the **Euclidean distance** to every training descriptor $\mathbf{w}_i^{(train)}$ and predict the class with minimum distance:

$$\text{pred} = \arg\min_{i} \; \|\mathbf{w}_{test} - \mathbf{w}_i^{(train)}\|_2$$

**Linear Algebra connection:**
- Euclidean distance = **L2 norm** of the difference vector: $\|\mathbf{a} - \mathbf{b}\| = \sqrt{(\mathbf{a}-\mathbf{b})^T(\mathbf{a}-\mathbf{b})}$
- Because the eigenfaces form an **orthonormal basis**, inner products and distances are preserved under projection (Parseval's theorem / isometry).
- This guarantees the distance in eigenface space faithfully reflects similarity in pixel space.

---

## 4. How to Run the Code

### Prerequisites
```bash
# Install dependencies (if not already installed)
pip install numpy matplotlib scikit-learn
```

### Execute
```bash
# From the project directory
cd /home/hemant/Desktop/la-project
python3 eigenfaces.py
```

### Expected Console Output
```
★★★★★ Face Recognition using Eigenfaces ★★★★★

STEP 1: Loading Dataset & Building Image Matrix
   Images loaded      : 400
   Image size         : 64×64 pixels
   Vector dimension   : d = 4096
   Image matrix shape : (4096, 400)

STEP 2: Mean Centering
   ...

STEP 7: Face Recognition (Euclidean Distance NN)
   Test images   : 80
   Correct       : ~70–78
   Accuracy      : ~88–95%

SUMMARY
   Eigenfaces K  = 50
   Variance      ≈ 91% explained
   Accuracy      ≈ 90%+
```

### Plots Generated
| File | Description |
|---|---|
| `eigenfaces_basis.png` | Mean face + first 10 eigenfaces (ghostly face images) |
| `variance_explained.png` | Scree plot — eigenvalue magnitudes & cumulative variance |
| `recognition_results.png` | 8 test faces with matched training face and reconstruction |

---

## 5. Expected Output and Interpretation

### 5.1 Mean Face
The mean face looks like a blurry generic human. It is the origin of the eigenface coordinate system. Every real face is described as *displacement from this mean*.

### 5.2 Eigenfaces
The top eigenfaces capture broad lighting & shape variations (eigenface 1 often captures overall brightness). Later eigenfaces capture finer details (eye shape, nose width, etc.). They look like ghostly faces — hence the term *Eigenfaces*.

### 5.3 Scree Plot
The steep decline after the first few eigenvalues confirms that most facial information is concentrated in a low-dimensional subspace. Beyond K ≈ 80, additional eigenfaces contribute very little.

### 5.4 Recognition Accuracy
With **K = 50** eigenfaces, typical accuracy on Olivetti is **88–96%**. This demonstrates that even a 50-dimensional representation of a 4096-dimensional image is sufficient for robust face recognition.

### 5.5 Reconstruction
The reconstructed face ($\hat{\mathbf{a}} = \boldsymbol{\mu} + U_K\mathbf{w}$) appears slightly blurry because some high-frequency details are discarded — the truncation to K components acts as a low-pass filter. Increasing K improves reconstruction quality at the cost of higher dimensionality.

---

## 6. Viva Q&A Preparation

| Question | Key Answer |
|---|---|
| Why do we subtract the mean face? | To center the data at the origin, so the covariance captures *variance* (not the mean direction). |
| Why use Ãᵀ Ã instead of Ã Ãᵀ? | Computational efficiency: N×N instead of d×d. The eigenvalues are identical (spectral theorem). |
| What do eigenvalues represent? | Amount of variance (spread) in the corresponding eigenvector direction. |
| What is the eigenface subspace? | The span of the top-K eigenvectors — a K-dimensional linear subspace of ℝ^d. |
| Why does Euclidean distance work? | Orthonormality of eigenfaces preserves distances; nearby points in eigenface space are genuinely similar faces. |
| What is the limitation? | Sensitive to lighting, pose changes outside training set. Non-linear variations need methods like Fisherfaces or deep learning. |

---

## 7. Linear Algebra Concept Map

```
High-dimensional space ℝ^4096
       │
       ▼
  Matrix A (image vectors stacked as columns)
       │
       ▼  Subtract mean μ
  Centered matrix Ã
       │
       ▼  Compute covariance L = ÃᵀÃ / N
  Surrogate matrix L
       │
       ▼  Eigendecomposition  Lv = λv
  Eigenvalues λ₁ ≥ λ₂ ≥ … ≥ λ_N
  Eigenvectors v₁, v₂, …, v_N
       │
       ▼  Back-project u_i = Ã v_i, normalise
  EIGENFACES  û₁, û₂, …, û_K
       │
       ▼  Change of basis  W = Uₖᵀ Ã
  Low-dimensional face descriptors  ℝ^K
       │
       ▼  Euclidean distance classifier
  RECOGNISED IDENTITY
```

---

*Project by: [Your Name] | Linear Algebra Mini-Project | 2026*
