"""
==========================================================
  TEST SCRIPT  —  Face Recognition using Eigenfaces
  Shows ALL intermediate mathematical data at each step
  Suitable for viva demonstration and report screenshots
==========================================================
  Run:
    source venv/bin/activate
    python3 test_eigenfaces.py
==========================================================
"""

import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

np.set_printoptions(precision=4, suppress=True, linewidth=120)

# ─── CONFIG ───────────────────────────────────────────────
K           = 50       # eigenfaces to keep
TEST_SIZE   = 0.2
RANDOM_STATE = 42


def divider(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ════════════════════════════════════════════════════════════
#  STEP 1 — MATRIX REPRESENTATION
# ════════════════════════════════════════════════════════════
divider("STEP 1: Matrix Representation of Image Data")

data   = fetch_olivetti_faces(shuffle=True, random_state=RANDOM_STATE)
images = data.images          # (400, 64, 64)
labels = data.target
n, h, w = images.shape
d = h * w                     # 4096

# Each image → column vector → pack into matrix A
A = images.reshape(n, d).T    # (4096, 400)

print(f"""
  Total images            : {n}
  Image resolution        : {h} × {w} = {d} pixels
  Matrix A shape          : {A.shape}   (d × N)

  ── Sample: first image vector (first 20 values) ──
  a₁ = {A[:20, 0]}  ...  (4096 values total)

  ── Sample: pixel range ──
  Min pixel value         : {A.min():.4f}
  Max pixel value         : {A.max():.4f}
""")


# ════════════════════════════════════════════════════════════
#  TRAIN / TEST SPLIT
# ════════════════════════════════════════════════════════════
divider("TRAIN / TEST SPLIT")

idx_all = np.arange(n)
idx_train, idx_test, y_train, y_test = train_test_split(
    idx_all, labels, test_size=TEST_SIZE,
    random_state=RANDOM_STATE, stratify=labels)

A_train = A[:, idx_train]     # (4096, 320)
A_test  = A[:, idx_test]      # (4096, 80)

print(f"""
  Training images : {A_train.shape[1]}
  Testing  images : {A_test.shape[1]}
  A_train shape   : {A_train.shape}
  A_test  shape   : {A_test.shape}
  Train labels    : {y_train[:15]}  ...
  Test  labels    : {y_test[:15]}  ...
""")


# ════════════════════════════════════════════════════════════
#  STEP 2 — MEAN CENTERING
# ════════════════════════════════════════════════════════════
divider("STEP 2: Mean Centering")

mean_face = A_train.mean(axis=1, keepdims=True)   # (4096, 1)
A_train_c = A_train - mean_face
A_test_c  = A_test  - mean_face

print(f"""
  Mean face μ shape       : {mean_face.shape}
  μ (first 20 values)     : {mean_face[:20, 0]}

  ── Before centering (image 0) ──
  a₀[:10] = {A_train[:10, 0]}

  ── After centering ──
  ã₀[:10] = {A_train_c[:10, 0]}

  ── Verification: mean of centred data should ≈ 0 ──
  Mean of Ã columns       : {A_train_c.mean(axis=1)[:5]}  ...  (should be ~0)
""")


# ════════════════════════════════════════════════════════════
#  STEP 3 — COVARIANCE MATRIX  (Snapshots Method)
# ════════════════════════════════════════════════════════════
divider("STEP 3: Covariance Matrix (Snapshots Method)")

N_train = A_train_c.shape[1]
L = (A_train_c.T @ A_train_c) / N_train   # (320, 320)

print(f"""
  Full covariance C = (1/N) Ã Ãᵀ  would be : {d} × {d}  = {d*d:,} entries  (HUGE!)
  Surrogate     L = (1/N) Ãᵀ Ã   is        : {L.shape[0]} × {L.shape[1]} = {L.shape[0]*L.shape[1]:,} entries  (manageable)

  ── L (top-left 5×5 corner) ──
{L[:5, :5]}

  ── Properties ──
  L is symmetric?         : {np.allclose(L, L.T)}
  L shape                 : {L.shape}
  L trace (sum of diag)   : {np.trace(L):.4f}
""")


# ════════════════════════════════════════════════════════════
#  STEP 4 — EIGENDECOMPOSITION
# ════════════════════════════════════════════════════════════
divider("STEP 4: Eigenvalues & Eigenvectors (Eigenfaces)")

eigenvalues, eigenvectors = np.linalg.eig(L)
eigenvalues  = eigenvalues.real
eigenvectors = eigenvectors.real

# Sort descending
order        = np.argsort(eigenvalues)[::-1]
eigenvalues  = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

# Back-project to pixel space  u_i = Ã v_i  then normalise
eigenfaces_raw = A_train_c @ eigenvectors
norms          = np.linalg.norm(eigenfaces_raw, axis=0, keepdims=True)
eigenfaces     = eigenfaces_raw / (norms + 1e-10)

# Select top-K
eigenfaces_K  = eigenfaces[:, :K]
eigenvalues_K = eigenvalues[:K]

total_var     = eigenvalues[eigenvalues > 0].sum()
var_explained = eigenvalues_K.sum() / total_var * 100

print(f"""
  Total eigenvalues computed : {len(eigenvalues)}
  Top-K kept                 : {K}

  ── Top 15 Eigenvalues (λ₁ ≥ λ₂ ≥ … ≥ λ₁₅) ──
  {eigenvalues[:15]}

  ── Bottom 5 Eigenvalues (should be ≈ 0) ──
  {eigenvalues[-5:]}

  ── Variance explained ──
  Total variance (Σ λᵢ)     : {total_var:.4f}
  Variance by top-{K}        : {eigenvalues_K.sum():.4f}  ({var_explained:.1f}%)

  ── Cumulative variance for first 10 eigenfaces ──""")

cumulative = np.cumsum(eigenvalues[:10]) / total_var * 100
for i in range(10):
    bar = "█" * int(cumulative[i] / 2)
    print(f"    K={i+1:2d}  λ={eigenvalues[i]:8.4f}  cumul={cumulative[i]:5.1f}%  {bar}")

print(f"""
  ── Eigenface shape ──
  eigenfaces_K  : {eigenfaces_K.shape}  (d × K = {d} × {K})

  ── Orthogonality check (uᵢᵀ uⱼ = δᵢⱼ) ──
  u₁ · u₁ (should=1) : {eigenfaces_K[:, 0] @ eigenfaces_K[:, 0]:.6f}
  u₁ · u₂ (should=0) : {eigenfaces_K[:, 0] @ eigenfaces_K[:, 1]:.6f}
  u₁ · u₃ (should=0) : {eigenfaces_K[:, 0] @ eigenfaces_K[:, 2]:.6f}
  u₂ · u₃ (should=0) : {eigenfaces_K[:, 1] @ eigenfaces_K[:, 2]:.6f}
""")


# ════════════════════════════════════════════════════════════
#  STEP 5 & 6 — PROJECTION (Dimensionality Reduction)
# ════════════════════════════════════════════════════════════
divider("STEP 5 & 6: Projection into Eigenface Sub-space")

W_train = eigenfaces_K.T @ A_train_c     # (K, N_train)
W_test  = eigenfaces_K.T @ A_test_c      # (K, N_test)

print(f"""
  Original dimension       : {d}
  Reduced  dimension       : {K}
  Compression ratio        : {d} → {K}  ({d/K:.0f}× reduction)

  W_train shape            : {W_train.shape}  (K × N_train)
  W_test  shape            : {W_test.shape}  (K × N_test)

  ── Sample: first training face in eigenface space (w₁) ──
  w₁ (first 10 components) : {W_train[:10, 0]}

  ── Sample: first test face in eigenface space ──
  w_test₁ (first 10)       : {W_test[:10, 0]}
""")


# ════════════════════════════════════════════════════════════
#  STEP 7 — RECOGNITION  (Euclidean Distance)
# ════════════════════════════════════════════════════════════
divider("STEP 7: Recognition using Euclidean Distance")

print("\n  ── Detailed recognition for first 10 test images ──\n")
print(f"  {'Test#':<6} {'True ID':<9} {'Predicted':<10} {'Distance':<12} {'Result'}")
print(f"  {'─'*6} {'─'*9} {'─'*10} {'─'*12} {'─'*8}")

correct_total = 0
all_distances = []

for i in range(W_test.shape[1]):
    diffs     = W_train - W_test[:, i:i+1]
    distances = np.linalg.norm(diffs, axis=0)
    idx_min   = np.argmin(distances)
    pred      = y_train[idx_min]
    dist_min  = distances[idx_min]
    hit       = pred == y_test[i]
    if hit:
        correct_total += 1
    all_distances.append(dist_min)

    if i < 10:  # show first 10 in detail
        result = "✓ MATCH" if hit else "✗ WRONG"
        print(f"  {i:<6} {y_test[i]:<9} {pred:<10} {dist_min:<12.4f} {result}")

accuracy = correct_total / len(y_test) * 100

print(f"""
  ════════════════════════════════════════
  Total test images   : {len(y_test)}
  Correct predictions : {correct_total}
  Accuracy            : {accuracy:.1f}%
  ════════════════════════════════════════

  ── Distance statistics ──
  Min distance       : {min(all_distances):.4f}
  Max distance       : {max(all_distances):.4f}
  Mean distance      : {np.mean(all_distances):.4f}
  Std  distance      : {np.std(all_distances):.4f}
""")


# ════════════════════════════════════════════════════════════
#  BONUS — RECONSTRUCTION ERROR  (shows info loss)
# ════════════════════════════════════════════════════════════
divider("BONUS: Reconstruction Error  â = μ + Uₖ w")

recon_errors = []
for i in range(A_test.shape[1]):
    w_i       = W_test[:, i]
    a_recon   = mean_face.flatten() + eigenfaces_K @ w_i
    a_orig    = A_test[:, i]
    err       = np.linalg.norm(a_orig - a_recon)
    recon_errors.append(err)

print(f"""
  ── Reconstruction error per test face (first 10) ──""")
for i in range(10):
    bar = "█" * int(recon_errors[i] * 10)
    print(f"    Face {i:2d}  error = {recon_errors[i]:.4f}  {bar}")

print(f"""
  Mean reconstruction error : {np.mean(recon_errors):.4f}
  (Lower = better. Perfect reconstruction would be 0.0)
  (Error comes from discarding {d - K} low-variance eigenfaces)
""")


# ════════════════════════════════════════════════════════════
#  FINAL SUMMARY
# ════════════════════════════════════════════════════════════
divider("FINAL SUMMARY — Mathematical Data")

print(f"""
  ┌────────────────────────────────────────────────────┐
  │  Dataset                                           │
  │    Total images         : {n:<26}│
  │    Image size           : {h}×{w} = {d} pixels{' '*13}│
  │    Train / Test         : {A_train.shape[1]} / {A_test.shape[1]}{' '*24}│
  ├────────────────────────────────────────────────────┤
  │  Linear Algebra Pipeline                           │
  │    Image matrix A       : {d} × {n}{' '*22}│
  │    Mean face μ          : vector in ℝ^{d}{' '*16}│
  │    Surrogate cov L      : {N_train} × {N_train}{' '*22}│
  │    Eigenvalues computed : {len(eigenvalues)}{' '*25}│
  │    Top eigenvalue  λ₁   : {eigenvalues[0]:.4f}{' '*21}│
  │    Eigenfaces kept (K)  : {K}{' '*25}│
  │    Variance explained   : {var_explained:.1f}%{' '*22}│
  ├────────────────────────────────────────────────────┤
  │  Recognition Results                               │
  │    Accuracy             : {accuracy:.1f}% ({correct_total}/{len(y_test)}){' '*18}│
  │    Compression          : {d} → {K}  ({d//K}× reduction){' '*13}│
  │    Mean recon error     : {np.mean(recon_errors):.4f}{' '*21}│
  │    Mean match distance  : {np.mean(all_distances):.4f}{' '*21}│
  └────────────────────────────────────────────────────┘

  Key takeaway:
    With just {K} eigenfaces ({var_explained:.1f}% of variance), we achieve
    {accuracy:.1f}% recognition accuracy — proving that face images
    lie near a low-dimensional linear sub-space of ℝ^{d}.
""")

print("Done! All mathematical data above can be used in your report / viva.\n")
