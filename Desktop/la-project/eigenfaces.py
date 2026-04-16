"""
==========================================================
  Face Recognition using Eigenfaces
  Linear Algebra Mini-Project
==========================================================

Pipeline:
  1. Matrix Representation  - each image → flat vector (column)
  2. Mean Centering         - subtract mean face from all images
  3. Covariance Matrix      - computed efficiently (Snapshots Method)
  4. Eigendecomposition     - find eigenvalues & eigenvectors
  5. Eigenfaces (Basis)     - top-K eigenvectors as orthogonal basis
  6. Projection             - map every face into eigenface sub-space
  7. Recognition            - Euclidean distance nearest-neighbour

Dependencies:
  pip install numpy matplotlib scikit-learn
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
K_COMPONENTS = 50   # number of eigenfaces to keep
TEST_SIZE     = 0.2  # fraction used for testing
RANDOM_STATE  = 42


# ╔══════════════════════════════════════════════╗
# ║  STEP 1 — LOAD DATASET & MATRIX STRUCTURE   ║
# ╚══════════════════════════════════════════════╝
def load_dataset():
    """
    Olivetti Faces: 400 grayscale images, 40 subjects × 10 images each.
    Each image is 64×64 pixels = 4096 dimensions.

    Linear Algebra view:
      Each image  →  a point / vector in ℝ^4096
      All images  →  columns of matrix  A  (shape: 4096 × 400)
    """
    print("=" * 60)
    print("  STEP 1: Loading Dataset & Building Image Matrix")
    print("=" * 60)
    data    = fetch_olivetti_faces(shuffle=True, random_state=RANDOM_STATE)
    images  = data.images            # shape: (400, 64, 64)
    labels  = data.target            # integer class per image
    n_images, h, w = images.shape
    d = h * w                        # d = 4096 (dimensionality = image vector length)

    # Flatten: each 64×64 image → row vector of length 4096
    # Then transpose so columns = images  →  A: (d × N)
    A = images.reshape(n_images, d).T   # shape: (4096, 400)

    print(f"  Images loaded       : {n_images}")
    print(f"  Image size          : {h}×{w} pixels")
    print(f"  Vector dimension    : d = {d}")
    print(f"  Image matrix A shape: {A.shape}  (d × N)\n")
    return A, labels, h, w


# ╔═══════════════════════════════════════════╗
# ║  STEP 2 — MEAN CENTERING                 ║
# ╚═══════════════════════════════════════════╝
def mean_center(A):
    """
    Mean face μ = (1/N) Σ aᵢ  (average of all column vectors)
    Centered matrix  Ã = A - μ  (broadcast subtraction)

    Linear Algebra view:
      Translates the data cloud so its centroid is at the origin.
      This is required before computing a valid covariance matrix.
    """
    print("=" * 60)
    print("  STEP 2: Mean Centering")
    print("=" * 60)
    mean_face = A.mean(axis=1, keepdims=True)   # shape: (d, 1)
    A_centered = A - mean_face                   # shape: (d, N)
    print(f"  Mean face vector shape : {mean_face.shape}")
    print(f"  Centered matrix  shape : {A_centered.shape}\n")
    return A_centered, mean_face.flatten()


# ╔═══════════════════════════════════════════════════════╗
# ║  STEP 3 — COVARIANCE MATRIX (Snapshots / Trick)      ║
# ╚═══════════════════════════════════════════════════════╝
def compute_covariance_snapshots(A_centered):
    """
    Standard covariance:  C = (1/N) Ã Ãᵀ   → shape (d×d) = 4096×4096  (HUGE!)

    Snapshots Method (Turk & Pentland 1991):
      Compute L = (1/N) Ãᵀ Ã  → shape (N×N) = 400×400  (manageable)

      If  v  is an eigenvector of  L  with eigenvalue  λ,
      then  u = Ã v  is an eigenvector of the true covariance  C
      with the same eigenvalue  λ.

    So we get the same eigenfaces without ever forming the huge C!

    Linear Algebra:  Shares eigenvalues because:
      C (Ãv) = (1/N) Ã Ãᵀ (Ãv) = Ã · [(1/N) Aᵀ A] v = Ã (λv) = λ (Ãv)
    """
    print("=" * 60)
    print("  STEP 3: Covariance Matrix (Snapshots Method)")
    print("=" * 60)
    N = A_centered.shape[1]
    L = (A_centered.T @ A_centered) / N     # (N × N)
    print(f"  Full covariance size would be : {A_centered.shape[0]}×{A_centered.shape[0]}")
    print(f"  Surrogate matrix L shape      : {L.shape}  (N × N)\n")
    return L


# ╔══════════════════════════════════════════════════════╗
# ║  STEP 4 — EIGENVALUES & EIGENVECTORS (Eigenfaces)   ║
# ╚══════════════════════════════════════════════════════╝
def compute_eigenfaces(L, A_centered, K):
    """
    1. Solve  L vᵢ = λᵢ vᵢ  for the N×N surrogate matrix L.
    2. Project back:  uᵢ = Ã vᵢ  to get pixel-space eigenvectors.
    3. Normalise uᵢ to unit length (orthonormal basis).
    4. Keep only the top-K eigenvectors (highest eigenvalues = most variance).

    Linear Algebra concepts:
      - Eigenvalues   λᵢ : amount of variance explained by each direction.
      - Eigenvectors  uᵢ : principal directions (Eigenfaces) in face space.
      - Orthogonality : uᵢ · uⱼ = δᵢⱼ  (Kronecker delta).
      - The set {u₁, …, uK} forms an orthonormal basis for the eigenface sub-space.
    """
    print("=" * 60)
    print("  STEP 4: Eigendecomposition → Eigenfaces")
    print("=" * 60)

    eigenvalues, eigenvectors = np.linalg.eig(L)   # eigenvectors: columns
    eigenvalues  = eigenvalues.real
    eigenvectors = eigenvectors.real

    # Sort descending by eigenvalue
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues  = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]           # shape: (N, N)

    # Project to pixel space and normalise
    # u_i = A_centered @ v_i  then  u_i / ||u_i||
    eigenfaces_raw = A_centered @ eigenvectors       # shape: (d, N)
    norms          = np.linalg.norm(eigenfaces_raw, axis=0, keepdims=True)
    eigenfaces     = eigenfaces_raw / (norms + 1e-10)   # unit vectors

    # Select top-K
    eigenfaces_K  = eigenfaces[:, :K]               # shape: (d, K)
    eigenvalues_K = eigenvalues[:K]

    # Variance explained
    total_var     = eigenvalues[eigenvalues > 0].sum()
    var_explained = eigenvalues_K.sum() / total_var * 100

    print(f"  Total eigenvectors computed : {L.shape[0]}")
    print(f"  Top-K kept                 : {K}")
    print(f"  Variance explained by top-K: {var_explained:.1f}%")
    print(f"  Eigenfaces matrix shape    : {eigenfaces_K.shape}  (d × K)\n")
    return eigenfaces_K, eigenvalues_K, var_explained


# ╔══════════════════════════════════════════════════════╗
# ║  STEP 5 & 6 — DIMENSIONALITY REDUCTION & PROJECTION ║
# ╚══════════════════════════════════════════════════════╝
def project_faces(A_centered, eigenfaces_K):
    """
    Change of basis:  W = Uᵀ Ã
    Each column of  W  is the coordinate of that face in the K-dim eigenface space.

    W = Uₖᵀ · Ã     shape: (K × N)

    Linear Algebra:
      - This is a linear map from ℝ^d → ℝ^K (dimensionality reduction).
      - Uₖ is the column basis matrix; Uₖᵀ is the "analysis" operator.
      - Projecting a new face:  w_new = Uₖᵀ (a_new − μ)
    """
    print("=" * 60)
    print("  STEP 5 & 6: Projection into Eigenface Sub-space")
    print("=" * 60)
    W = eigenfaces_K.T @ A_centered     # (K × N)
    print(f"  Original  dimension  : {A_centered.shape[0]}")
    print(f"  Reduced   dimension  : {W.shape[0]}")
    print(f"  Projection  matrix W : {W.shape}  (K × N)\n")
    return W          # each column = coordinates of one face in eigenface space


# ╔═══════════════════════════════════════════════════════╗
# ║  STEP 7 — RECOGNITION via EUCLIDEAN DISTANCE         ║
# ╚═══════════════════════════════════════════════════════╝
def recognize(w_test, w_train, labels_train):
    """
    Given the eigenface-space coordinates of a test face  w_test (K,),
    find the training face whose coordinate vector is closest in Euclidean distance.

      distance(a, b) = ||a − b||₂ = √(Σ (aᵢ − bᵢ)²)

    Nearest neighbour:  predicted class = argmin_i ||w_test − w_train_i||

    Linear Algebra:
      Euclidean distance = the norm of the difference vector.
      Works well because eigenvectors preserve relative distances.
    """
    diffs     = w_train - w_test[:, np.newaxis]   # broadcast (K, N_train)
    distances = np.linalg.norm(diffs, axis=0)     # ||difference|| for each training sample
    idx       = np.argmin(distances)
    return labels_train[idx], distances[idx]


def batch_recognize(W_test, W_train, labels_train, labels_test):
    """Run recognition on the entire test set and report accuracy."""
    print("=" * 60)
    print("  STEP 7: Face Recognition (Euclidean Distance NN)")
    print("=" * 60)
    correct = 0
    for i in range(W_test.shape[1]):
        pred, _ = recognize(W_test[:, i], W_train, labels_train)
        if pred == labels_test[i]:
            correct += 1
    accuracy = correct / len(labels_test) * 100
    print(f"  Test images   : {len(labels_test)}")
    print(f"  Correct       : {correct}")
    print(f"  Accuracy      : {accuracy:.1f}%\n")
    return accuracy


# ╔══════════════════════════════╗
# ║  VISUALISATION HELPERS       ║
# ╚══════════════════════════════╝
def plot_mean_and_eigenfaces(mean_face, eigenfaces_K, h, w, n_show=10):
    """Display the mean face + top n_show eigenfaces."""
    fig = plt.figure(figsize=(14, 4))
    fig.suptitle("Mean Face  &  Top Eigenfaces  (Principal Directions of Face Space)",
                 fontsize=13, fontweight='bold')
    gs = GridSpec(1, n_show + 1, figure=fig, hspace=0.05, wspace=0.1)

    ax = fig.add_subplot(gs[0])
    ax.imshow(mean_face.reshape(h, w), cmap='gray')
    ax.set_title("Mean\nFace", fontsize=9)
    ax.axis('off')

    for i in range(n_show):
        ax = fig.add_subplot(gs[i + 1])
        ef = eigenfaces_K[:, i].reshape(h, w)
        # Normalise to [0,1] for display
        ef_disp = (ef - ef.min()) / (ef.max() - ef.min() + 1e-10)
        ax.imshow(ef_disp, cmap='gray')
        ax.set_title(f"EF {i+1}", fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("eigenfaces_basis.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("  [Plot saved] eigenfaces_basis.png\n")


def plot_variance_explained(eigenvalues_K, total_k):
    """Scree plot — variance explained per eigenvalue."""
    cumulative = np.cumsum(eigenvalues_K) / eigenvalues_K.sum() * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Eigenvalue Analysis — Variance Explained by Each Eigenface",
                 fontsize=12, fontweight='bold')

    axes[0].bar(range(1, total_k + 1), eigenvalues_K[:total_k], color='steelblue', alpha=0.8)
    axes[0].set_xlabel("Eigenface Index")
    axes[0].set_ylabel("Eigenvalue (Variance)")
    axes[0].set_title("Individual Variance per Eigenface")

    axes[1].plot(range(1, total_k + 1), cumulative[:total_k],
                 color='tomato', marker='o', markersize=3, linewidth=2)
    axes[1].axhline(y=90, color='gray', linestyle='--', linewidth=1, label='90% threshold')
    axes[1].set_xlabel("Number of Eigenfaces (K)")
    axes[1].set_ylabel("Cumulative Variance Explained (%)")
    axes[1].set_title("Cumulative Variance (Scree Plot)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("variance_explained.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("  [Plot saved] variance_explained.png\n")


def plot_recognition_examples(A_test, W_test, W_train, A_train,
                               labels_test, labels_train, mean_face,
                               eigenfaces_K, h, w, n_show=8):
    """
    For the first n_show test images show:
      - Original test face
      - Nearest-neighbour training face (recognised as)
      - Reconstructed face (from K eigenface components)
    """
    fig, axes = plt.subplots(3, n_show, figsize=(14, 5))
    fig.suptitle("Recognition Results  |  Row 1: Test   Row 2: Matched   Row 3: Reconstructed",
                 fontsize=11, fontweight='bold')

    for col in range(n_show):
        pred_label, dist = recognize(W_test[:, col], W_train, labels_train)
        correct          = (pred_label == labels_test[col])
        border_color     = '#27ae60' if correct else '#e74c3c'

        # Row 0: test face (original)
        img_test = A_test[:, col].reshape(h, w)
        axes[0, col].imshow(img_test, cmap='gray')
        axes[0, col].set_title(f"ID:{labels_test[col]}", fontsize=8, color='navy')
        axes[0, col].axis('off')
        for spine in axes[0, col].spines.values():
            spine.set_edgecolor(border_color); spine.set_linewidth(2)

        # Row 1: matched training face
        match_idx = np.argmin(np.linalg.norm(W_train - W_test[:, col:col+1], axis=0))
        img_match = A_train[:, match_idx].reshape(h, w)
        axes[1, col].imshow(img_match, cmap='gray')
        axes[1, col].set_title(f"Pred:{pred_label}", fontsize=8,
                                color='#27ae60' if correct else '#e74c3c')
        axes[1, col].axis('off')

        # Row 2: reconstruction  a_reconstructed = μ + Uₖ wᵢ
        w_i       = W_test[:, col]
        a_recon   = mean_face + eigenfaces_K @ w_i
        img_recon = a_recon.reshape(h, w)
        axes[2, col].imshow(img_recon, cmap='gray')
        axes[2, col].set_title(f"K={eigenfaces_K.shape[1]}", fontsize=8, color='gray')
        axes[2, col].axis('off')

    plt.tight_layout()
    plt.savefig("recognition_results.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("  [Plot saved] recognition_results.png\n")


# ╔══════════════════════════════════╗
# ║  MAIN — Orchestrate the Pipeline ║
# ╚══════════════════════════════════╝
def main():
    print("\n" + "★" * 60)
    print("  Face Recognition using Eigenfaces  —  Linear Algebra Project")
    print("★" * 60 + "\n")

    # ── 1. Load ──────────────────────────────────────────────────────
    A, labels, h, w = load_dataset()

    # Train/test split (on column indices)
    N = A.shape[1]
    idx_all   = np.arange(N)
    idx_train, idx_test, y_train, y_test = train_test_split(
        idx_all, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels)

    A_train = A[:, idx_train]   # (d, N_train)
    A_test  = A[:, idx_test]    # (d, N_test)

    # ── 2. Mean Center (computed only on training data) ───────────────
    A_train_centered, mean_face = mean_center(A_train)
    # Centre test set using training mean (no information leakage)
    A_test_centered = A_test - mean_face[:, np.newaxis]

    # ── 3. Covariance ─────────────────────────────────────────────────
    L = compute_covariance_snapshots(A_train_centered)

    # ── 4. Eigendecomposition ─────────────────────────────────────────
    eigenfaces_K, eigenvalues_K, var_expl = compute_eigenfaces(
        L, A_train_centered, K_COMPONENTS)

    # ── 5 & 6. Project ────────────────────────────────────────────────
    W_train = project_faces(A_train_centered, eigenfaces_K)
    W_test  = project_faces(A_test_centered,  eigenfaces_K)

    # ── 7. Recognise ──────────────────────────────────────────────────
    accuracy = batch_recognize(W_test, W_train, y_train, y_test)

    # ── Summary ───────────────────────────────────────────────────────
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Dataset     : Olivetti Faces (400 images / 40 subjects)")
    print(f"  Train / Test: {len(y_train)} / {len(y_test)} images")
    print(f"  Eigenfaces  : K = {K_COMPONENTS}")
    print(f"  Variance    : {var_expl:.1f}% explained by K eigenfaces")
    print(f"  Accuracy    : {accuracy:.1f}%")
    print("=" * 60 + "\n")

    # ── Plots ─────────────────────────────────────────────────────────
    print("  Generating visualisations …\n")
    plot_mean_and_eigenfaces(mean_face, eigenfaces_K, h, w, n_show=10)
    plot_variance_explained(eigenvalues_K, total_k=K_COMPONENTS)
    plot_recognition_examples(A_test, W_test, W_train, A_train,
                               y_test, y_train, mean_face,
                               eigenfaces_K, h, w, n_show=8)


if __name__ == "__main__":
    main()
