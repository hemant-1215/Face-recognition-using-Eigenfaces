"""
==========================================================
  TRY YOUR OWN FACE  —  Eigenfaces Recognition Demo
==========================================================

  Usage:
    source venv/bin/activate
    python3 try_my_face.py  my_photo.jpg

  What it does:
    1. Trains the Eigenfaces model on Olivetti dataset
    2. Loads YOUR image, converts to grayscale, resizes to 64×64
    3. Projects your face into the eigenface sub-space
    4. Finds the closest matching face from the dataset
    5. Reconstructs your face from K eigenface components
    6. Shows a side-by-side comparison with all the math

  Accepts:  .jpg  .jpeg  .png  .bmp  .webp
==========================================================
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.datasets import fetch_olivetti_faces
from PIL import Image

np.set_printoptions(precision=4, suppress=True, linewidth=100)

K = 50
RANDOM_STATE = 42


def divider(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def load_and_preprocess_image(path, h=64, w=64):
    """Load any image → grayscale → resize to h×w → flatten → normalise to [0,1]."""
    img = Image.open(path).convert('L')            # grayscale
    img = img.resize((w, h), Image.LANCZOS)        # resize to 64×64
    arr = np.array(img, dtype=np.float64) / 255.0   # normalise to [0, 1]
    return arr.flatten(), arr                       # (4096,)  and  (64,64)


def main():
    # ── Parse argument ────────────────────────────────────────
    if len(sys.argv) < 2:
        print("""
  ┌──────────────────────────────────────────────────────────┐
  │  Usage:  python3 try_my_face.py  <your_image_path>       │
  │                                                          │
  │  Example:                                                │
  │    python3 try_my_face.py  my_selfie.jpg                 │
  │    python3 try_my_face.py  /home/hemant/photo.png        │
  │                                                          │
  │  Supported formats: jpg, jpeg, png, bmp, webp            │
  └──────────────────────────────────────────────────────────┘
        """)
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.isfile(image_path):
        print(f"\n  ✗ File not found: {image_path}")
        sys.exit(1)

    # ════════════════════════════════════════════════════════════
    #  PHASE 1 — Train the Eigenfaces model (on Olivetti data)
    # ════════════════════════════════════════════════════════════
    divider("PHASE 1: Training Eigenfaces Model (Olivetti Dataset)")

    data   = fetch_olivetti_faces(shuffle=True, random_state=RANDOM_STATE)
    images = data.images
    labels = data.target
    n, h, w = images.shape
    d = h * w

    A = images.reshape(n, d).T                       # (4096, 400)
    mean_face = A.mean(axis=1, keepdims=True)        # (4096, 1)
    A_c       = A - mean_face                         # centred

    N = A_c.shape[1]
    L = (A_c.T @ A_c) / N                            # surrogate covariance

    eigenvalues, eigenvectors = np.linalg.eig(L)
    eigenvalues  = eigenvalues.real
    eigenvectors = eigenvectors.real
    order        = np.argsort(eigenvalues)[::-1]
    eigenvalues  = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    eigenfaces_raw = A_c @ eigenvectors
    norms          = np.linalg.norm(eigenfaces_raw, axis=0, keepdims=True)
    eigenfaces     = eigenfaces_raw / (norms + 1e-10)
    eigenfaces_K   = eigenfaces[:, :K]

    W_db = eigenfaces_K.T @ A_c                       # projections of all dataset faces

    total_var     = eigenvalues[eigenvalues > 0].sum()
    var_explained = eigenvalues[:K].sum() / total_var * 100

    print(f"  Training images  : {N}")
    print(f"  Eigenfaces (K)   : {K}")
    print(f"  Variance covered : {var_explained:.1f}%")
    print(f"  Model ready ✓")

    # ════════════════════════════════════════════════════════════
    #  PHASE 2 — Process YOUR image
    # ════════════════════════════════════════════════════════════
    divider(f"PHASE 2: Processing Your Image — {os.path.basename(image_path)}")

    my_vector, my_img_2d = load_and_preprocess_image(image_path, h, w)

    print(f"""
  File              : {image_path}
  Resized to        : {h}×{w} pixels
  Vector length     : {len(my_vector)} (d = {d})
  Pixel range       : [{my_vector.min():.4f}, {my_vector.max():.4f}]
  
  [Linear Algebra] Matrix Conversion:
    Equation:  a = flatten(Image)
    Shapes  :  ({h}, {w})  ⟶  ({d}, 1) column vector
    """)

    # ════════════════════════════════════════════════════════════
    #  PHASE 3 — Mean centering your image
    # ════════════════════════════════════════════════════════════
    divider("PHASE 3: Mean Centering Your Face")

    my_centred = my_vector - mean_face.flatten()

    print(f"  Original (first 10)  : {my_vector[:10]}")
    print(f"  Mean face (first 10) : {mean_face.flatten()[:10]}")
    print(f"  Centred   (first 10) : {my_centred[:10]}\n")
    print(f"  [Linear Algebra] Vector Subtraction:")
    print(f"    Equation:  ã = a - μ")
    print(f"    Shapes  :  ({d}, 1) - ({d}, 1) = ({d}, 1)")

    # ════════════════════════════════════════════════════════════
    #  PHASE 4 — Project into eigenface space
    # ════════════════════════════════════════════════════════════
    divider("PHASE 4: Projection into Eigenface Sub-space")

    my_weights = eigenfaces_K.T @ my_centred          # (K,)

    print(f"""
  [Linear Algebra] Matrix Multiplication (Change of Basis):
    Equation:  w = Uₖᵀ ã
    Shapes  :  (K, d) × (d, 1) = (K, 1)
            :  ({K}, {d}) × ({d}, 1) = ({K}, 1) weight vector

  Your face vector 'a' ({d}-D) has been compressed into 'w' ({K}-D).

  ── Full {K}×1 Eigenface Coefficient Matrix (w) ──
{np.array2string(my_weights.reshape(-1, 1), precision=4, suppress_small=True)}

  ── Interpretation ──
  w_0 = {my_weights[0]:.4f}  → coefficient for eigenface 1 (overall brightness)
  w_1 = {my_weights[1]:.4f}  → coefficient for eigenface 2 (lighting direction)
  w_2 = {my_weights[2]:.4f}  → coefficient for eigenface 3 (face shape)
    """)

    # ════════════════════════════════════════════════════════════
    #  PHASE 5 — Find closest match (Euclidean Distance)
    # ════════════════════════════════════════════════════════════
    divider("PHASE 5: Recognition — Finding Closest Match")

    diffs     = W_db - my_weights[:, np.newaxis]
    distances = np.linalg.norm(diffs, axis=0)
    top5_idx  = np.argsort(distances)[:5]

    print(f"  [Linear Algebra] Euclidean Distance (L2 Norm):")
    print(f"    Equation:  dᵢ = || w_dbᵢ - w ||₂")
    print(f"    Shapes  :  || ({K}, 1) - ({K}, 1) ||₂  (computed for all {W_db.shape[1]} database faces)\n")

    print(f"  ── Top 5 closest faces from dataset ──\n")
    print(f"  {'Rank':<6} {'Person ID':<12} {'Distance':<14} {'Similarity'}")
    print(f"  {'─'*6} {'─'*12} {'─'*14} {'─'*12}")
    for rank, idx in enumerate(top5_idx):
        dist = distances[idx]
        # Normalised similarity (lower distance = higher similarity)
        sim = max(0, 1 - dist / distances.max()) * 100
        marker = " ◀ BEST MATCH" if rank == 0 else ""
        print(f"  {rank+1:<6} Person {labels[idx]:<5} {dist:<14.4f} {sim:.1f}%{marker}")

    best_idx  = top5_idx[0]
    best_dist = distances[best_idx]

    # ════════════════════════════════════════════════════════════
    #  PHASE 6 — Reconstruction from eigenfaces
    # ════════════════════════════════════════════════════════════
    divider("PHASE 6: Reconstruction — â = μ + Uₖ w")

    my_recon = mean_face.flatten() + eigenfaces_K @ my_weights
    recon_error = np.linalg.norm(my_vector - my_recon)

    print(f"""
  [Linear Algebra] Matrix Multiplication (Synthesis):
    Equation:  â = μ + Uₖ w
    Shapes  :  ({d}, 1) + ({d}, {K}) × ({K}, 1) = ({d}, 1)

  We multiply your {K} weights against the {K} eigenfaces and add the mean
  to move from the compressed {K}-D space back to the {d}-D pixel space.

  Original pixel norm   : ||a||₂ = {np.linalg.norm(my_vector):.4f}
  Reconstructed norm    : ||â||₂ = {np.linalg.norm(my_recon):.4f}
  Reconstruction error  : ||a - â||₂ = {recon_error:.4f}
  (Loss of information from discarding {d - K} eigenvectors)
    """)

    # ════════════════════════════════════════════════════════════
    #  PHASE 7 — Visualisation
    # ════════════════════════════════════════════════════════════
    divider("PHASE 7: Visual Comparison")

    fig = plt.figure(figsize=(16, 7))
    fig.suptitle("Eigenfaces Analysis of Your Image", fontsize=15, fontweight='bold', y=0.98)

    gs = GridSpec(2, 6, figure=fig, hspace=0.4, wspace=0.3)

    # Row 1 — Your face pipeline
    # (a) Your original face
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(my_img_2d, cmap='gray')
    ax1.set_title("Your Face\n(Original)", fontsize=9, fontweight='bold', color='#2c3e50')
    ax1.axis('off')

    # (b) Mean face
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(mean_face.reshape(h, w), cmap='gray')
    ax2.set_title("Mean Face\n(μ)", fontsize=9, color='gray')
    ax2.axis('off')

    # (c) Your centred face
    ax3 = fig.add_subplot(gs[0, 2])
    centred_img = my_centred.reshape(h, w)
    centred_disp = (centred_img - centred_img.min()) / (centred_img.max() - centred_img.min() + 1e-10)
    ax3.imshow(centred_disp, cmap='gray')
    ax3.set_title("Your Face\n(Centred: a−μ)", fontsize=9, color='#8e44ad')
    ax3.axis('off')

    # (d) Reconstruction
    ax4 = fig.add_subplot(gs[0, 3])
    recon_img = np.clip(my_recon.reshape(h, w), 0, 1)
    ax4.imshow(recon_img, cmap='gray')
    ax4.set_title(f"Reconstructed\n(K={K}, err={recon_error:.2f})", fontsize=9, color='#e67e22')
    ax4.axis('off')

    # (e) Best match from dataset
    ax5 = fig.add_subplot(gs[0, 4])
    match_img = A[:, best_idx].reshape(h, w)
    ax5.imshow(match_img, cmap='gray')
    ax5.set_title(f"Closest Match\nPerson {labels[best_idx]} (d={best_dist:.2f})", fontsize=9,
                  fontweight='bold', color='#27ae60')
    ax5.axis('off')

    # (f) Second closest match
    ax6 = fig.add_subplot(gs[0, 5])
    match2_img = A[:, top5_idx[1]].reshape(h, w)
    ax6.imshow(match2_img, cmap='gray')
    ax6.set_title(f"2nd Match\nPerson {labels[top5_idx[1]]} (d={distances[top5_idx[1]]:.2f})", fontsize=9,
                  color='#2980b9')
    ax6.axis('off')

    # Row 2 — Top 6 eigenfaces with their weights
    for i in range(6):
        ax = fig.add_subplot(gs[1, i])
        ef = eigenfaces_K[:, i].reshape(h, w)
        ef_disp = (ef - ef.min()) / (ef.max() - ef.min() + 1e-10)
        ax.imshow(ef_disp, cmap='gray')
        ax.set_title(f"EF{i+1}\nw={my_weights[i]:.2f}", fontsize=8, color='#7f8c8d')
        ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(image_path)), "my_face_analysis.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  [Plot saved] {out_path}")

    # ── Final summary ─────────────────────────────────────────
    divider("SUMMARY")
    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  Your image          : {os.path.basename(image_path):<29}│
  │  Resized to          : {h}×{w} → vector in ℝ^{d}{' '*12}│
  │  Eigenface weights   : {K} coefficients{' '*16}│
  │  Closest match       : Person {labels[best_idx]} (dist = {best_dist:.4f}){' '*6}│
  │  Reconstruction err  : {recon_error:.4f}{' '*24}│
  │  Variance captured   : {var_explained:.1f}%{' '*25}│
  └─────────────────────────────────────────────────────┘

  Interpretation:
    Your face was projected from {d}-D to {K}-D space
    and compared against {N} training faces using Euclidean distance.
    The closest match is Person {labels[best_idx]} with distance {best_dist:.4f}.
    
  Note: Since your face is NOT in the Olivetti dataset,
  the match shows which dataset face is *structurally closest*
  to yours in eigenface space (lighting, shape, features).
""")


if __name__ == "__main__":
    main()
