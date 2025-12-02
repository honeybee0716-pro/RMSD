"""
molecule_similarity.py
---------------------------
Sequence-aware RMSD with Kabsch alignment, per-residue CSVs and plots,
annotated heatmap, and a UTF-8 textual report.
All outputs are stored in the "report" folder.
"""

import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from Bio.PDB import PDBParser
from Bio import pairwise2
from Bio.Data.IUPACData import protein_letters_3to1

# -----------------------------
# Safe three-letter → one-letter
# -----------------------------
def three_to_one_safe(resname):
    return protein_letters_3to1.get(resname.capitalize(), 'X')

# -----------------------------
# Extract sequence, residue IDs, and Cα coordinates
# -----------------------------
def get_sequence_resids_coords(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('S', pdb_path)
    seq, res_ids, ca_coords = [], [], []

    for model in structure:
        for chain in model:
            cid = chain.get_id()
            for res in chain:
                if 'CA' not in res:
                    continue
                resname = res.get_resname()
                aa = three_to_one_safe(resname)
                seq.append(aa)
                res_ids.append((cid, res.get_id()[1], res.get_id()[2], resname))
                ca_coords.append(np.array(res['CA'].coord))
        break  # only first model
    return ''.join(seq), res_ids, ca_coords

# -----------------------------
# Sequence alignment → matched coordinate pairs
# -----------------------------
def map_coords_via_alignment(pdb1, pdb2):
    seq1, ids1, coords1 = get_sequence_resids_coords(pdb1)
    seq2, ids2, coords2 = get_sequence_resids_coords(pdb2)

    if len(seq1) == 0 or len(seq2) == 0:
        raise ValueError("One or both PDBs have no C-alpha atoms.")

    aln = pairwise2.align.globalxx(seq1, seq2, one_alignment_only=True)[0]
    aln1, aln2 = aln.seqA, aln.seqB

    p_coords, q_coords, p_ids, q_ids = [], [], [], []
    i1 = i2 = 0
    for a1, a2 in zip(aln1, aln2):
        if a1 != '-' and a2 != '-':
            p_coords.append(coords1[i1])
            q_coords.append(coords2[i2])
            p_ids.append(ids1[i1])
            q_ids.append(ids2[i2])
        if a1 != '-':
            i1 += 1
        if a2 != '-':
            i2 += 1

    if len(p_coords) == 0:
        raise ValueError("No aligned residue pairs found after sequence alignment.")

    return np.vstack(p_coords), np.vstack(q_coords), p_ids, q_ids

# -----------------------------
# Kabsch RMSD + superposition transform
# -----------------------------
def kabsch_superposition(P, Q):
    P_mean, Q_mean = P.mean(axis=0), Q.mean(axis=0)
    Pc, Qc = P - P_mean, Q - Q_mean
    C = np.dot(Pc.T, Qc)
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(np.dot(Wt.T, V.T)))
    U = np.dot(Wt.T, np.dot(np.diag([1,1,d]), V.T))
    Q_rot = np.dot(Qc, U)
    t = P_mean - Q_rot.mean(axis=0)
    diff = Pc - Q_rot
    rmsd = np.sqrt((diff * diff).sum() / len(P))
    return rmsd, U, t

# -----------------------------
# Process one pair: compute RMSD, distances, save CSV + plot
# -----------------------------
def process_pair(pdb1, pdb2, out_dir):
    P, Q, p_ids, q_ids = map_coords_via_alignment(pdb1, pdb2)
    if P.shape[0] < 3:
        raise ValueError(f"Not enough matched residues ({P.shape[0]}) to compute RMSD reliably.")
    rmsd, U, t = kabsch_superposition(P, Q)

    # Per-residue distances
    Qc = np.dot(Q - Q.mean(axis=0), U) + t
    dists = np.linalg.norm(P - Qc, axis=1)

    base1 = os.path.splitext(os.path.basename(pdb1))[0]
    base2 = os.path.splitext(os.path.basename(pdb2))[0]
    csv_name = os.path.join(out_dir, f"{base1}_vs_{base2}_distances.csv")
    plot_name = os.path.join(out_dir, f"{base1}_vs_{base2}_residue_rmsd.png")

    # Save CSV
    import csv
    with open(csv_name, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["index", "p_res_chain", "p_res_seq", "p_res_icode", "p_res_name",
                         "q_res_chain", "q_res_seq", "q_res_icode", "q_res_name", "distance_A"])
        for idx, (pid, qid, dist) in enumerate(zip(p_ids, q_ids, dists), start=1):
            writer.writerow([idx, pid[0], pid[1], pid[2], pid[3],
                             qid[0], qid[1], qid[2], qid[3], f"{dist:.4f}"])

    # Save plot
    plt.figure(figsize=(8, 3))
    plt.plot(range(1, len(dists)+1), dists, marker='o', linewidth=1)
    plt.xlabel("Aligned residue index")
    plt.ylabel("Distance (Å)")
    plt.title(f"{base1} vs {base2} (RMSD = {rmsd:.3f} Å)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_name, dpi=200)
    plt.close()

    return rmsd, len(dists), csv_name, plot_name

# -----------------------------
# Main orchestrator
# -----------------------------
def main():
    pdb_files = [f for f in os.listdir('.') if f.lower().endswith('.pdb')]
    if len(pdb_files) < 2:
        print("Need at least two .pdb files in this folder.")
        return

    out_dir = "report"
    os.makedirs(out_dir, exist_ok=True)

    n = len(pdb_files)
    rmsd_matrix = np.full((n, n), np.nan)
    matched_counts = np.zeros((n, n), dtype=int)
    report_lines = []

    print("\nPairwise RMSD results (Angstrom):\n")
    report_lines.append("Pairwise RMSD results (Angstrom):\n")

    for i, j in itertools.combinations(range(n), 2):
        f1, f2 = pdb_files[i], pdb_files[j]
        try:
            rmsd, matched, csv_path, plot_path = process_pair(f1, f2, out_dir)
            rmsd_matrix[i, j] = rmsd_matrix[j, i] = rmsd
            matched_counts[i, j] = matched_counts[j, i] = matched
            line = f"{f1} vs {f2} -> RMSD = {rmsd:.3f} Å (matched residues: {matched})"
            print(line)
            report_lines.append(line)
        except Exception as e:
            line = f"Error comparing {f1} and {f2}: {e}"
            print(line)
            report_lines.append(line)

    np.fill_diagonal(rmsd_matrix, 0.0)

    # Find best pair
    mask_valid = ~np.isnan(rmsd_matrix) & (rmsd_matrix > 0)
    if np.any(mask_valid):
        min_idx = np.nanargmin(np.where(mask_valid, rmsd_matrix, np.nan))
        i_min, j_min = np.unravel_index(min_idx, rmsd_matrix.shape)
        best_line = f"\nMost similar pair (lowest RMSD): {pdb_files[i_min]} vs {pdb_files[j_min]} -> RMSD = {rmsd_matrix[i_min,j_min]:.3f} Å (matched: {matched_counts[i_min,j_min]})"
        print(best_line)
        report_lines.append(best_line)
    else:
        report_lines.append("\nNo valid pairwise RMSD computed.")

    # Save UTF-8 report
    report_path = os.path.join(out_dir, "rmsd_report.txt")
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n".join(report_lines))
    print(f"\nRMSD report saved as {report_path}")

    # Save heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(rmsd_matrix, annot=True, fmt=".2f",
                xticklabels=[os.path.splitext(f)[0] for f in pdb_files],
                yticklabels=[os.path.splitext(f)[0] for f in pdb_files],
                cmap="coolwarm_r", mask=np.isnan(rmsd_matrix),
                cbar_kws={"label": "RMSD (Å)"})
    plt.title("Molecular Structure Similarity (RMSD Heatmap)")
    plt.tight_layout()
    heatmap_path = os.path.join(out_dir, "rmsd_heatmap.png")
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    print(f"Heatmap saved as {heatmap_path}")

if __name__ == "__main__":
    main()


# -----------------------------
# Package install → pip install biopython matplotlib seaborn numpy
# -----------------------------