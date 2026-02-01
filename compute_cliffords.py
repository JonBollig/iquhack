"""
Compute the 2-qubit Clifford set once and save it to a cache file.
Run this script once (e.g. after cloning or when the cache is missing):

    python compute_cliffords.py

Then SA will load the Cliffords from the cache at startup instead of recomputing.
"""

from sa.utils.cliffords import enumerate_clifford_2q, save_cliffords_to_cache

if __name__ == "__main__":
    cliffords = enumerate_clifford_2q()
    save_cliffords_to_cache(cliffords)
    print(f"Saved {len(cliffords)} 2-qubit Cliffords to cache.")
