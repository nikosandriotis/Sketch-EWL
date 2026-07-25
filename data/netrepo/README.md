# Network Repository graphs (Q3 scalability)

`q3_scalability.py` stress-tests the E-WL extractor against standard WL on **137
real-world graphs from the Network Repository**, spanning 12
domains and four orders of magnitude in size (hundreds of nodes up to
`socfb-uci-uni` ~58.8M nodes / 92.2M edges and `soc-orkut` ~106.3M edges).

These graphs total ~60 GiB on disk and are **not available here**. Reproduce the
Q3 dataset as follows.

1. **Download** the base graphs from https://networkrepository.com/ into a
   directory (one edge-list file per graph). The 137 graphs are listed in the
   paper's scalability figure; any Network Repository weighted graph works.

2. **Assign edge probabilities** with `probability_assignment.py`, which
   implements the standard benchmark methodology used in prior uncertain-graph
   studies (`\cite{potamias2010knn,khan,LII}`):

   ```
   p(u, v) = 1 - exp(-w / lambda),   lambda = 2
   ```

   converting a non-negative edge weight `w` into a probability in (0,1). The
   script also emits per-graph uncertainty-class variants; for the Q3
   scalability runs only the probability transform matters.

3. **Build the loader index and CSR cache** (the fast runtime path Q3 uses):

   ```
   python ../synthetic/make_labels_csv.py --dataset <graph-dir>
   python ../build_csr_cache.py --dataset <graph-dir>
   ```

4. **Run Q3** pointing at the dataset:

   ```
   python ../../experiments/q3_scalability.py --dataset <graph-dir>
   ```

Q3 runs both E-WL and standard WL on each graph and reports the runtime and
memory ratios (Fig. 4) plus the per-phase breakdown (Appendix D).
