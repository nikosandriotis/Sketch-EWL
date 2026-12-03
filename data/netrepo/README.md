# Network Repository graphs (Fig. 3, scalability)

`experiments/q3_scalability.py` stress-tests the E-WL extractor against standard
WL on **137 real-world graphs from the Network Repository** (Rossi & Ahmed, 2015),
spanning 12 domains and four orders of magnitude in size (from hundreds of nodes
up to `socfb-uci-uni`, ~58.8M nodes / 92.2M edges, and `soc-orkut`, ~106.3M edges).

These graphs total ~60 GiB on disk and are **not shipped**. To prepare them:

1. **Download** the base graphs from https://networkrepository.com/ (one edge-list
   file per graph).

2. **Assign edge probabilities** with `probability_assignment.py`, which implements
   the standard benchmark methodology of prior uncertain-graph studies:

   ```
   p(u, v) = 1 - exp(-w / lambda),   lambda = 2
   ```

   converting a non-negative edge weight `w` into a probability in (0, 1). The
   script also emits per-graph uncertainty-class variants; for the scalability
   runs only the probability transform matters.

3. **Place the uncertain graphs** in `data/netrepo/uncertain_graphs_dataset/`
   (the folder `q3_scalability.py` reads), then build the loader index and the
   CSR cache from the repository root:

   ```
   python data/synthetic/make_labels_csv.py --dataset data/netrepo/uncertain_graphs_dataset
   python data/build_csr_cache.py --dataset data/netrepo/uncertain_graphs_dataset --skip-existing
   ```

4. **Run** the scalability experiment:

   ```
   python experiments/q3_scalability.py
   ```

It runs both E-WL and standard WL on each graph and reports the runtime and memory
ratios of Fig. 3. The per-phase breakdown is discussed in the
[extended version](https://arxiv.org/abs/2612.03503) of the paper.

## References

- R. A. Rossi and N. K. Ahmed. The Network Data Repository with Interactive Graph
  Analytics and Visualization. AAAI, 2015. https://networkrepository.com
- M. Potamias, F. Bonchi, A. Gionis, and G. Kollios. k-Nearest Neighbors in
  Uncertain Graphs. PVLDB 4(1), 2010. https://doi.org/10.14778/1920841.1920967
- A. Khan, Y. Yuan, and L. Chen. On Uncertain Graphs. Synthesis Lectures on Data
  Management, Morgan & Claypool, 2018. https://doi.org/10.2200/S00862ED1V01Y201807DTM048
- R.-H. Li, Q. Dai, G. Wang, Z. Ming, L. Qin, and J. X. Yu. Improved Algorithms
  for Maximal Clique Search in Uncertain Networks. ICDE, 2019.
  https://doi.org/10.1109/ICDE.2019.00108
