# LarixML 0.1.0

Maximum-likelihood phylogenetic tree builder written from scratch in C++17
(single source file `src/larix.cpp` + the LG matrix in `src/lg.h`). No
phylogenetics program or library is called, linked, vendored or copied; only
the C++ standard library is used. CPU only: no GPU code (no GPU/nvcc was
available during development, so nothing GPU-side could be tested).

* Entry point: `treebuild/run.sh <msa.fasta> <out.nwk> <threads>`
* Build: `treebuild/build.sh` compiles four binaries with g++ -O3
  (`-static-libstdc++`; if that fails, dynamic linking with an rpath to the
  compiler's libstdc++): `larix-native` / `larix-native-f` (`-march=native`)
  and `larix-generic` / `larix-generic-f` (baseline x86-64), ~10 s. The `-f` builds
  store conditional likelihoods in single precision. `run.sh` runs
  `larix-native --selftest` and falls back to the generic build if the native
  one cannot execute on the host (and builds first if `bin/` is missing).
* Output: unrooted, fully binary Newick tree (trifurcating root), branch
  lengths in expected substitutions per site, every input name (names with
  Newick metacharacters are single-quoted). Progress log on stderr.

## Algorithm

1. **Input.** FASTA (multi-line, CRLF tolerant; name = header up to first
   whitespace). Alphabet auto-detected (DNA if >= 90 % of letters are
   ACGTUN). Gaps, `N`, `X`, `?` are missing data; IUPAC nucleotide codes and
   B/Z/J are handled as partial ambiguity. Identical columns are compressed
   into weighted site patterns.
2. **Starting tree.** BIONJ (Gascuel 1997; NJ pair selection with
   variance-weighted distance updates) on gamma-corrected (alpha = 1) JC69
   (DNA) / Poisson (protein) distances computed over pairwise-complete sites
   (bit-parallel popcounts for DNA); pairs without overlap get the maximum
   distance. O(n^3) with a multithreaded, SIMD row-minimum search over a
   compacted float matrix (10,000 taxa: ~20 s). A randomised stepwise-addition
   parsimony tree is implemented as an alternative (`--start 1`), and so is
   BIONJ with delta-method variances that account for the number of shared
   sites (`--vweight 1`); neither beat plain BIONJ after the ML search on the
   gappy test sets, so neither is the default.
3. **Model.** DNA: GTR+G4 with empirical base frequencies; the 5 free
   exchangeabilities (GT = 1) are optimised by Brent coordinate ascent plus a
   joint-scale direction (removes the slow ridge between the rates).
   Protein: LG+G4 (LG exchangeabilities and frequencies, Le & Gascuel 2008).
   Rate heterogeneity: discrete Gamma, 4 equiprobable categories with mean
   rates (Yang 1994); alpha optimised by Brent in log space. Eigen
   decomposition of the symmetrised rate matrix by Jacobi rotations.
   Model parameters are re-optimised before NNI, after NNI, and at the end.
4. **Likelihood engine.** Felsenstein pruning with one conditional likelihood
   vector (CLV) per inner node, oriented lazily (RAxML-style): every CLV
   points to the current focus edge, only CLVs whose orientation is wrong or
   that were invalidated by a topology change are recomputed. Per-pattern
   scaling (2^256 for double, 2^64 for float). Tip lookup tables
   (P x tip-state vector). Kernels vectorised with GCC vector extensions
   (AVX2/FMA with `-march=native`). **Gap skipping:** a subtree that is
   all-gap at a pattern has an all-ones CLV; it is marked with a sentinel
   scale count and never computed or multiplied (big savings on gappy
   alignments, results identical). P matrices are cached by branch length.
5. **Parallelism.** A persistent spinning thread pool; each thread owns a
   contiguous slice of site patterns for every CLV. A whole job (all pending
   CLV updates + evaluation / derivative sums / all SPR candidates of one
   pruned subtree) runs per slice with a single barrier.
6. **Branch lengths.** Newton-Raphson per branch on an eigen-space "sum
   table" (each iteration O(patterns)), with step halving if the likelihood
   drops; bounds [1e-6, 15]. Full passes traverse edges in DFS order so the
   CLV focus moves one edge at a time.
7. **Tree search.**
   * ML NNI rounds: each internal edge, both alternative topologies with the
     central branch optimised; an accepted swap re-optimises the 5 local
     branches. Repeated until no improvement.
   * SPR rounds: every subtree is pruned; all regraft edges within the
     radius are scored in one parallel pass ("lazy" scoring: inserted edge
     split in half, pendant length kept, pruned-tree CLVs built
     incrementally along the DFS; at most 4000 candidates per subtree); the
     best candidate (if within 3 lnL of the current tree) is applied, its 3
     branches optimised, and kept only if the likelihood improves. Rounds
     start at radius 5 and repeat until the gain is negligible; then, if the
     tree was still unstable (>= 0.5 % of n moves at that radius), the
     radius is escalated to 10 and 15 (10 for n > 3000), each escalated
     round capped at 120 s (600 s for n > 3000). Long-range moves matter on
     very gappy alignments (80 % gaps: nRF 0.241 -> 0.223 from escalation).
   * Ratchet (data-perturbation) phase: repeat { upweight a random 30 % of
     the sites (binomial resampling of pattern weights), optimise branches +
     NNI + one SPR round under the perturbed weights, restore the weights,
     optimise branches + NNI + SPR again; keep the tree if the true
     likelihood improved }. This escapes the local optima that SPR/NNI hill
     climbing gets stuck in (on simulated 500-1000 taxon sets it found trees
     with higher likelihood than searches started from the true tree).
     For alignments with small per-pattern work the ratchet runs as K
     independent "islands" (own engine, own pattern weights, T/K threads
     each; K chosen so that K copies of the CLVs fit in min(4 GB, 25 % of
     RAM)) sharing one mutex-protected best tree; the main engine frees its
     CLVs meanwhile. Time budget: 2x the time of the preceding search,
     clamped to [60 s, 10 min] (n <= 3000) or [2 min, 40 min] (larger n),
     halved if the SPR phase moved < 2 % of the taxa and skipped entirely
     below 0.5 % (long, informative alignments where it never paid off); it
     also stops after 20*K consecutive failures.
   * Final SPR round at the escalated radius, model re-optimisation,
     3 branch-length passes.
8. **Memory guard.** CLV memory is estimated after reading the alignment;
   if it exceeds 45 % of the available memory (min of MemAvailable,
   RLIMIT_AS/RSS and cgroup limits) the double binary re-executes its
   single-precision twin (`-f`), halving CLV memory. In float mode the move
   acceptance thresholds scale with |lnL| to stay above rounding noise.

## Development results (own simulations, 8 threads, this machine)

Simulator: `scratch/sim.py` (random coalescent topologies, deep branches,
GTR+G / LG+G with continuous gamma, clade-structured insertion columns and
lineage deletions). nRF = RF / 2(n-3). "base" = NJ + NNI + SPR(radius 5)
only (first working version); "final" = the submitted pipeline.

| set | n x L | gaps | nRF base | nRF final | wall final |
|-----|-------|------|----------|-----------|------------|
| dev mini (supplied) | 60 x 800 DNA | 0 % | 0.140 | 0.088 | 12 s |
| s1 | 500 x 500 DNA | 16 % | 0.197 | 0.185 | 70 s |
| s2 | 1000 x 800 DNA | 36 % | 0.182 | 0.183 | 121 s |
| s3 | 1000 x 1500 DNA | 45 % | 0.142 | 0.130 | 100 s |
| s4 | 800 x 400 AA | 19 % | 0.123 | 0.114 | 103 s |
| s5 | 1000 x 1000 AA | 35 % | 0.104 | 0.101 | 183 s |
| d1000 | 1000 x 1000 DNA | 25 % | 0.143 | 0.140 | 98 s |
| p1000 | 1000 x 600 AA | 24 % | 0.094 | 0.093 | 125 s |
| g80 | 1000 x 2000 DNA | 76 % | 0.241 | 0.225 | 155 s |
| pg80 | 600 x 1500 AA | 78 % | 0.156 | 0.154 | 115 s |
| psm | 1000 x 20000 AA | 49 % | 0.013 | 0.013 | 3.2 min (ratchet skipped: stable), 11.4 GB |
| d10k | 10000 x 1500 DNA | 26 % | 0.099 | 0.095 | 15.9 min, 4.0 GB peak RSS |

Float-storage mode (forced) on s3: same final lnL as double (-506605.0),
100 s, 0.8 GB.

Searches started from the *true* tree end at likelihoods that the final
pipeline matches or exceeds on most sets (s1, s3, d1000), i.e. the remaining
RF error there is mostly due to the limited signal of short, deeply
divergent alignments rather than to the search. The exception is the 80 %-gap
DNA set g80 (true-tree start: lnL -318924.7, nRF 0.171; final pipeline:
-318942.7, nRF 0.225; a radius-15 SPR search from the start reached
-318917.6 / 0.204 but was slower and worse on other sets).

## References (ideas only; no code was consulted or copied)

* Felsenstein 1981 (pruning algorithm); Yang 1994 (discrete gamma);
  Saitou & Nei 1987 (NJ); Le & Gascuel 2008 (LG matrix — numeric values
  taken from the published PAML-format data file `lg.dat`).
* Stamatakis 2006, Kozlov et al. 2019 (RAxML/RAxML-NG: lazy SPR, CLV
  orientation, site-parallel likelihood); Guindon & Gascuel 2003 (PhyML NNI
  with branch optimisation); Price et al. 2010 (FastTree pipeline);
  Nguyen et al. 2015 (IQ-TREE perturbation + NNI search); Nixon 1999
  (parsimony ratchet, the idea behind the weight-perturbation phase).
* Numerical recipes (textbook methods re-implemented): Jacobi eigenvalue
  rotations, regularised incomplete gamma (series / continued fraction),
  Brent minimisation.

## Known limitations

* No GPU kernels (none could be built or tested in the development sandbox).
* On alignments with ~80 % gaps the search can still end well below the
  likelihood reachable from the true tree (g80 above, and a second 80 %-gap
  replicate: -177669 vs -177605); larger SPR radii, a parsimony start and
  overlap-weighted BIONJ did not fix this consistently.
* Time budgets are heuristics tuned on this 8-core AMD EPYC 7543 machine.

## Commands run during development

```
bash treebuild/build.sh
./treebuild/run.sh ../dev/mini/msa.fasta scratch/mini.nwk 8
python3 scratch/rf.py ../dev/mini/true.nwk scratch/mini.nwk     # own RF scorer
python3 scratch/sim.py --n 1000 --L 1000 --alpha 0.8 --gap 0.02 --ins 0.15 --seed 1 --out d1000
python3 scratch/sim.py --n 10000 --L 1500 --alpha 0.7 --gap 0.02 --ins 0.15 --seed 3 --out d10k
python3 scratch/sim.py --n 1000 --L 20000 --protein --alpha 0.7 --gap 0.06 --ins 0.3 --seed 4 --out psm
python3 scratch/sim.py --n 500 --L 500 --alpha 0.6 --gap 0.02 --ins 0.1 --seed 11 --out s1   (s2..s5 similar)
scratch/suite.sh <tag> [options]        # runs the 7-set suite, prints nRF / lnL / time
./treebuild/bin/larix-native <msa> <out> 8 -t true.nwk          # search from a given tree (testing)
/usr/bin/time -v ./treebuild/run.sh scratch/d10k.fasta scratch/d10k.out.nwk 8
LARIX_FORCE_FLOAT=1 ./treebuild/run.sh scratch/psm.fasta scratch/psm.f.nwk 8
```

Developer options (after the 3 positional arguments): `-t tree.nwk`,
`--no-search`, `--radius R`, `--thresh X`, `--topk K`, `--pert N`,
`--pfail N`, `--pfrac F`, `--pspr R`, `--pmode 0|1`, `--ptime S`,
`--islands K`, `--rmax R`, `--nj` (plain NJ instead of BIONJ),
`--start 1` (parsimony start tree), `--vweight 1` (overlap-aware BIONJ). Environment: `LARIX_FORCE_FLOAT=1`,
`LARIX_MEM_GB=x`, `LARIX_QUIET=1`.
