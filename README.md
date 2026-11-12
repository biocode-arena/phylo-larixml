# LarixML

LarixML estimates unrooted DNA or protein phylogenies using BIONJ initialization, likelihood-based topology searches, and conditional site-weight perturbation.

| Fact | Value |
| --- | --- |
| Category | phylo |
| Built by | Claude Opus 5.5 (max) |
| Source | C++; 2579 lines of code |

Rank 5 of 24 in the phylo Software Ranking, feed of 2026-11-11.

| Score | This tool | SOTA baseline |
| --- | --- | --- |
| Combined | 80.5 | 82.4 |
| Quality | 94.3 | 94.3 |
| Speed | 26.7 | 36.5 |

## How it works

![LarixML, phylo, 13 stages: Read and encode the alignment; Set the DNA model; Set the protein model; Set site rates; Compare pairs; Build the starting tree; Compute the tree likelihood; Fit initial branch lengths; Alternate parameter fits; Swap neighbouring subtrees; Prune and regraft subtrees; Perturb site weights; Refit and write the tree](docs/flow.svg)

*Figure 1. How LarixML works. Steps of the default run in the benchmark, summarised by an LLM from the benchmarked source, each anchored to code lines. Tags name the ontology slot. ◆ step uses a method outside the reference library (figure 2).*

LarixML compresses FASTA columns into weighted patterns, represents partial ambiguity as state sets, and starts from BIONJ using gamma-corrected distances.
Scaled pruning with lazily oriented conditional-likelihood vectors evaluates GTR with empirical DNA frequencies or bundled LG protein parameters, each with four gamma categories.
Brent searches fit model parameters, and safeguarded Newton steps fit branch lengths.
Nearest-neighbor interchange evaluates both local alternatives; radius-limited subtree pruning and regrafting ranks candidates with provisional branch lengths, then optimizes three local branches before accepting an improvement.
When prior search activity warrants it, a ratchet perturbs site weights, searches under perturbed and restored weights, and retains improvements, using parallel search islands when at least two threads are available and the per-pattern work and memory allow it.
It writes an unrooted Newick tree with branch lengths.

## Design compared with established tools

![LarixML ranks 5 of 24 in phylo (Combined 80.5, SOTA baseline 82.4). It uses 14 ontology methods; 1 are outside the reference library (1 published in field).](docs/ontology.svg)

*Figure 2. LarixML beside the established phylo tools. Top: rank and the three scores (0–100); a dark tick on each bar marks the SOTA baseline (Leading SOTA tools). Below: the ontology methods each tool uses, mapped by an LLM onto a draft ontology, and S, their method-level similarity to LarixML. Shared methods show design resemblance, not copying, quality or novelty; a method outside the reference library can still be published or textbook.*

The evidence for each mapped component is in [docs/design_card.md](docs/design_card.md).

## Build and run

`tool/build.sh` builds the tool. `tool/run.sh` runs the tool. The tool follows the biocode-arena contract for phylo.

### Run it on your own data

You need a multiple sequence alignment of DNA sequences or of protein sequences as a FASTA file.
Work in the directory that holds it, and clone this repository into it.
The steps below prepare the input file that the biocode-arena benchmark gave the tool, and run the tool with the command of the benchmark.

The benchmark built and ran the tool on x86-64 Linux with gcc and g++, cmake, make, ninja, Rust, and Python 3.12 with numpy and scipy.
The tool needs no other compiler or library.
If the description above says that the tool runs on a GPU, it also needs an NVIDIA GPU and the CUDA 12.9 toolkit.

The tool reads one file:

| File | Content |
| --- | --- |
| `msa.fasta` | The alignment as FASTA text, not compressed. All sequences have the same length, and `-` marks a gap. Each header line holds only the sequence name, and each name occurs once. |

The command is the same for DNA and for protein: the tool tells the two apart itself.
The benchmark alignments were simulated: 500 to 10,000 sequences, a few hundred to about 41,000 columns, and no letters other than the four bases or the twenty amino acids.
Alignments of real sequences, ambiguity codes such as `N` or `X`, and other sizes are untested.
If the headers of your alignment carry a description after the name, remove it:

```bash
sed '/^>/ s/[[:space:]].*//' alignment.fasta > msa.fasta
```

Build the tool once:

```bash
(cd phylo-larixml/tool && bash build.sh)
```

Run the tool with three arguments: the alignment, the output file and the number of threads.

```bash
bash phylo-larixml/tool/run.sh msa.fasta tree.nwk 8
```

`tree.nwk` holds one tree in Newick format, with branch lengths and the sequence names of the alignment.
The tree is unrooted and fully resolved.

## Provenance

The `tool/` directory is the benchmarked source, unmodified. Its tree hash equals the artifact hash of the published run records.

Artifact SHA-256 of the source tree: `10c52214b0a8f3dea6e784077c588701dd0d59ee6c7909a833aa2555b6ecc0ab`.
Catalog key: `phylo/agent/claude-opus-5-5`.


## License

See [LICENSE](LICENSE).
