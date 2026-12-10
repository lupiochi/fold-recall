# WP3 prior art and novelty map (as of 2026-12-09)

Method: web search and fetch only, no cluster use. Most 2026 items were seen only as search snippets or secondary news (aiweekly, emergent.sh, Digg). Those are marked. Items fetched from arXiv abstract pages are marked VERIFIED. Nothing here is checked against full texts unless stated.

## 1. Nearest prior work by theme

| Work | ID / URL | Date | What it shows | Status |
|---|---|---|---|---|
| RumiFold: Teaching an LLM to Natively Fold Proteins | arXiv 2611.29444, https://arxiv.org/abs/2611.29444 | submitted 22 Nov 2026 (Lu, Bau, Jin) | Frozen Qwen3-8B + LoRA + frozen ESM-C encoder, two folding passes, linear coordinate head. Abstract claims folding "comparable to ... SimpleFold"; SOTA on GO prediction. | VERIFIED (abstract). Benchmark numbers only from secondary sources (FoldBench 0.840, ESMFold bar higher in its Fig. 3, per user brief). |
| Calpha: Toward Native Biomolecular Intelligence | arXiv 2611.20986, https://arxiv.org/pdf/2611.20986 | Nov 2026 (SJTU) | Qwen3.5-9B reads sequence + ESM2-3B residue features; emits a token that calls a pretrained SimpleFold structure head. Single-chain only. Reported TM 0.808 (FoldBench-334), 0.900 (CAMEO-like), 0.635 (CASP16 domains); drops on 300-600 residue chains; MMLU-Pro 77.4 to 70.3 after protein training. | Seen in search and secondary coverage only (aiweekly, emergent.sh). Numbers UNVERIFIED. Code repo unconfirmed. |
| AgentFold: Closed-Loop Agentic Search for Protein Folding Model Design | arXiv 2608.26747, https://arxiv.org/pdf/2608.26747 | 27 Aug 2026 | Multi-agent code-evolution loop starting from ESMFold; about 80 variants, 5,000 GPU-h; best lDDT +7.5% over independent Codex proposals at matched compute. Code: github lmqfly/AgentFold. | Search abstract only. This is agents changing the folder, not calling it. |
| Dream-Folding-Bench | no primary found | early Dec 2026 (sources disagree: 3 or 4 Dec) | 12 coding agents, 53 CASP16 targets, 3 h, 1 CPU, no neural nets. Top agent (Fable 5.2) GDT_TS 56.9 with database access, 24.1 without; AF3 85.4. Agents converge on template modelling. | Secondary news only (aiweekly, emergent.sh, explainx). UNVERIFIED. Must find the primary before citing. |
| Does Learning Protein Folding Generalize to Broader Reasoning? (Fold2Reason) | arXiv 2609.38879, https://arxiv.org/abs/2609.38879 | 30 Sep 2026 | Post-training on folding QA improves 10 general reasoning benchmarks by +3.2 pp; shuffled/random-structure controls give smaller or negative gains. | VERIFIED (abstract fetch). Relevant to our "does folding teach reading" framing. |
| ProtTeX | arXiv 2503.08179, https://arxiv.org/abs/2503.08179 | Mar 2025 | Structure tokens in one LLM vocabulary; function prediction, conformational generation, design. Structure-prediction accuracy not in abstract. | VERIFIED (abstract). |
| SimpleFold (Apple) | arXiv 2509.18480, https://arxiv.org/abs/2509.18480; code github apple/ml-simplefold | Sep 2025 (v4 exists; ICLR 2026) | Flow-matching folding with plain transformer blocks, no MSA/pair/triangle modules; 100M to 3B; generative ensembles. | Search snippet + Apple page. The "700M" size in RumiFold is not confirmed by my sources. |
| ESM3 / DPLM-2 tokenisers | e.g. arXiv 2611.32168, 2510.00351 | 2025-2026 | Tokeniser critiques; ESM3 decoder variance; DPLM-2 8192 codes. | Secondary snippets only. |
| Runs N' Poses ("Have protein-ligand cofolding methods moved beyond memorisation?") | bioRxiv 10.1101/2025.02.03.636309 | Feb 2025 (reviews 2025) | 2,600 post-cutoff ligand complexes sorted by similarity to AF3 training data; accuracy falls on dissimilar complexes; cofolding largely recalls poses. | Search snippet + PREreview. Full text not read. |
| Mac1 prospective co-folding study | eLife reviewed preprint 110475; DOI 10.64898/2025.12.25.696505 | 2025-12 | AF3, Boltz-2, Chai-1 reproduce about half of post-cutoff Mac1 poses under 2 A; AF3 pose confidence separates true ligands from decoys poorly. | Search snippet. Ligand counts differ by version (551 vs 557). |
| FoldBench (BEAM Labs) | GitHub BEAM-Labs/FoldBench; Nature Communications 2025 | Dec 2025 | Benchmark with post-2024-01 subset; per-engine numbers in its README. | Secondary; numbers UNVERIFIED. |
| Pose-fate / pLDDT vs stability | PLOS Comput Biol 10.1371/journal.pcbi.1012248 (2023); arXiv 2311.18222 | 2023 | Global pLDDT change vs experimental ddG: PCC -0.17. Local AF2 deformation correlates with ddG on ThermoMutDB subset (not Tsuboyama). | Search snippets. |
| AF3 deformation vs pLDDT | arXiv 2609.24842 ("Towards Accurate Prediction of Mutation-Induced Changes in Protein Structure") | Sep 2026 | AF3 deformation accuracy flat across pLDDT bins; pLDDT >=90 does not help. | Search snippet only. Closest to Angle A. |
| Tsuboyama 2023 and MGnify stability set | Nature 620:434 (2023); Rocklin lab release 26 May 2026 (1.8M domains, 60-80 aa) | 2023; 2026 | Stability data used mostly for training (ESMtherm, MutateEverything). No AF2/ESMFold sensitivity benchmark on Tsuboyama found. | Search snippets. |
| Agents calling folding tools | ABLE benchmark, arXiv 2609.05818 (NeurIPS 2025); Agent Rosetta arXiv 2603.15952; TourSynbio ESMFold agent; NVIDIA BioNeMo skills | 2025-2026 | ABLE: 15 frontier models, 7 refused; tool-use planning inconsistent. Agent Rosetta validates with ESMFold and AF3. | Search snippets. |
| Consensus / quality for single-sequence predictors | none found | - | ESMFold confidence caveats (ChimeraX docs); no template-retrieval or multi-predictor agreement study found. | Gap, but search was thin. |
| Recall vs reasoning (frontier LLM, folding) | LessWrong "frontier models fold proteins with recall not reasoning" | 2026 | Single informal test: fold family recognised 7/8 vs 6/17 otherwise. | Partial snippet. Informal. |

## 2. Five candidate angles

| Angle | Nearest prior work | What is already shown | Is ours new? | Scoop risk | Verdict |
|---|---|---|---|---|---|
| A. Do structure engines read a substitution? Matched pairs, causal masking | pLDDT vs ddG (PCC -0.17); AF3 deformation (2609.24842); Mac1 and Runs N' Poses for ligands; Calpha/RumiFold do not test it | Confidence is weakly tied to stability effects. No matched-pair, causal-masking test across engines found on Tsuboyama data. | Yes, the matched-pair plus masking design with leakage control is new in what we found. | Medium. The AF3-deformation group could extend to Tsuboyama. | Possible, leaning strong if run on 4+ engines with the masking control. |
| B. Leakage-stratified post-cutoff monomer benchmark with relatedness curves and lookup baseline | Runs N' Poses (ligand, stratified by similarity); FoldBench post-2024 subset; CHANRG (RNA structural leakage, Mar 2026); protein-interaction leakage (2024) | Stratification by similarity is standard for cofolding. For monomers, Calpha and RumiFold report only pooled TM. | Partly. Monomer relatedness curves on AF2/ESMFold/Boltz/Chai/OF3 with a template lookup may be new, but the idea is not. | High. Any post-cutoff benchmark group can add this. | Possible, but as a support component, not the headline. |
| C. Multi-engine consensus/router tool with explicit template provenance and calibration | colabfold-cuda already runs AF2, OpenFold3, Boltz-2, Chai-1, Protenix-2, RoseTTAFold3, ESMFold2.1 from one JSON; ColabFold runs AF2/AF3-family/ESMFold/BioEmu | colabfold-cuda reports speed only; it reports no structure accuracy numbers. Consensus or calibration not found. | As a runner, no (colabfold-cuda covers it). As a calibrated provenance router, plausibly yes. | High for "multi-engine tool"; low for calibration. | Weak as a tool; possible only if the claim is calibration with provenance. |
| D. LLM agent selects/critiques engine outputs | ABLE; Agent Rosetta; TourSynbio; NVIDIA BioNeMo; AgentFold (agents evolving the folder) | Agents calling tools are studied; agents picking outputs are not clearly covered. | Partly. | High. | Weak as a headline. |
| E. LLM-native folder at small scale (our own trained head) | RumiFold (ESM-C + Qwen3-8B); Calpha (Qwen3.5-9B + SimpleFold head); ProtTeX; Fold2Reason | Native folding by LLMs already reaches about 0.8 TM in the 2026 reports, with a 1-9B model. | No as a folder. Yes as the "reading vs recall" probe on our trained head. | High, and our small head will look weak next to RumiFold and Calpha. | Weak as a folder claim; possible as the probe of parts 1-2. |

## 3. Recommendation

Most defensible single paper: **Angle A as the core, Angle B as the control, the parts 1-2 LLM work as the framing**. Title idea: "Do structure predictors read a substitution or recall the fold?" Design: matched Tsuboyama pairs on ESMFold (plus ESMFold2.1 if it runs), AF2, Boltz-2, Chai-1 and OpenFold3, with causal masking of the substituted residue and a template-lookup baseline. Use relatedness strata for the recall axis. Drop the multi-engine tool claim, because colabfold-cuda covers the engine-runner space. Frame the LLM results as the same question asked of language models.

Do not claim: a new state-of-the-art fold, a new LLM folder, or a new multi-engine runner.

## 4. Three papers to cite and not contradict

1. **RumiFold**, arXiv 2611.29444. Our parts 1-2 and Part 3 sit next to it. Our TM numbers must not be presented as contradicting its "comparable to SimpleFold" claim; compare on the same benchmark or say so.
2. **Calpha**, arXiv 2611.20986. Closest "LLM calls a folding head" work. It reports the 300-600 residue weakness and the general-ability cost; cite these as stated by the authors and check its tables first.
3. **Runs N' Poses**, bioRxiv 10.1101/2025.02.03.636309. The established similarity-stratified recall argument for co-folding. Our leakage stratification must be described as extending it to monomers, not as the first.

Also verify before the paper: the Dream-Folding-Bench primary source (currently news-only) and the colabfold-cuda accuracy claims (page reports none).

## 5. Confidence and what would change my mind

Confidence: medium on the map, low on exact numbers (most 2026 numbers are secondary). The map could change if (a) a 2026 paper already runs matched-pair masking on Tsuboyama across engines (the AF3-deformation paper is the nearest, and I read only its snippet), or (b) Dream-Folding-Bench or Calpha's primary tables show our monomer relatedness curves already published.

Gaps: no full-text reads of RumiFold tables, Calpha, Dream-Folding-Bench, or the colabfold-cuda GitHub repos (not fetched; time budget). Not checked: ESMFold2 release details (HF model cards inconsistent in dates and org names).
