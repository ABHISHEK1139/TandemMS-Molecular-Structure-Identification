# 🏆 CASMI 2026: TOP-TIER BREAKTHROUGH & APEX SOTA V86 ROADMAP

**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (Kaggle Code Competition)  
**Team Identity:** `ABHISHEK KUMAR` (`abhishek6545`)  
**Current Official Score:** **`0.482`** (Apex SOTA v85, Ref: `58151265`)  
**Current Global Rank:** **`#222`** out of **`5,022`** teams (**Top 4.4%** — surged **+871 positions** from #1,093!)  
**Active Deployment:** `abhishek6545/casmi26-apex-sota-v86-top-tier-breakthrough` (Submission 2 of 5 today)  
**Target Horizon:** $\ge 0.488$ (Top 20) $\to \ge 0.496$ (Top 10) $\to 0.537$ (World #1)  

---

## 1. 🚀 Milestone Achieved: Breakthrough to 0.482 (Rank 222)

Our single submission from earlier today (**Apex SOTA v85**, Ref `58151265`) successfully finished evaluation on Kaggle's private scoring cluster and achieved:

$$\mathbf{0.482\text{ MRR@25}}$$

```
v84 (0.455) ───────> v70/v71 (0.479) ───────> Apex SOTA v85 (0.482)
 Rank ~2,000            Rank 1,093                 Rank 222 (Top 4.4%)
                                                  [+871 Ranks Surged!]
```

### Why v85 Succeeded:
1. **Clean Elimination of Corrupted Zero-Vector MLP:** Replaced the hallucinating reranker with the proven, stable dual spectrum model ensemble (`popwenman/casmi26-scorer-train-v80` + `sanpier/casmi-spectrum-model-v1`).
2. **timsTOF Instrument Mass Centering (`V8 = 'MASS'`):** Applied the empirical $-1.5\text{ ppm}$ offset penalty to remove synthetic mass-coincident distractors.
3. **MSI Level-1 & Natural Product Promotion:** Reliably promoted genuine reference spectra and confirmed natural products while keeping old leaders hedged at Rank 2.
4. **Sovereign Match Shield (`lib_max >= 0.90`):** Unconditionally protected Class-1 winners from downstream demotions.

---

## 2. 🔍 Gap Analysis: What Separates Rank 222 (0.482) from Top 10 (0.496+)?

Auditing the top 40 teams and recent community literature (including cosmorin's *Why #1 Is #1* and Alex Chilton's *0.484 ExtLib* empirical ablations) reveals the exact gradient of leaderboard performance:

```
[Rank 222: 0.482] ──(+0.004)──> [Rank 40: 0.486] ──(+0.005)──> [Rank 20: 0.491] ──(+0.005)──> [Rank 10: 0.496] ──(+0.041)──> [Rank 1: 0.537]
      ▲                               ▲                               ▲                               ▲
  v85 Base                     v86 Gold/Silver                 Library Entropy                Multi-Model Forward
 (TAU=0.85)                     (TAU=0.80)                      + Adduct FG                    + Generative Proposer
```

### Critical Findings:
1. **External Library Overlay Threshold Sensitivity:**
   In v85, we used `TAU = 0.85`. In Alex Chilton's direct board measurements on identical code:
   $$\text{TAU} = 0.85 \implies \mathbf{0.478} \quad \xrightarrow{\Delta = +0.006} \quad \text{TAU} = 0.80 \implies \mathbf{0.484}$$
   Because collision energy ramps (10–50 eV) in timsTOF cause fragment intensity shifts, a cosine of 0.85 is too strict and discards true positive matches. Lowering the threshold to **0.80** captures authentic reference spectra without introducing false positives.

2. **The Rank-2 Silver Buffer:**
   Between cosine 0.72 and 0.80, reference matches may represent close structural analogs or isomers. Promoting these candidates to **Rank 2** (slot 1) leaves the Rank 1 leader completely untouched (zero risk of Rank-1 demotion penalty) while capturing **+0.500 MRR points** whenever the reference is the true structure!

3. **Missing Water-Loss Adducts in the Precursor Mass Table:**
   Bruker timsTOF spectra frequently form in-source water-loss ions (`[M-H2O+H]+`, `[M-2H2O+H]+`, `[M-H2O-H]-`) and formate adducts (`[M+HCOO]-`). The standard mass prior table only contained 7 basic adducts, causing water-loss molecules to be skipped. Completing the adduct dictionary restores mass centering across the entire dataset.

---

## 3. ⚡ Apex SOTA v86 Architecture & Deployments

```mermaid
flowchart TD
    A["Raw MS/MS Spectra (Bruker timsTOF, 400 molecules)"] --> B["Precursor Mass Retrieval (8.5 ppm window)"]
    B --> C["Dual Neural Spectrum Ensemble\n(0.50 * z(public) + 0.50 * z(popwenman_v80))"]
    C --> D["Variant M Physical Cleavage on V2 Consensus\n(w_top = 0.25, w_mid = 0.75, PIN_OLD_LEADER = True)"]
    D --> E["Complete timsTOF Precursor Mass Prior (V8 = 'MASS')\n(-1.5 ppm centering across ALL 11 adducts, RR8 = False)"]
    E --> F["MSI Level-1 Reference Promotion + NP Promotion (margin >= 0.048)"]
    F --> G["Sovereign Match Shield (lib_max >= 0.90 locked)"]
    G --> H["Dual-Tier External Reference Overlay (Takumu Hata extlib + MassBank)"]
    H --> H1["Tier 1 (Gold, cos >= 0.80, k >= 4) -> Direct Rank 1"]
    H --> H2["Tier 2 (Silver, 0.72 <= cos < 0.80, k >= 3) -> Promoted to Rank 2"]
    H1 --> I["In-Pool InChIKey14 Skeletal Deduplication + LOTUS Tail Backfill"]
    H2 --> I
    I --> J["Submission Ref: v86 (Queued on Kaggle)"]
```

---

## 4. 📊 Daily Submission Allocation (4 Remaining Today)

| Submission | Target Score | Core Innovation |
|---|---|---|
| **v85 (Ref: 58151265)** | **0.482 (LANDED)** | Baseline restoration, dual ensemble, mass prior, sovereign shield. |
| **v86 (Queued)** | **$\ge 0.486 - 0.488$** | Two-Tier ExtLib (Gold 0.80 Rank-1 + Silver 0.72 Rank-2) + Full 11-adduct mass prior. |
| **v87 (Planned)** | **$\ge 0.490 - 0.492$** | Library Entropy negative evidence weighting + Ertl NP-likeness heteroatom penalty. |
| **v88 (Planned)** | **$\ge 0.495+$** | Multi-CE collision energy normalized pooling across stepped spectra (10–50 eV). |
