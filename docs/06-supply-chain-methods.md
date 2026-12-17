# 6. Modern methods for supply-chain risk: NER → supplier matching → Tier-N mapping

Written 2026-11-03. Labels: **cited** (paper abstract/listing read this session),
**memory** (literature from memory, not re-checked), **conjecture** (my inference). Sources at the bottom.

## 1. Context: supply-chain risk monitoring

Supply-chain risk platforms typically scan multilingual news, social media, customs and government/NGO data, attach alerts to a
client's suppliers and their sites, score supplier risk, and map tier-2/3+ suppliers from trade data (e.g. bills of lading).
How such systems do NER, matching or tier-N inference is rarely published. This page sketches the standard methods (**memory** / **cited** / **conjecture** as labelled).

## 2. The pipeline these products imply (conjecture, standard architecture)

```
multilingual text ──► NER (ORG/LOC/PER, + facility, product) ──► entity linking to supplier/site master
       │                                                                │
       └──► event detection + risk classification (risk taxonomy) ──────┤──► alert on target(s)
                                                                         │
trade data (BoL, customs) + text relations ──► company resolution ──► supply graph ──► link prediction ──► Tier-N exposure
```

Each stage multiplies errors: an alert is only right when the NER span, the link to the supplier *and* the event class are all right. So entity linking quality matters about as much as NER F1.

## 3. Methods by stage

### A. Multilingual NER (what this repo does)
- **Fine-tuned multilingual encoder** (mmBERT, XLM-R, mDeBERTa): cheap, fast, the right default at millions of docs/day. **Measured here**: mmBERT-small reaches F1 0.76 (all val), but it relies on remembering names. It scores 0.68 F1 on unseen names vs 0.78 on frequent ones (FINDINGS §3).
- **GLiNER / GLiNER2**: a span-matching encoder with entity types given at inference time. Zero-shot new types such as `FACTORY`, `MINE`, `PORT`, `COMMODITY` need no retraining. GLiNER-multi beat ChatGPT zero-shot in most languages. GLiNER2 (EMNLP 2025 demo) adds classification and structured extraction to one CPU-friendly model. **cited**. Community mmBERT-base GLiNER claims +23 F1 over gliner_multi-v2.1 (**vendor-ish, self-reported**).
- **LLM as annotator → distil into an encoder**: the LLM labels low-resource-language text or new types, and a small encoder trains on those labels. This gives LLM quality at encoder cost. **memory** (standard practice since roughly 2023).
- **Gazetteer / dictionary features**: the supplier master list is a huge gazetteer for exactly the names a client cares about. Matching against it attacks this repo's main weakness, unseen names. **conjecture**, but it follows directly from the measured unseen-name gap.
- Product-specific types matter more than PER/ORG/LOC: facility names, addresses, commodities, HS codes, vessel and port names (**conjecture**).

### B. Entity linking / company resolution (the core of "map to full suppliers")
Typical design: **blocking → candidate scoring → clustering**, plus human review at the uncertain margin.
- **Normalisation**: drop legal-form suffixes (GmbH, Co. Ltd, 有限公司), transliterate (CJK/Cyrillic/Arabic → Latin), parse addresses (libpostal, **memory**).
- **Blocking / retrieval**: char-n-gram TF-IDF plus multilingual sentence embeddings over an ANN index. A bi-encoder retrieves candidates and a cross-encoder reranks them (BLINK / ReFinED style, **memory**).
- **Pairwise matcher**: **Ditto** frames matching as sequence-pair classification with a pretrained LM. It reports 96.5% F1 on 789K/412K-record company datasets (**cited**). **LLM matchers** (Peeters, Steiner & Bizer, EDBT 2025) match fine-tuned PLMs with zero or few examples and hold up better on unseen entities (**cited**). Cost-efficient pattern: run a cheap matcher on every pair and send only uncertain pairs to the LLM (**conjecture**).
- **Probabilistic record linkage**: Fellegi–Sunter via Splink. It is interpretable and needs no labels, which makes it a strong baseline (**memory**).
- **Anchor IDs**: LEI/GLEIF, OpenCorporates, Wikidata, DUNS, VAT/registry numbers. Linking to them also gives parent/subsidiary trees, which you need to roll exposure up from site to group (**memory**).
- **Context for linking from news**: co-mentioned location, industry and product disambiguate cases like "Foxconn Zhengzhou" vs the group (**conjecture**).

### C. Event detection & risk classification
- **Multilabel classification** over the risk taxonomy, using a fine-tuned encoder for volume and zero-shot NLI or an LLM for new or rare classes (**memory**).
- **Story clustering / dedup**: embedding clustering across languages turns one event reported 500 times into one alert. This also sets the time-to-alert (**memory**).
- **Geoparsing**: toponym resolution to GeoNames links events to sites by distance (floods, strikes, port closures) even when no company is named (**memory**).
- **Event–entity role**: whether the named company is the *subject* of a violation or only mentioned. This is a relation or argument-extraction task, and it is where precision is won (**conjecture**).

### D. Supply relations from text
- **Wichmann et al. 2020 (IJPR)**: a deep classifier labels buyer→supplier relations in news and builds rudimentary maps. This is the first real NLP supply-map paper (**cited**).
- **AlMahri, Xu & Brintrup 2024**: a zero-shot LLM NER+RE pipeline builds a supply-chain knowledge graph from public sources. Case study: EV batteries and critical minerals, reaching beyond tier-2. The abstract gives no metrics (**cited**).
- Good text sources: annual reports and 10-K "major customer" disclosures, brands' published supplier lists, sustainability reports, press releases (**memory**).

### E. Tier-N reconstruction from trade data
- **Bill of lading** gives shipper → consignee + goods description + HS code + ports. Name fragmentation is the hard part: one firm appears under many consignee strings, so B is a prerequisite (**cited**, 2026 working paper; author unverified).
- **Product-level inference**: about 1B cross-border firm transactions (20M firms) infer each product's input set "piecemeal". You can then predict likely tier-2 links from HS input–output structure where none are observed (arXiv 2508.12315, **cited**).
- **Network reconstruction review** (arXiv 2310.00446): covers which data exists, what is missing, and how to evaluate reconstructions (**cited**).
- **Link prediction with GNNs**: Kosasih & Brintrup (IJPR 2022) treat visibility as link prediction on an automotive network. A GNN beats baselines, with Integrated Gradients for explanations (**cited**). A 2021 R-GCN knowledge-graph version and a 2025 **neurosymbolic** version (on par with black-box models, more explainable) also exist (**cited**). Caveat from the paper: it treats the graph as undirected (**cited**).
- **Output should be probabilistic**: edges carry confidence and provenance (observed BoL / disclosed / text-extracted / predicted). Exposure then means expected impact over uncertain paths, not a hard tree (**conjecture**). Platforms commonly expose these as separate tier-N, commodity and exposure views (**conjecture**).

### F. Cross-cutting
- **Human-in-the-loop + active learning**: analysts confirm uncertain links and alerts, and their labels feed back into training (**memory**).
- **Calibration**: thresholds per risk class and per client, because a false alert costs analyst time (reviewers flag alert volume as a weakness, **cited**).
- **Evaluation hygiene**: near-duplicate news across splits inflates scores. This repo measured 14.6% of validation docs duplicated in train (**measured**, FINDINGS §1).

## 4. How this exercise connects
- The NER exercise is stage A. The key finding, a 10-point F1 gap on unseen names, is exactly where supply-chain monitoring operates: long-tail tier-2/3 suppliers in local languages.
- The lever is therefore not more NER tuning. It is **NER + entity linking against a known supplier universe** (gazetteer features, retrieval-augmented linking), plus zero-shot types (GLiNER2) for facilities and commodities (**conjecture**).

## 5. Brintrup group (Cambridge IfM, Supply Chain AI Lab): paper by paper
One group with one thread running through 2018–2026: **"Digital Supply Chain Surveillance"**. The idea is to infer hidden supplier dependencies from outside data instead of supplier surveys. Both halves of the supply-chain mapping problem appear: text → map (NLP), and graph → missing links (link prediction).

| Year | Paper | Method | Data | Result | Evidence |
|---|---|---|---|---|---|
| 2018 | Brintrup, Wichmann, Woodall, McFarlane, Nicks, Krechel (Boeing). *Predicting Hidden Links in Supply Networks*, Complexity | Hand-built topological features + Naïve Bayes / logistic regression ("SNLP") | Automotive network | Best features: supplier's existing link count and outsourcing associations / product-portfolio overlap. No supplier data-sharing needed | cited (abstract); numbers not read |
| 2020 | Wichmann, Brintrup, Baker, Woodall, McFarlane. *Extracting supply chain maps from news articles using deep neural networks*, IJPR 58(17) | Deep classifier labels buyer→supplier relations in sentences, then draws the map | News / blogs | Proposed to auto-generate rudimentary maps, verify existing ones, add suppliers | cited (abstract); full text 403, no metrics read |
| 2021 | Aziz, Kosasih, Griffiths, Brintrup. *Data considerations in graph representation learning for supply chain networks*, ICML 2021 workshop (arXiv 2107.10609) | Heterogeneous KG + learnable embeddings, **R-GCN** link prediction | Global automotive network | Claims SOTA; no numbers on abstract page | cited (abstract) |
| 2022 | Kosasih & Brintrup. *A machine learning approach for predicting hidden links in supply chain with GNNs*, IJPR 60(17) | GNN link prediction (buyer-unknown supplier links); **Integrated Gradients** for explanations | Real automotive network | "Outperforms existing algorithms"; graph treated as **undirected** (acknowledged simplification) | cited (abstract); AUC not found |
| 2024 | Kosasih, Margaroli, Gelli, Aziz, Wildgoose, Brintrup. *Towards KG reasoning for SC risk management using GNNs*, IJPR 62(15) | Neurosymbolic: GNN + KG reasoning; **multiple relation types**: company–product–capability–certification | Automotive + energy | Moves from "who supplies whom" to queries like "who could make X" / certification gaps / concentration in disaster regions | cited (abstract) |
| 2025 | Kosasih & Brintrup. *Towards trustworthy AI for link prediction in SC KG: a neurosymbolic reasoning approach*, IJPR 63(6) | Neurosymbolic learning + reasoning (rule-like, explainable) | Automotive + energy benchmarks | On par with black-box SOTA, plus explainability and complexity analysis. Motivation: practitioners don't trust black boxes | cited (abstract) |
| 2024 | AlMahri, Xu, Brintrup. *Enhancing SC visibility with KGs and LLMs* (arXiv 2408.07705) | **GPT-4 zero-shot** NER+RE in one prompt, second prompt for entity disambiguation, Neo4j | 1,277 Wikipedia sentences (EV makers, battery suppliers, mines) | Accuracy: NER 0.95, RE 0.82 (`suppliesTo` lowest 0.71), disambiguation 0.98. **Precision-style only, recall not measured** (no gold standard). Node counts inconsistent between sections. Tier-2/3 shown by example (Audi → Ganfeng Lithium → mines) | cited (full HTML) |
| 2026 | Long, Zhao, Zheng, Brintrup. *Helicase: uncertainty-guided SC KG construction with multi-agent LLMs* (arXiv 2605.26835) | Planner + web-search / reasoning / coding agents, verification loops, **per-fact uncertainty** (action/trajectory/memory) | New benchmark **SCQA**: 80 queries, single- vs multi-hop × high/low visibility | Q4 graph-F1 **0.85** vs Claude Opus 4.6 0.63, ReAct 0.32. Multi-hop Q3 acc 1.00 vs 0.55. Ablation: single agent drops G-F1 to 0.45. Cost $0.20–0.45/query. LLM judge (>90% agreement on 20-query audit). **No variance/CIs** | cited (full HTML) |

**What the thread implies for supply-chain risk platforms (conjecture):**
- Ontology is the lever. Moving from company-only graphs to company–product–capability–site–certification lets link prediction use the commodity graph (HS codes from bills of lading) as a structural prior. That is why a commodity graph matters.
- Explainability decides adoption (2022 IG, 2024/2025 neurosymbolic). A predicted tier-2 link has to show *why*: a shared product, a co-located site, a BoL trace.
- The LLM papers are weakly evaluated. 2024 has no recall, and 2026 has no variance and an LLM judge. Helicase also names relevant failure modes: recycled sources inflate consensus, and SEO-poisoned content can pass. Source independence and provenance tracking are open problems.
- A realistic production pattern: a cheap encoder for NER/RE at volume, GNN/neurosymbolic link prediction on the resolved graph, and agentic LLM investigation only on demand for high-value queries. This matches the cost gap: about $0.3/query vs roughly free per doc.

## 6. Production architecture: LLM for investigation and labelling, narrow models in bulk
This is the working hypothesis, and the papers above fit it (**conjecture**, design reasoning):
- **LLM roles**: (a) labelling the first dataset under fixed annotation rules, and (b) on-demand investigation of specific high-value queries (Helicase-style). LLMs are not used for bulk runs, because of cost, non-determinism and traceability.
- **Bulk**: narrow, targeted classifiers (NER encoder, risk-class classifier, pairwise matcher, GNN link predictor) run on every document, pair and edge.
- **Deferral**: low-confidence or emerging-class cases go to an LLM, and a human reviews the critical ones.

Mapping: AlMahri 2024 is effectively the labelling stage, Helicase 2026 is the investigation stage, and Kosasih 2022–25 are the bulk graph models.

Refinements:
1. **Low confidence alone will not surface a new class.** A narrow classifier tends to put out-of-distribution input *confidently* into an existing class. So deferral also needs novelty detection (embedding drift, clusters of unlabelled docs far from the training data) and a small random audit sample. In this repo, name memory accounts for a 10-point F1 gap (0.68 unseen vs 0.78 frequent, **measured**). Whether those errors are confident is **untested**, and cheap to check: confidence histogram of errors on unseen names.
2. **Route on expected cost, not probability.** Expected cost ≈ P(error) × impact (risk-class severity × supplier criticality). A 0.8-confidence forced-labour hit on a critical tier-1 supplier still goes to a human. Thresholds are set per class and per criticality band.
3. **Close the loop.** Every LLM or human decision on a deferred case becomes a training label, and the narrow model retrains, so the deferral rate falls over time (active learning). Traceability: log model version, prompt hash, inputs and output for every LLM call. Temperature 0 is not deterministic, so the logged output is the record.
4. **Distillation inherits the labeller's biases.** Systematic LLM errors, especially in low-resource languages, transfer to the narrow model. Keep a human gold set to measure the LLM labeller itself. Guideline ambiguity is a hard ceiling: in this dataset only 40% of repeat mentions are tagged (**measured**, FINDINGS §1).
5. **Not every stage is a classifier.** Entity resolution is pairwise and link prediction is graph-based. Deferral works the same way: uncertain pairs and predicted edges go to an LLM or an analyst.

Cost check (**arithmetic**, assuming 3M docs/day): 1% deferral = 30k LLM calls/day. That is affordable, and bulk volume is where the narrow models pay off.

## 7. The graph(s): proposed schema
The schema below is **conjecture**, built from common supplier/site/tier-N/commodity/exposure concepts and the papers in §5.

```
Mention ──links_to(p_match)──► LegalEntity ──subsidiary_of(own %)──► LegalEntity
                                   │  ▲
                        operates   │  │ supplies(product/HS, volume, value, freq, time, source, p_exists)
                                   ▼  │
                                  Site ──located_in──► Region/Country
                                   │
                         produces / capable_of
                                   ▼
                          Product/HS ──input_of(share)──► Product/HS
Event ──affects(severity, time, p)──► Site | LegalEntity | Region
Certification, Person(director/owner) ── edges to LegalEntity  (sanctions, UFLPA)
```

Design points:
1. **"Known entity → company" is the linking layer, not the supply graph.** Surface mentions ("Foxconn Zhengzhou") map to a LegalEntity or Site with a match probability. NER (this repo) and entity resolution (§3B) only feed this layer.
2. **Supply edges are directed, ideally site→site.** Disruptions hit sites (a flood hits a plant, not "Foxconn"). Exposure rolls up to group level via `subsidiary_of`.
3. **Keep existence and intensity as separate edge attributes.**
   - `p_exists` + `source`: observed BoL > disclosed > text-extracted > predicted.
   - Intensity: true production volume is rarely known. BoL gives proxies (shipment count, kg, declared value, recency), but only for sea freight into countries that publish BoL data.
   - Merging them into one weight confuses "probably exists, small" with "certain, huge".
4. **The product layer makes prediction possible.** `input_of` edges (HS input–output, arXiv 2508.12315) create slots: if a site makes cathodes, *someone* supplies lithium. Link prediction fills that slot. This is the commodity graph and the multi-relation schema of Kosasih et al. 2024.
5. **Each client's view is a rooted subgraph.** Client → tier-1 (from the client's supplier list) → tier-N (observed + predicted). Exposure = event risk propagated upward along paths, ≈ Σ over paths of risk(node) × Π p_exists × dependence share. Cycles exist, so it is not a strict tree: cap path length or iterate to a fixed point.
6. **Everything is time-stamped.** Edges and events carry validity windows. A 2019 shipment is weak evidence of a 2026 link. The 2024 LLM paper names its static KG as a limitation (**cited**).

## Sources
- Wichmann et al. 2020: https://www.repository.cam.ac.uk/handle/1810/302071
- AlMahri, Xu, Brintrup 2024: https://arxiv.org/abs/2408.07705
- Kosasih & Brintrup 2022: https://ideas.repec.org/a/taf/tprsxx/v60y2022i17p5380-5393.html ; 2021 KG version: https://www.arxiv.org/abs/2107.10609 ; 2025 neurosymbolic: https://econpapers.repec.org/RePEc:taf:tprsxx:v:63:y:2025:i:6:p:2268-2290
- Supply network reconstruction review: https://arxiv.org/pdf/2310.00446v1.pdf ; global production network: https://arxiv.org/abs/2508.12315
- BoL name fragmentation: https://kirchnerdata.com/blog/name-fragmentation
- Ditto: https://arxiv.org/abs/2004.00584 ; LLM entity matching (EDBT 2025): https://arxiv.org/abs/2310.11244
- GLiNER: https://arxiv.org/abs/2311.08526 ; GLiNER2 / wiki: https://github.com/urchade/GLiNER/wiki
- Brintrup et al. 2018: https://doaj.org/article/b94a38dbf1064401a2b10e3e6429984c ; Kosasih et al. 2024 KG reasoning: https://ideas.repec.org/a/taf/tprsxx/v62y2024i15p5596-5612.html ; Helicase 2026: https://arxiv.org/abs/2605.26835
