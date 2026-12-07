# Literature audit through December 2026

Search date: 7 December 2026.
Sources: PubMed (via the PubMed MCP server) and web search.
PubMed query: ("cocrystal" OR "cocrystals") AND (predict*) AND ("machine learning"),
date range 2026/01/01-2026/12/31, 60 records returned, 25 screened in detail.

Only abstracts and bibliographic metadata were read for the records below.
Full texts were not retrieved, and no claim here depends on full-text content.

## Records published in 2026 that bear on this manuscript

### 1. Ghanavati, Moosavi and Rohani (2026)
A Multimodal Semi-Supervised Learning Framework for Pharmaceutical Cocrystals
Prediction. J. Chem. Inf. Model. 66(15), 8942-8955.
DOI 10.1021/acs.jcim.6c01386

Relevance: HIGH. Published in the target journal during our review period. The
abstract states that experimental databases overwhelmingly report successful
cocrystals while unsuccessful attempts are rarely documented, that this creates
biased data sets, and that the resulting models make "overly optimistic and
unreliable predictions when applied to new chemical systems". This is an
independent 2026 statement of the class-composition problem that our Section 3.4
quantifies. Their remedy is different from ours: they construct high-confidence
pseudo-negatives and fine-tune a pretrained graph attention network, whereas we
hold the data fixed and vary the evaluation protocol and the base rate.
ACTION: cite in the Introduction as independent and concurrent recognition of the
class-composition problem, and in the Discussion as a complementary remedy.

### 2. Liu, Liu, Du, Zheng, Yang and Gao (2026)
Explainable Machine Learning for Efficient Cocrystal Prediction: Leveraging
Morgan Fingerprints to Decode Local Structure-Cocrystal Formation
Relationships. J. Phys. Chem. A 130(17), 3494-3510.
DOI 10.1021/acs.jpca.6c00365

Relevance: HIGH. A 7,700-pair data set, five fingerprint-based models, and a
reported accuracy of 97.16 per cent with an F1 of 98.35 per cent on an
independent test set, with 10-, 5- and 3-fold cross-validation. The abstract
describes no component-disjoint or cold-start partition. It is therefore a 2026
instance of the reporting practice this manuscript addresses, in a data set of
almost exactly the size of ours.
ACTION: cite in the Introduction as evidence that random-partition reporting
remains current practice through 2026. Describe the study factually, without
asserting that its result is incorrect; the point is that the partition used
determines what the number means.

### 3. Zeng, Peng, Zhang, Guo and Cai (2026)
Accelerating pharmaceutical cocrystal discovery via in silico screening:
prediction of formation and properties. Drug Discov. Today 31(5), 104773.
DOI 10.1016/j.drudis.2026.104773

Relevance: MEDIUM. A 2026 review of knowledge-based, physics-based and machine
learning screening. Useful as the current review citation in the Introduction,
replacing older review references.

### 4. Ye, Wang and Zhang (2026)
ML-Driven Pharmaceutical Cocrystal Technology: Advances in Screening, Property
Prediction and Applications. AAPS PharmSciTech 27(1), 63.
DOI 10.1208/s12249-025-03266-6

Relevance: MEDIUM. A second 2026 review. Cite alongside record 3.

### 5. Luan et al. (2026)
Machine Learning Accelerates Crystallization for Structure Determination.
Angew. Chem. Int. Ed. 65(25), e1218503.
DOI 10.1002/anie.1218503

Relevance: MEDIUM. Reports an MCC model with over 95 per cent prediction
accuracy and, importantly, prospective experimental validation: 114 successful
co-crystals among 120 predicted compounds. The application is the crystalline
mate strategy for structure determination rather than pharmaceutical formability,
and the chemical space is narrower.
ACTION: cite in the Discussion as an example in which a high reported accuracy
was followed by prospective experimental confirmation in a restricted chemical
domain. This is a fair counterweight and should not be omitted.

### 6. Alotaibi et al. (2026)
Utilization of advanced machine learning models for analysis of pharmaceutical
cocrystals by prediction of solubility parameters using Dragonfly algorithm
optimization. Sci. Rep. 16(1).
DOI 10.1038/s41598-026-58509-8

Relevance: LOW for this manuscript. A regression study on 181 samples predicting
Hansen solubility parameters, not formability classification. Not cited.

## Consequences for the manuscript's novelty statement

1. Yu et al. (2025, DVL-CC) already reported performance under cold-start
   partitions, and that fact is acknowledged in the revised manuscript. We do not
   claim priority for the observation.
2. Ghanavati et al. (2026) independently identify the class-composition problem
   in this journal. We do not claim priority for that observation either.
3. Neither of those studies, and none of the 2026 records above, reports the
   joint, factorial analysis this manuscript provides: the same curated data and
   the same models evaluated under four partition protocols, with a
   training-size-matched control that separates the effect of reduced training
   data from the effect of unseen components, with enrichment reported against
   its arithmetic ceiling, and with a controlled base-rate sensitivity analysis.
4. Record 2 shows that accuracies above 97 per cent under random partitions were
   still being reported in 2026. The manuscript's contribution is therefore
   framed as quantification and reporting practice, not as discovery.

No priority claim of the form "first", "no published model" or "never reported"
is used anywhere in the revised manuscript or response.
