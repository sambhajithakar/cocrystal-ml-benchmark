# Literature audit through December 2026

Search date: 7 December 2026.
Sources: PubMed (via the PubMed MCP server) and web search.
PubMed query: ("cocrystal" OR "cocrystals") AND (predict*) AND ("machine learning"),
date range 2026/01/01-2026/12/31, 60 records returned, 25 screened in detail.

Abstracts and bibliographic metadata were read for every record below. The full
text was retrieved for one record only, number 7, through PubMed Central; every
value attributed to that paper in the manuscript comes from that full text and is
marked as such here. For all other records only the abstract was read, and no
claim in the manuscript depends on their full-text content.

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

Relevance: NOT ESTABLISHED, and the record is NOT cited. This entry came from a
web search, not from PubMed. The identifier returned with it,
DOI 10.1002/anie.1218503, does not have the form Angewandte Chemie DOIs take, and
a PubMed search on 7 December 2026 returned no record matching the title, the
author and the year. The reported figures, an accuracy above 95 per cent and 114
confirmed co-crystals among 120 predictions, could therefore not be verified
against a source we were able to open.
ACTION: do not cite. A paper whose existence we cannot confirm must not appear in
the reference list, however useful the counterweight would have been. If the
correct identifier is found later, the record should be re-checked and the
Discussion may cite it then as an example of a high reported accuracy followed by
prospective experimental confirmation in a restricted chemical domain.

### 6. Alotaibi et al. (2026)
Utilization of advanced machine learning models for analysis of pharmaceutical
cocrystals by prediction of solubility parameters using Dragonfly algorithm
optimization. Sci. Rep. 16(1).
DOI 10.1038/s41598-026-58509-8

Relevance: LOW for this manuscript. A regression study on 181 samples predicting
Hansen solubility parameters, not formability classification. Not cited.

### 7. Liu, Liu, Du, Lan, Zheng, Yang and Gao (2026) -- FULL TEXT READ
Rational High-Throughput Screening of Cocrystals: An Explainable Deep Learning
Framework Based on Morgan Fingerprints and Cross-Attention.
ACS Phys. Chem. Au 6(5), 1203-1219.
DOI 10.1021/acsphyschemau.6c00065

Relevance: HIGHEST of all records. This is the paper Reviewer 1 showed we had
described incorrectly, so the full text was retrieved (PubMed Central
PMC13614126) and the following were read directly from it rather than inferred:

  - the full data set is 7,736 records, 6,697 positive and 1,039 negative,
    partitioned 7:1:2 by stratified sampling (our first revision wrongly called
    7,736 the size of the training set; corrected in the Introduction);
  - a separate external set of 672 records, 456 positive and 216 negative, built
    from the literature with every record containing a molecule of the main data
    set excluded, so it is molecule-independent by construction;
  - balanced accuracy 0.9507 on the internal test split and 0.9458 on that
    external set, with AUC 0.9878 and 0.9811 respectively.

Relevance to the central result: this is a second, independently built deep pair
model whose balanced accuracy falls by 0.005 when the evaluation set is made
molecule-independent, where our tree ensembles on per-molecule descriptors lose
0.171 to 0.185 on identical folds. It therefore corroborates the DIRECTION of the
representation effect reported in Section 3.11. It does not corroborate the SIZE,
because their external set differs from their training folds in composition and
base rate (0.679 against their own) and is not a paired comparison on identical
folds.
ACTION: cite in the Introduction for the accurate description of their split, and
in Section 4.3 for the comparison above, stating explicitly that the comparison
is not paired.

### 8. Li, Liu, Xu, Ding and Jiang (2026)
Transfer learning-based multimodal prediction for efficient screening of
afatinib co-amorphous systems. Int. J. Pharm. 705, 127510.
DOI 10.1016/j.ijpharm.2026.127510

Relevance: MEDIUM, and new to this search. Transfers molecular graph
representations learned on a larger co-crystal data set to the co-amorphous
problem, reporting AUC-ROC 0.924 and MCC 0.771. Abstract only.
ACTION: cite in Section 4.3. It is the reason the choice of representation now
matters beyond this one task: a representation selected under a random split is
liable to be carried into the next problem together with the protocol that
flattered it.

### 9. Truchon and Bayly (2007) -- prior art, not a 2026 record
Evaluating Virtual Screening Methods: Good and Bad Metrics for the "Early
Recognition" Problem. J. Chem. Inf. Model. 47(2), 488-508.
DOI 10.1021/ci600426e

Relevance: HIGH as prior art for Reviewer 1's second criticism. Retrieved after
the reviewer pointed out that our enrichment ceiling follows from the base rate.
The abstract states that the enrichment factor "is not sensitive to ranking
performance before and after the cutoff" and examines "saturation effects"
arising from the number of actives available. The saturation of the enrichment
factor is therefore established prior art in the target journal, published
nineteen years before this manuscript.
ACTION: cite in Section 4.3 and in the response to Reviewer 1, point 2, and claim
no priority for the observation. Our contribution on that point is only the
empirical statement that on the public tables this field trains on, the base rate
puts every model in the saturated regime already.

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
5. The one result of this revision that we do not find in any record above is
   that the SIZE of the protocol penalty is a property of the molecular
   representation, to the point that the ranking of two model families inverts
   between protocols, so a comparison run under a random split can select the
   weaker representation. Records 1, 2 and 7 and Yu et al. (2025) each evaluate
   their own single architecture; none varies the representation with the folds
   held fixed. Records 7 and Yu et al. report small declines for deep pair models
   and are consistent with the finding, which Section 4.3 says in those terms.
   This is stated as a measurement on this table under repeated training runs,
   not as a claim about graph models as a class.
6. The saturation of the enrichment factor is prior art, record 9, and no
   priority is claimed for it.

No priority claim of the form "first", "no published model" or "never reported"
is used anywhere in the revised manuscript or response.
