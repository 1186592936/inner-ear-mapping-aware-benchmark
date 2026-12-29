# Mapping-aware inner-ear foundation-model audit

This report separates mapping-resource visibility, vocabulary membership, sample/domain transfer and supervised adaptation.

## Required reporting fields

- mapping_resource and mapping_policy;
- gene-level, expression-weighted and stratified visibility;
- random-cell and whole-sample/domain results;
- frozen head and full-parameter adaptation separately.

## Decision boundary

No universal usable/unusable threshold is produced. Review the copied CSV tables and JSON warnings.

The Luca metadata are de-identified specimen-level operational donor proxies. Private medical-record identifiers are neither required nor published. The matched pretraining experiment is a three-arm miniature mechanism analysis and is reported separately from fixed-weight input interventions and from full Geneformer/scGPT pretraining.

## Reproduction contract

Keep random-cell folds, whole-sample splits and directed domain transfers separate. Report biological sample/donor counts independently of cells and computational seeds. Pair every adaptation contrast on identical cells, labels and partitions.
