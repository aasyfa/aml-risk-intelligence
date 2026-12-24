# Data provenance and redistribution notice

Source: IBM synthetic anti-money-laundering transaction dataset, HI-Small_Trans.csv.
Dataset: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
IBM source information: https://github.com/IBM/AML-Data
IBM identifies the data license as CDLA-Sharing-1.0 (different from its repository's code license):
https://cdla.dev/sharing-1-0/

Modification: the full prepared transactions were deterministically stratified by date,
payment format and source laundering label; real source records were added for
coverage, and account features were recomputed from the selected subset.
The five cloud artifacts contain the derived sample and quality/provenance evidence.
No new transaction values or labels were fabricated.

Before distributing the sample publicly, confirm the terms applicable to the
specific downloaded data, include the applicable license text, preserve notices
and satisfy all redistribution obligations. This file is a provenance notice,
not a substitute for the license text. No production/customer financial data should be used.
