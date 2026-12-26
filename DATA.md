# Data sources and licences

Checked 2026-12-25.

| Source | Used for | Licence | In this repo? |
|---|---|---|---|
| [Upworthy Research Archive](https://osf.io/jd64p/) (Matias, Munger, Aubin Le Quere, Ebersole, 2021) | headline pairs | CC BY 4.0 | the 2,055 test pairs |

## Upworthy: go

32,487 tests, 150,817 headline and image packages.

- The authors published a [correction in 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11239857/): tests from 25 June 2013 to
  10 January 2014 (7,004, or 22%) were probably not properly randomised. They are never used for validation or testing.
- The archive comes in exploratory, confirmatory and holdout files. The holdout file is the test set here.
- The files are not independent. Upworthy retested stories: 70% of the usable holdout tests share an exact headline with the other two
  files. Training tests that share a headline, image or article with a test-set test, or have a near-identical headline, were removed.
