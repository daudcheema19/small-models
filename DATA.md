# Data sources and licences

Checked 2026-12-25.

| Source | Used for | Licence | In this repo? |
|---|---|---|---|
| [Upworthy Research Archive](https://osf.io/jd64p/) (Matias, Munger, Aubin Le Quere, Ebersole, 2021) | headline pairs | CC BY 4.0 | the 2,055 test pairs |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), 10BT sample, first 6 files, revision `9bb295dd` | dialect training and tests | ODC-BY 1.0, and Common Crawl's terms of use | only page ids, labels and text hashes |
| [BESSTIE](https://huggingface.co/datasets/unswnlporg/BESSTIE) (Srirag et al., 2025) | second dialect test source | CC BY 4.0 | only labels and text hashes |
| [Wikidata](https://www.wikidata.org/) | country of US organisations and of news outlets | CC0 | `dialect/sites.csv` |
| [GeoNames](https://www.geonames.org/) | place names to mask | CC BY 4.0 | `dialect/places.txt` |

ODC-BY covers FineWeb as a database. The pages still belong to whoever wrote them, so their text is not in the repo and must not be
shipped in the demo. The demo needs example texts written for it.

## Upworthy: go

32,487 tests, 150,817 headline and image packages.

- The authors published a [correction in 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11239857/): tests from 25 June 2013 to
  10 January 2014 (7,004, or 22%) were probably not properly randomised. They are never used for validation or testing.
- The archive comes in exploratory, confirmatory and holdout files. The holdout file is the test set here.
- The files are not independent. Upworthy retested stories: 70% of the usable holdout tests share an exact headline with the other two
  files. Training tests that share a headline, image or article with a test-set test, or have a near-identical headline, were removed.

## English dialect: go, with caveats

| Corpus | Varieties | Licence | Verdict |
|---|---|---|---|
| FineWeb by country of website | any | ODC-BY | **used**: large, reproducible, noisy labels |
| BESSTIE | AU, IN, UK | CC BY 4.0 | **used for testing**: different source, small |
| DSL-TL | US, UK | none stated | not used: no licence, two varieties |
| GloWbE | 20 countries | paid, no redistribution | not used |
| ICE corpora | many | not checked in detail; usually research only | not used |
| Parliament records | UK, Canada and others | open | not used: named speakers, one topic, one style |

What the FineWeb labels mean: the country of the **website**, from its domain (`.co.uk`, `.ie`). Writers can be from anywhere, so some
labels are wrong. Few American sites use `.us`, so US sites also come from Wikidata's list of US organisations. That makes the
US texts a different mix of sites, which can make the US look easier to recognise than it is. Blog hosts and global platforms are left
out; so are site names found under several country domains.
