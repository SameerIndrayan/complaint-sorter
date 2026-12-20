# Data

## Source

| What | Where | Licence | Retrieved |
|---|---|---|---|
| CFPB Consumer Complaint Database, Feb 2024 export, rows with a consumer narrative (1,689,573 complaints, 2015-03-19 to 2024-02-09) | https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints (config `has-text`, three parquet shards) | CC0-1.0 on the mirror; the underlying CFPB data is US government open data in the public domain | 2026-12-19 |
| Live CFPB bulk file (used only to check its columns) | https://files.consumerfinance.gov/ccdb/complaints.csv.zip | US government open data, public domain | 2026-12-19 |

## Why a mirror and not the live CFPB file

The design first planned to read the live CFPB bulk file and search API. On 2026-12-19 both still answer, but neither carries the "Consumer complaint narrative" column any more, and the text is the whole point of this project. You can check this yourself without downloading the 380 MB zip:

```
python -m complaint_sorter.fetch --check-official
```

It reads only the first 64 KB of the zip, inflates the start of the CSV and prints its header. On 2026-12-19 it printed 15 columns and `"has_narrative": false`.

The mirror is a straight copy of the CFPB export pulled in February 2024, when narratives were still published. It has the same column names as the CFPB file. Nothing in it is generated. The CFPB already scrubs personal details out of each narrative before publishing; that is where the `XXXX` placeholders come from.

## How the committed extract is made

```
python -m complaint_sorter.fetch
```

1. Downloads the three parquet shards (about 906 MB) into `data/raw/` (git ignored), skipping shards already there.
2. Keeps complaints received from 2020-01-01 to 2024-02-09 (1,196,261 rows).
3. Maps each raw product name to one of 10 stable classes (`complaint_sorter/labels.py`) and drops the two products with no class ("Other financial service", "Debt or credit management") and the credit repair sub-product.
4. Takes at most 60 complaints per class per calendar quarter, with a fixed seed (7).
5. Cuts each narrative to its first 4,000 characters.
6. Writes `data/extract/complaints_sample.csv.gz` (10,190 rows) and `complaints_sample.meta.json`.

The extract is small enough for git and for CI, so every test and the default benchmark run offline.

## What the sampling changes

The real stream is very skewed: credit reporting is most of all complaints. The extract caps every class at 60 per quarter, so classes are close to balanced. That makes per-class scores easy to compare, but accuracy on the extract is not the accuracy you would see on the raw stream, where credit reporting dominates. Any result in this repo says which data it was measured on. `python -m complaint_sorter.run --full` trains and scores on the shards with the natural mix instead and writes to `docs/results/full/` (rows used and runtime are in the README).

## Columns

| Column | Meaning |
|---|---|
| complaint_id | CFPB complaint id |
| date_received | date the CFPB received it (yyyy-mm-dd) |
| product, sub_product | product as the consumer picked it on the form, with the name in use at that date |
| issue, sub_issue | issue as the consumer picked it |
| narrative | consumer's own text, scrubbed by CFPB, cut to 4,000 characters |
| company, state | company named and consumer state |

The labels are what the consumer chose on the CFPB form, not an expert's routing decision, so some of them are wrong. The error analysis has to keep that in mind.
