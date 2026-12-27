# Tests on public data

Measured on 27 December 2026 with version 0.5.0. Models are tested only on
cases they never saw. Results on your own data will differ.

```bash
pip install -e ".[cloud]"
python benchmarks/real_data.py live      # also: lending, churn, fraud
```

## Live data

`live` downloads the newest exchange rates, the VIX stock market index and the
Brent oil price, learns the two previous years, and checks every day of this
year. It learned 491 days of 2024 and 2025 and checked 238 days of 2026, up to
18 December. It flagged 31: oil above about 120 dollars on 29 days, and two
unusually large one-day moves of the rupee, on 3 February and 13 October.

As a check on known events, a model of 2018 and 2019 first flagged stock market
stress on 27 February 2020, and one of 2023 and 2024 on 4 April 2025.

## Models

| Data | Goal | Decided automatically | Of those, correct |
| --- | --- | --- | --- |
| FICO home-equity credit, 10,459 real applications | 85% | 35% | 86% |
| The same | 80% | 60% | 81% |
| German credit, 1,000 real loans | 85% | 25% | 100% (49 cases) |
| IBM telecom churn, 7,043 fictional customers | 80% | 50% | 94% |

**Fraud.** 284,807 real card payments from two days, 492 of them fraud. Trained
on the first 50,000 and applied to the 234,807 later ones, which hold 344 frauds:
2% of payments go to a person, and 84% of the fraud is among them. The other 16%
slips through, more than the 10% aimed for, because later fraud looks different.
No genuine payment is blocked.

## File check

Tables of US government data in which the authors of
[Matelda](https://github.com/LUH-DBS/Matelda) planted errors. The first 60 of
each kind were used to improve the check; these results are for the rest.

| Planted errors | Tables | Flagged cells that are mistakes | Mistakes found |
| --- | --- | --- | --- |
| Typing errors and wrong numbers | 95 | 98% | 47% |
| The same, and columns that disagree | 80 | 95% | 27% |
| Wrong numbers only | 5 | 68% | 70% |

The check misses typing errors in values that occur once, such as names and
addresses, because nothing in the file shows that they are wrong.

## Not measured

Claim checking needs your Gemini key: `python -m aegis.cloud.admin test-claims`.
The agent has only been tested with a stand-in for Gemini.
