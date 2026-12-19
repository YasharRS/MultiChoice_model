# How the three-choice Conv3 groups changed during selection

[Compare the three-choice and four-choice selection losses](conv3_selection_losses.md)

**Each category started with 24 memberships and could shrink to one.** The first accepted change removed a cow membership, leaving 23 cow, 24 dog and 24 horse memberships. The cow group later reached 20. The [recorded trajectory](conv3_group_sizes.csv) includes initialization and every accepted change.

| Conv3 group | Initial | After step 1 | Smallest observed | Largest observed | Final |
|---|---:|---:|---:|---:|---:|
| Cow | 24 | 23 | 20 | 39 | 39 |
| Dog | 24 | 24 | 23 | 45 | 44 |
| Horse | 24 | 24 | 24 | 59 | 59 |

## Why start at 24?

The selected variant, `early_access_sparse_band4`, used a sparse, equal starting size. Other searches used earlier groups or a start of 120 per category. The records give no theoretical reason for exactly 24. Other search settings also varied, so these runs do not establish an optimal starting size.

For each category, the procedure ranked 90,000 spatial Conv3 units by the difference between their first-event probabilities for that category and for the other two categories pooled. It used the archived GPU responses for 540 images. At each of nine ordinal cutoffs (2, 3, 4, 5, 6, 8, 12, 20 and 30), up to 192 units with positive preference entered the candidate set, along with previous members. To initialize each group, the selected variant interleaved the rankings for bins 2, 3 and 30 and took the first 24 distinct units.

## What determined the final sizes?

The search evaluated additions and removals using the selection loss. It matched input shares to human accuracy and favored early correct evidence. It also penalized incorrect horse leads, missing drive and, at high corruption, large incorrect leads and concentrated evidence. These terms guided offline group selection. During the ten-repeat evaluation, groups stayed fixed across images and corruption levels.

- A removal was allowed whenever a group contained more than one unit. Additions required fewer than 4,096 memberships across all groups combined.
- When no single change reduced the loss by at least 10⁻⁹, the search tested within-group exchanges using a shortlist of up to 12 removals per category.
- With 72 initial memberships and at most 220 changes, even an additions-only path could reach only 292 memberships. The 4,096 guard could never bind in this run.
- The search stopped after 132 accepted changes when no tested move met the improvement criterion. There were 97 additions, 27 removals and 8 size-preserving exchanges. The final count was 72 + 97 − 27 = **142 memberships across 141 distinct Conv3 units**. One unit contributed to two groups. Each membership had weight one.

These counts concern visual inputs. The recurrent circuit retained 360 selective excitatory neurons per option. The fitted groups are a local search result and may depend on initialization.

## خلاصهٔ فارسی

در مدل سه‌گزینه‌ای، ۲۴ تعداد اولیهٔ اعضای هر گروه بینایی بود. الگوریتم می‌توانست اندازهٔ هر گروه را تا یک نورون کاهش دهد. دلیل نظری خاصی برای انتخاب دقیق عدد ۲۴ ثبت نشده است. در اولین گام، گروه گاو به ۲۳ عضو رسید. کمترین اندازهٔ مشاهده‌شده برای گاو، سگ و اسب به‌ترتیب ۲۰، ۲۳ و ۲۴ بود.

پس از ۹۷ افزودن، ۲۷ حذف و ۸ تعویض، تعداد اعضای گروه‌ها به ۳۹، ۴۴ و ۵۹ رسید. یک نورون در دو گروه مشترک بود و در نتیجه ۱۴۲ عضویت به ۱۴۱ نورون متمایز مربوط بود. این اعداد برای گروه‌های ورودی Conv3 هستند. جمعیت انتخابی مدار وانگ برای هر گزینه ۳۶۰ نورون تحریکی داشت.

## Evidence

The [CSV](conv3_group_sizes.csv) contains aggregate counts only. Step 0 is the initialized state. Steps 1–132 are accepted changes from the recorded search. No new simulation or fitting was performed.

Local research records under `work/threeclass_temporal_unit_reselection_20261122_01/`, with SHA-256 digests

| File | SHA-256 |
|---|---|
| `run_early_accessibility.py` | `5c432db4299c23837ff9d97c5458202ddb89651a70802366ba19382a8a17427b` |
| `temporal_optimizer.py` | `c9b3792df76131c5e2184c278a5e09097841fa000b77add96f4669a783013840` |
| `searches/early_access_sparse_band4/search.json` | `b746cf9fae3340a12a4758f3f9a8f4807c47862024d817af100f24cd01dddfe7` |
