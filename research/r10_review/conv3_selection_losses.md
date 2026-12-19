# How Conv3 neuron selection differed between the two tasks

Both tasks used **greedy local search** to select groups of Conv3 neurons. The four-choice search scored the correct category's share of sensory input over the full presentation. The final three-choice search also scored which category led early and how strongly it led.

Imagine two groups of neurons that yield identical full-presentation means in every condition. One supplies correct evidence early and the other only catches up later. If both provide input on every image, the four-choice loss gives them the same score. The three-choice loss can distinguish them because the recurrent circuit can commit before all sensory input arrives.

## What the searches shared

Each image had 30 bins of first events from the archived GPU extraction. For each category, the algorithm summed the events from its selected neurons. Every membership contributed one unit. A temperature-one softmax with zero bias converted cumulative counts into category shares. Each bin's total new event count weighted its contribution to the full-presentation share.

The search evaluated additions, removals and shortlisted exchanges. Memberships stayed fixed across all images, corruption levels and ten evaluation repeats. Neither selection loss directly used human departure times, click times or confidence reports. Both used the same behavioral cohorts and images later used to assess fit.

| Property | Three choices | Four choices |
|---|---|---|
| Images and category × corruption cells | 540 images, 15 cells | 720 images, 20 cells |
| Selected search | Sparse start with 24 memberships per group | Best of six recorded starts, initialized from earlier groups with unit coefficients |
| Final memberships | Cow 39, dog 44, horse 59 | Car 185, cow 194, cup 245, pear 174 |
| Memberships / distinct Conv3 neurons | 142 / 141 | 798 / 770 |
| Full-presentation coverage | Penalty below 99.9% | Every image must receive positive input |
| Early windows and category-specific penalty | Three windows and an extra penalty for incorrect horse leads | None |
| Mean absolute input-share error | 2.493 percentage points | 0.068 percentage points |
| Mean absolute accuracy error after Wang decisions | 5.122 percentage points | 3.607 percentage points |

The last two rows measure different stages. For example, the four-choice input shares matched human accuracy to within 0.068 percentage points on average, while the final circuit's accuracy error was 3.607 percentage points. The two tasks also differed in stimuli and circuit settings, so these numbers cannot establish which loss works better.

## Four-choice loss

Let $e_c$ be the mean full-presentation input share of the correct category in cell $c$ minus pooled human accuracy in that cell. Both quantities are fractions. Each cell contains 36 images. The search minimized mean squared error with equal weight per cell.

$$
L_4=\frac{1}{20}\sum_{c=1}^{20}e_c^2
$$

A candidate with zero total input on any image was infeasible. The selected start was `previous_neurons_all_unit` with a final MSE of approximately $4.7602\times10^{-6}$. The revised search tested exchanges earlier when gains from single changes became small. This adjustment left the loss unchanged.

## Three-choice loss

The selected variant `early_access_sparse_band4` used $m=\mathrm{mean}_c|e_c|$, the fraction $a_0$ of images receiving input and $[x]_+=\max(0,x)$. The full-presentation term included a soft penalty above four percentage points of mean absolute error.

$$
L_0=100\,\mathrm{mean}_c(e_c^2)+2\left(\frac{[m-0.04]_+}{0.01}\right)^2+100[0.999-a_0]_+
$$

Each early term used a trailing 50 ms window ending at the indicated model time in milliseconds. Earlier circuit crossings around 100–130 ms motivated these windows.

$$
L_3=L_0+0.4L_{100}+0.4L_{116.7}+0.2L_{130}
$$

For each window, weight each bin's input by the fraction of that bin inside the window before calculating shares. Compute the mean of each quantity below over the stated images, multiply by its coefficient and sum the six contributions to obtain $L_t$.

| Quantity averaged | Coefficient | Images |
|---|---:|---|
| One minus the correct category's share | 0.45 | All 540 |
| Indicator that the correct category lacks a unique lead | 0.55 | All 540 |
| Indicator that horse uniquely leads on a cow or dog image | 0.25 | All 540 |
| Gap between the top two shares when the unique leader is incorrect, zero otherwise | 0.35 | 86% and 92% corruption |
| Largest share minus one third when active, zero otherwise | 1.50 | 86% and 92% corruption |
| Indicator of no input | 0.15 | All 540 |

Zero input gives zero shares and no leader. A unique lead requires a gap greater than $10^{-12}$. The concentration penalty applies even when the leading category is correct. The horse penalty affected group selection only. The circuit received no true label during evaluation.

The selected groups gave $L_3=1.295291$, including 0.034630 from the horse term. That contribution alone cannot tell us what would happen if we removed the term and repeated selection. See the [three-choice search trajectory](conv3_group_sizes.md).

## خلاصهٔ فارسی

هر دو مدل با جست‌وجوی محلی حریصانه، نورون‌ها را اضافه، حذف یا تعویض کردند. تفاوت اصلی در امتیازی بود که به هر ترکیب می‌دادند.

**چهارکلاسه** میانگین مربعات اختلاف سهم شواهد گزینهٔ صحیح و دقت انسان را در ۲۰ ترکیب دسته و نویز کمینه کرد. همهٔ تصاویر باید ورودی می‌گرفتند. از شش نقطهٔ شروع، بهترین نتیجه از گروه‌های قبلی با وزن‌های یکسان به دست آمد.

**سه‌کلاسه** علاوه بر شباهت کلی به انسان، شواهد زودهنگام را هم سنجید. اگر دو ترکیب در پایان ارائه امتیاز یکسانی بگیرند، ترکیبی که زودتر شواهد صحیح فراهم کند می‌تواند در سه‌کلاسه امتیاز بهتری بگیرد. پیش‌افتادن اشتباه اسب، نبود فعالیت و در نویزهای بالا، برتری زیاد گزینهٔ غلط و تمرکز بیش‌ازحد شواهد هم جریمه داشتند.

خطای سهم ورودی و خطای دقت تصمیم نهایی دو سنجهٔ متفاوت‌اند. تفاوت نتایج این دو تسک به‌تنهایی نشان نمی‌دهد کدام تابع هزینه بهتر است.

## Implementation records

The following paths identify the local research records used to verify this note. The published summary contains aggregate results only.

- Three choices — `work/threeclass_temporal_unit_reselection_20261122_01/`, files `temporal_optimizer.py`, `run_early_accessibility.py` and `searches/early_access_sparse_band4/search.json`.
- Four choices — `work/causal_unit_psychometric_20261121_side01/`, files `unit_optimizer.py`, `unit_optimizer_v2.py` and `registration_v2.json`. The six starts are recorded in `output/causal_unit_psychometric_20261121_side01/report.json`.
