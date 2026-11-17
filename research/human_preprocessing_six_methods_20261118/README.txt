Six DIFFERENT preprocessing methods, 2026-11-18

User-confirmed definition
Six is the number of independent policies, not three policies times two tasks.
Every policy is applied separately to the original three-class and four-class
data. No method starts from a dataset already filtered by another method.

1. Roshan-inspired confidence-only highest22.5%image-variance screen.
   Reuse frozen122/540 and162/720 presented noisy-image masks. Mask C only and
   apply the same C-image mask to the frozen native outputs. Other endpoints
   preserve the full original support. This is an explicitly quota-based
   adaptation of the paper's135/600correlation subset,not its unspecified
   numerical variance cutoff and not a global removal of those images.
2. Mask only invalid confidence observations. Legal extremes,wrong choices,
   disagreement and valid C on a slow-DT/RT trial remain. Source has0invalid C,
   so this method equals raw.
3. Remove the entire trial for invalid/extreme-slow DT. Use the existing fixed
   participant/task upper-log3IQR mask:15/76rows removed. This is different from
   masking DT only:the choice,RT andC on the same flagged trials are also omitted.
4. Remove the entire trial for invalid/extreme-slow RT. Use the separately fixed
   RT upper-log3IQR mask:7/55rows removed. This is NOT the DT/RT union.
5. Remove the entire trial for invalid/missing/out-of-domain choice. Categorical
   response labels have no meaningful numeric-IQR outlier rule. Wrong or uncommon
   responses remain valid. Source has0invalid choices,so this equals raw.
6. Remove the entire trial for invalid C. Unlike method2,this would discard all
   endpoints if C were invalid. Here C is always valid,so the observed result
   equals methods2/5/raw. Do not artificially separate their curves.

The previously verified ORunion is retained separately as a supplemental
control:20/111whole trials removed,after accounting for DT/RT overlaps2/20.
It is not mislabelled as one of the six independent trigger policies.

Time rule and validity
Original positive finite log times within participant and task, pooling all
classes/noises;log(t)>Q3+3IQR,linear quantiles,no iterative trimming,no generic
150ms lower bound,IQR0=>no statistical flag. Previously sealed thresholds are
reused,not tuned to make model residuals smaller. The current canonical source
has no invalid endpoints or impossible time pairs. Statistical slowness alone
does not establish that all observations on that trial were invalid.

Data/model invariants
Same original25200records,20people/task and540/720noisy stimuli. No original
record or retained measured value is modified. Compact private row masks
reconstruct retained branches;no duplicate human CSV is created. Git receives
no raw human rows,individual IDs or participant thresholds.

Same archived2000-neuron1000ms20Hz+50ms-dwell native R3 candidates/reference,
same input identities and parameters,actual repeat IDs0/1/2,same additive DT
offsets and previously locked parametric confidence mapping. No native paths,
weights,choice decoder,DT regression or observation calibration are fitted.
Native choices remain circuit winners. No DT/C is invented for ties/timeouts.
The additive-DT archive has no frozen RT prediction;RT is screened and human
RT means are reported,but RT model-fit error is explicitly unavailable.

Reuse and new work
Methods1/2/5/6 reuse exact sealed three-way raw/C summaries. Method3 reuses the
independently verified old whole-DT branch,after checking every human endpoint
summary and exact removal IDs. The ORunion control is reused unchanged.
Only method4,whole-trial RT-trigger removal,requires new retained-sample scoring
and200human-human bootstrap draws using the original common-source/independent-
person scheme,seeds3003475188/3791137992. No previous unchanged bootstrap or
native simulation is repeated. New masks are saved before method4 is scored.

Candidate errors: accuracy MAE(pp),DT MAE(ms),C mean MAE(0-100)
Method                         K3 accuracy / DT / C           K4 accuracy / DT / C
1 Roshan C screen              10.7932 /46.5696 /10.2552        8.9907 /46.9048 /5.5930
2 Invalid C endpoint only      10.7932 /46.5696 /11.4490        8.9907 /46.9048 /5.9559
3 Whole DT trigger             10.7770 /46.6158 /11.4502        8.8458 /39.0661 /5.8700
4 Whole RT trigger             10.7787 /47.2434 /11.4494        8.8698 /42.0960 /5.8719
5 Whole invalid-choice trigger 10.7932 /46.5696 /11.4490        8.9907 /46.9048 /5.9559
6 Whole invalid-C trigger      10.7932 /46.5696 /11.4490        8.9907 /46.9048 /5.9559

Descriptive conclusion
Among these six,method1 yields the lowest candidate C mean error on its selected
image subset. This does not improve K3's image-level confidence association,
establish external prediction or repair native circuit parameters. Among the
six,method3 has the lowest K4 DT and accuracy errors;method4 helps less and makes
K3 DT slightly worse. C methods2/5/6 correctly remain identical on this source.
Accuracy/choice-JSD remain outside human-human margins for both tasks. K3 C is
outside its corresponding margin even in method1. No method establishes full
model acceptance. Original failed bias/omission guards remain in force.

For the article,validity-based C masking(method2)is preferred as primary;
time-specific statistical flags should be disclosed and justified by acquisition
semantics. Report methods1/3/4 and whole-trial union as sensitivity analyses,
with unfiltered data visible. Do not choose data exclusions because a model fits
the resulting sample better. The previously completed endpoint-only DT mask
already achieves K4 DT39.0661ms without dropping its valid choice/C records.

Plots
Two figures,one per task,each with SIX separate numbered method cards. Each
card compares rawhuman,processedhuman and frozen native model in accuracy,DT,C.
Mean values only;existing resampling limits are not converted to fabricated
pooled error bars. Model C in method1 uses the matching retained-image mask.
Roshan's images are selected from human variance;mask-conditioned comparisons
are retrospective same-cohort sensitivity results,not a new held-out test.

Reproduction
Copy protocol.json and source/ scripts to a fresh local folder outside Git.
Run compare_six.py --input-root <local/output> --output <fresh-folder> using the
project numerical Python environment with NumPy/SciPy. Private sources and all
prior sealed reports must exist at their pinned paths. Configure BASE for a
different workstation. The script refuses to overwrite existing evidence.
For figures,use plot_six_methods.py --report <fresh/report.json>
--text-helper <old/numbered_display/plot_numbered.py> --output-dir <fresh/plots>.
The old helper SHA is fixed;it supplies Persian text shaping only.
Independent review passed41sourcepins,all six reuse/mask identities,and new
RT-only metrics plus200draws/margins. Existing old analyses were not refit.
