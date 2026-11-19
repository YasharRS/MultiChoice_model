Frozen reproduction package — four actual Wang versions, 19 November 2026

این پوشه تنظیمات و کدهای چهار حالت مقایسه‌شده را نگه می‌دارد:
  supplied_K3 : سه‌کلاسهٔ نمودارهای ارسالی شما، K3j2
  latest_K3   : سه‌کلاسه با نصفِ اصلاح رتبه‌یک اتصال و tauE=24 ms
  supplied_W0 : چهارکلاسهٔ نمودارهای ارسالی شما، W0j2
  latest_W0   : چهارکلاسه با همان اتصال W0 و نقطهٔ جدید پارامترهای ونگ

هر چهار حالت انتخاب خام خود مدارند؛ خوانش احتمالی انتخاب ندارند.
K3j2 اتصال اصلی t11 با ضرایب مشترک کلاس‌هاست. هویت مرکب15f76e…
اتصال آزمایشیِ رتبه‌یک کامل نیست. اصلاح نصفه یعنی نصف‌کردن اصلاح، نه تمام وزن‌ها.
هیچ‌کدام فیت نهاییِ پذیرفته‌شده نیست. نمودارها R1‌اند؛ بعضی هویت‌های قدیمی‌تر
R3 هم دارند و آن‌ها نباید با R1 یا هویت دیگری مخلوط شوند.

WHAT IS FROZEN HERE

manifest.json: نقطهٔ ورود، شناسه‌ها، هش‌ها، فایل‌های بیرونی و نگاشت کد هر نسخه.
versions/<key>/parameters.json: تمام پارامترهای متغیر و ثابتِ ثبت‌شدهٔ ونگ،
ضرایب کلاس‌ها، هویت فیزیکی و شناسهٔ ورودی همان اجرا.
versions/<key>/request.json and deployment.json: درخواست و تنظیمات ثبت‌شده.
versions/<key>/paired_plan.json: چیدمان دقیق تصویر، بذر، تکرار و جایگاه مدار.
versions/<key>/fit.ipynb: نسخهٔ بایت‌به‌بایتِ نوت‌بوک اجرا، بدون خروجی سلول‌ها.
versions/<key>/runner_literals.json: وابستگی‌ها، CUDA، هش بسته و تنظیمات راه‌انداز.
versions/<key>/proofs/: گزارش واقعی محیط و پروتکلِ اجرای ذخیره‌شده.
common_conditions.json: شرایط عددی، معماری، زمان، تصمیم، هزینه و گزارش اطمینان.
weights/: وزن‌های کوچک اتصال و مبناهای RFF؛ با هش، بدون بازآموزی.
shared/: قفل اتصال‌ها، نگاشت‌های اطمینان، خلاصهٔ عمومی هدف و پروتکل پاک‌سازی.
shared/*RFF_metadata.json: gamma، بذر RFF، نوع ویژگی و مقیاس مبنای تصویری.
frozen_source_objects.zip: 401 قطعه کد Python یکتا، با آدرس بر اساس SHA256.
هر نسخه نگاشت نام فایل به هش خودش را در manifest دارد. کدها از بستهٔ اصلی
و اصلاحات همان نوت‌بوک استخراج شده‌اند؛ سلول یا کدی هنگام استخراج اجرا نشده است.
byte_exact_copies.json: تطبیق بایت‌به‌بایت فایل‌های کپی‌شده با اصل محلی.

ACTUAL SCIENTIFIC CONDITIONS

K3: N=3000, E=2400, I=600, each selective pool=360, nonselective=1320.
W0: N=4000, E=3200, I=800, each selective pool=480, nonselective=1280.
Euler/float64; dt=0.1 ms; TOTAL integration=3000 ms.
Sensory input=50–550 ms; 30 bins compressed with expected-event compensation.
Decision=first STRICT >25 Hz crossing, causal rate window50 ms, no dwell.
Recurrent delay0.5 ms; sensory delay0; refractoryE2 ms/I1 ms;
voltage continues integrating during refractory. Native code snapshot is authoritative.
DT=neural latency + frozen offset: K3 .59814051609296 s; W0 .40484409904298024 s.
Confidence maps remain reference-only, frozen. Primary sigmoid; histogram secondary.
Cost=max(accuracy_MAE/HH_accuracy, mean_DT_MAE/HH_DT), equal class×noise cells.
Confidence and RT are outside this cost. Choice bias, ties and timeouts remain guards.
W0 repeats share a master seed; preserve the full seed/slot plan, not seed alone.
Environment: Python3.13.16, Brian2 2.10.1, Brian2CUDA1.0b1,
CUDA12.8.93, g++13.3.0, TeslaT4×2, driver580.178.04.
Exact installation commands/archive hashes are inside the frozen notebooks.
Legacy capsule base_job fields (20Hz/dwell50ms/1050ms) are preserved verbatim;
the frozen native_protocol OVERRIDES them to >25Hz/no dwell/50–550ms.
Explicit gains, contrast and static scales are in common_conditions.input_scaling.
Frozen evidence already has ReLU/contrast applied. Apply class scaling once;
do not normalize or apply contrast twice. Keep selected-head and visual-base q95 distinct.
Map confidence on each path BEFORE averaging, using the frozen map parameters.

HOW TO VERIFY OR REUSE (no simulation is started by these commands)

From this folder, using Python3:
  python reuse.py verify
  python reuse.py verify --external
  python reuse.py show supplied_K3
  python reuse.py export latest_W0 --output C:\wang_replay_W0 --with-sources

Export requires a NEW output directory. It copies the recorded notebook, parameters,
request and plan. --with-sources also restores that version's Python source tree.
Source-only extraction omits external evidence/fixture data; it is for inspection.
Use the recorded notebook with its exact original v50 input capsule for the recorded
GPU setup. This package does not submit, fit or launch anything automatically.
IMPORTANT: supplied_K3 ALSO requires the historical imported native cache mounted at
  /kaggle/input/notebooks/hmohammadi03/t11-adaptive-class-7c2dd8358cee/wang_fit
from parent version1. Its404 files (38,304,506 bytes) are all locally backed up.
versions/supplied_K3/parent_cache_paths.json records every logical name, local backup
path, size and SHA256. Do not silently remove this dependency or claim the same identity.
The otherthree notebooks have no such parent-cache requirement. Internet is needed
for the recorded installation/toolchain setup. Private remote availability is untested.
The notebooks replay their historical registered trial batches. They are NOT newly
created open-ended optimizers. Continuing optimization requires a new recorded study.

If moving assets, pass a JSON file to --asset-map with asset keys from manifest's
external_assets and their new paths. --external checks SHA256 before reuse.

WHAT A GIT CLONE DOES NOT CONTAIN

The two original v50 input capsules (about9.44/2.76MB), large frozen SNN checkpoints,
large feature caches and neural activity remain local/private. Their exact sizes,
SHA256 hashes and original paths are in manifest.external_assets. Dataset identifiers
are historical private Kaggle references; online availability was not refreshed here.
Raw human rows and image-level human targets remain private. Git contains only
aggregate target definitions/margins and the C1 stimulus mask, with input hashes.

Saved-output plots were reproduced earlier. This preservation step verifies assets,
code and configuration consistency; it does not establish a clean-machine native GPU
replay, full SNN retraining or bit-for-bit equality on a different GPU environment.
No new model run, compilation, fitting, submission or Goal was started.
