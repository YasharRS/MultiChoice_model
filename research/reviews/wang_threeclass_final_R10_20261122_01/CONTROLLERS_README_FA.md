# مسیر کنترلرها و وضعیت نهایی مدل

هر دو برازش نهایی پذیرفته شده‌اند. هر تکلیف شامل ۱۰ تکرار واقعی با تنظیمات از پیش ثابت است؛ سه‌کلاسه ۵۴۰۰ و چهارکلاسه ۷۲۰۰ مسیر دارد. همهٔ تکرارها در نتایج باقی مانده‌اند.

پذیرش سه‌کلاسه شامل همان استثنای تأییدشدهٔ شما برای C1 در تکرار دهم است: ۳۹۵ از ۴۱۸ مورد، برابر با ۹۴٫۴۹۷۶٪؛ حد اصلی همچنان ۹۵٪ و حداقل شمارش ۳۹۸ است. نتیجهٔ ارزیابی با معیار اصلی، جداگانه و بدون تغییر، ناموفق ثبت شده است. این استثنا فقط برای همین نتیجه است و معیار اجراهای بعدی را تغییر نمی‌دهد.

## مقاله و کنترل آن

نسخهٔ به‌روز و قابل‌نوشتن مقاله در `work/manuscript_status_sync_20261122/paper` قرار دارد.

نسخهٔ اصلی قبلی در `C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\paper` است. پوشهٔ اصلی در این نشست دسترسی نوشتن ندارد؛ نسخهٔ به‌روز را از مسیر بالا باز کنید.

| مسیر در پوشهٔ مقاله | کاربرد |
|---|---|
| `manuscript.pdf` | متن نهایی فعلی، ۳۶ صفحه |
| `main.tex` و `appendix.tex` | منابع قابل‌ویرایش |
| `tools/run_manuscript_check.ps1` | اجرای کنترل با پایتون سازگار از پاورشل |
| `tools/check_manuscript.py` | ورودی اصلی کنترل مقاله |
| `tools/check_roshan_completion.py` | کنترل کامل اعداد، شواهد، ارجاع‌ها، شکل‌ها و پذیرش |
| `tools/check_success_update.py` و `tools/check_current_approach.py` | ورودی‌های سازگاری؛ همان کنترل فعلی را اجرا می‌کنند |
| `verification/manuscript-check-20261122.json` | نتیجهٔ ماشینی کنترل نسخهٔ فعلی |
| `verification/visual-review-20261122.json` | گزارش بازبینی PDF و اندازهٔ شکل‌ها |
| `data/STATUS-REGISTRY.json` | تفکیک وضعیت فعلی از سوابق تاریخی |
| `data/final-fit-status-current-20261122.json` | پذیرش نهایی هر دو تکلیف و استثنای سه‌کلاسه |
| `VERIFICATION.txt` | خلاصهٔ کنترل‌های فعلی |

از داخل پوشهٔ مقاله اجرا کنید:

```powershell
& ./tools/run_manuscript_check.ps1
```

در صورت انتقال مقاله، محل شواهد را مشخص کنید:

```powershell
& ./tools/run_manuscript_check.ps1 -EvidenceRoot 'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project'
```

کنترل کامل به شواهد محلی نیاز دارد. بستهٔ مقاله منابع لازم برای کامپایل را دارد؛ داده‌های خام شرکت‌کنندگان یا آرایه‌های خام شبیه‌سازی در آن منتشر نمی‌شود. پایتون پیش‌فرض سیستم ۳٫۱۳ است ولی بسته‌های محلی محاسباتی برای ۳٫۱۲ ساخته شده‌اند؛ اجراکنندهٔ پاورشل نسخهٔ سازگار همراه محیط را انتخاب می‌کند.

## کنترلرهای اجرای مدل

این مسیرها نسبت به ریشهٔ همین پروژه هستند:

| مسیر | کاربرد |
|---|---|
| `work/threeclass_142_locked_R10_20261122_01/native/locked_r10_runner.py` | هماهنگی اجرای سه‌کلاسه |
| `work/threeclass_142_locked_R10_20261122_01/native/locked_r10_session.py` | نشست و ثبت تکرارهای سه‌کلاسه |
| `work/threeclass_142_locked_R10_20261122_01/native/locked_r10_worker.py` | اجرای محاسبات هر بخش سه‌کلاسه |
| `work/unit_wang_4class_R10_20261122_01/r10_driver.py` | کنترلر اجرای چهارکلاسه |
| `work/threeclass_142_locked_R10_20261122_01/verify_fresh_R10_route.py` | بررسی ورودی، اسپایک و خوانش سه‌کلاسه |
| `output/threeclass_142_locked_R10_20261122_01/qa/independent_fresh_R10_route.json` | گزارش کنترل مستقل سه‌کلاسه |
| `output/unit_wang_4class_R10_20261122_01/review/independent_raw_and_endpoint_audit.json` | بررسی شمارش‌ها و نقاط پایانی چهارکلاسه |
| `output/unit_wang_4class_R10_20261122_01/review/full_fixed_R10_redecode_review.json` | بررسی بازخوانی ثابت چهارکلاسه |

## مراجع وضعیت و پذیرش

| مسیر نسبت به ریشهٔ پروژه | نقش |
|---|---|
| `WANG_FINAL_FITS_CURRENT.json` | مرجع مشترک پذیرش نهایی هر دو تکلیف |
| `WANG_THREECLASS_LOCKED_R10_CURRENT.json` | مرجع اجرای نهایی سه‌کلاسه |
| `WANG_FOURCLASS_FINAL_FIT_CURRENT.json` | مرجع چهارکلاسه؛ وضعیت کلی داخل آن متعلق به زمان انتشار چهارکلاسه است |
| `output/threeclass_142_locked_R10_20261122_01/final_review/final_acceptance_decision.json` | تصمیم پذیرش و دامنهٔ دقیق استثنا |
| `output/threeclass_142_locked_R10_20261122_01/final_review/fit_policy_assessment.json` | ارزیابی اصلی بدون اعمال استثنا |
| `output/threeclass_142_locked_R10_20261122_01/final_review/report_fa.html` | گزارش فارسی سه‌کلاسه |
| `output/unit_wang_4class_R10_20261122_01/final_review.json` | ارزیابی نهایی چهارکلاسه |

پذیرش فعلی توصیفی و مربوط به همین شرکت‌کنندگان و تصاویر است. شکل معماری و چیدمان گالری برای تکمیل توسط نویسنده باقی مانده‌اند؛ پذیرش مدل به معنای تکمیل این دو شکل یا اثبات تعمیم مستقل نیست.
