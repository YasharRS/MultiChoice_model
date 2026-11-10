(() => {
    "use strict";

    const panel = document.getElementById("live-dashboard");
    const tree = document.getElementById("research-tree-panel");
    const navigation = Array.from(document.querySelectorAll("[data-portal-view]"));
    if (!panel || !tree) return;

    const roster = ["yasharrs", "yasharrshahir", "yshahir", "aahm18766", "ibrainbytes", "barekati77"];
    const labels = {
        RUNNING: "در حال اجرا", QUEUED: "در صف", PENDING: "در انتظار",
        COMPLETE: "پایان اجرا", ERROR: "خطای اجرا", CANCEL_ACKNOWLEDGED: "لغو تأییدشده",
        PREPARED_NOT_SUBMITTED: "آماده · ارسال نشده", NOT_SUBMITTED: "ارسال نشده",
        IDLE: "کاری در این نما ثبت نشده", READ_ERROR: "دریافت ناموفق", UNKNOWN: "نامشخص",
    };
    const phases = {
        matched_TRAIN_pilot_review_ready: "بررسی پایلوت آموزش آماده است",
        monitoring_two_exact_matched_jobs: "پیگیری دو پایلوت دقیق",
        technical_smoke_verified: "بازپخش فنی مستقل تأیید شد",
        no_new_choice_qualified_candidate: "نامزد تازه‌ای شروط انتخاب را نگذراند",
        PREPARED_NOT_SUBMITTED: "آماده برای ارسال پس از بررسی",
        column_joint_actual_image_R1: "پایلوت اتصال و ورودی ونگ · یک تکرار واقعی",
        goal37_temporal_contrast_actual_image_R1: "کنترل زمان‌بندی شواهد سه‌کلاسه · اجرای واقعی ونگ",
        goal37_recurrence_interaction_full_noisy_native_R1: "برازش رقابت ونگ · اجرای تصاویر نویزی",
        fixed_parent_native_anchor: "بازپخش نسخهٔ محفوظ",
        parallel_gpu_validation_and_compile: "آماده‌سازی و کامپایل GPU",
        CPU_screen_complete: "پایان غربال CPU",
        running: "در حال برازش",
        "Finished; published results available": "اجرا پایان یافته و خروجی‌ها منتشر شده‌اند",
    };
    const number = new Intl.NumberFormat("fa-IR", {maximumFractionDigits: 1});
    const clock = new Intl.DateTimeFormat("fa-IR", {
        hour: "2-digit", minute: "2-digit", second: "2-digit", timeZone: "Asia/Tehran",
    });
    const openDetails = new Set();
    let latest = null;
    let lastSignature = "";
    let receivedAt = 0;
    let activeView = "tree";
    let timer = null;
    let inFlight = false;
    let manualPending = false;

    function safe(value) {
        return String(value ?? "")
            .replace(/KGAT_[A-Za-z0-9]+/g, "[محرمانه]")
            .replace(/\b(?:token|api[_ -]?key|authorization)\s*[:=]\s*\S+/gi, "[محرمانه]")
            .replace(/[A-Za-z]:[\\/][^\s"'<>]+/g, "[مسیر محلی]")
            .replace(/(?:\/Users\/|\/home\/)[^\s"'<>]+/g, "[مسیر محلی]")
            .slice(0, 1600);
    }
    function make(tag, className, text, parent) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = safe(text);
        if (parent) parent.append(node);
        return node;
    }
    function numeric(value) {
        return typeof value === "number" && Number.isFinite(value);
    }
    function formatted(value, suffix = "") {
        return numeric(value) ? number.format(value) + suffix : "—";
    }
    function age(stamp) {
        const parsed = Date.parse(stamp);
        if (!Number.isFinite(parsed)) return null;
        const seconds = (Date.now() - parsed) / 1000;
        return seconds >= -1 ? Math.max(0, seconds) : null;
    }
    function duration(seconds) {
        if (!numeric(seconds)) return "زمان نامشخص";
        if (seconds < 60) return number.format(Math.floor(seconds)) + " ثانیه";
        if (seconds < 3600) return number.format(Math.floor(seconds / 60)) + " دقیقه";
        return number.format(Math.floor(seconds / 3600)) + " ساعت و "
            + number.format(Math.floor(seconds % 3600 / 60)) + " دقیقه";
    }
    function stamp(value) {
        const parsed = Date.parse(value);
        return Number.isFinite(parsed) ? clock.format(parsed) + " تهران" : "—";
    }
    function statusText(status) {
        return labels[status] || "وضعیت نامشخص";
    }
    function badge(status, parent, text) {
        const item = make("span", "live-status", text || statusText(status), parent);
        item.dataset.liveStatus = status;
        return item;
    }
    function metric(parent, title, value, note) {
        const row = make("div", "live-metric", undefined, parent);
        make("span", "live-metric-name", title, row);
        make("strong", "", value, row);
        if (note) make("small", "", note, row);
        return row;
    }
    function validKaggleURL(value) {
        if (typeof value !== "string") return null;
        try {
            const url = new URL(value);
            return url.protocol === "https:" && url.hostname === "www.kaggle.com"
                && !url.username && !url.password && !url.port
                && /^\/code\/[A-Za-z0-9_-]+\/[A-Za-z0-9_-]+\/?$/.test(url.pathname)
                && !url.search && !url.hash ? url.href : null;
        } catch {
            return null;
        }
    }

    panel.dir = "rtl";
    const heading = make("header", "live-heading", undefined, panel);
    const headingText = make("div", "", undefined, heading);
    make("p", "live-eyebrow", "شش حساب کگل · وضعیت زنده", headingText);
    make("h1", "", "داشبورد اجراها", headingText);
    make("p", "live-subtitle", "وضعیت، سهمیه و پیشرفت از دریافت‌های ثبت‌شدهٔ کگل", headingText);
    const refresh = make("button", "live-refresh", "بررسی دوبارهٔ کگل", heading);
    refresh.type = "button";
    const banner = make("p", "live-message", "در انتظار نخستین دریافت…", panel);
    banner.setAttribute("role", "status");
    banner.setAttribute("aria-live", "polite");
    const meta = make("div", "live-meta", undefined, panel);
    const stage = make("p", "live-stage", "مرحله در حال دریافت است.", meta);
    const freshness = make("p", "live-freshness", "", meta);
    const totals = make("div", "live-totals", undefined, panel);
    totals.setAttribute("aria-label", "خلاصهٔ اجراها");
    const localProgress = make("section", "live-message", undefined, panel);
    localProgress.setAttribute("aria-label", "پیشرفت ثبت‌شدهٔ برازش محلی");
    localProgress.hidden = true;
    const grid = make("div", "live-grid", undefined, panel);
    make("p", "live-footnote",
        "سهمیهٔ حساب با استفادهٔ واقعی GPU فرق دارد. پایان اجرا به‌تنهایی به معنی تأیید نتیجهٔ پژوهش نیست.",
        panel);

    function renderGPU(job, parent) {
        const gpu = job.gpu || {};
        const section = make("div", "live-gpu", undefined, parent);
        section.dataset.sampleAt = gpu.measured_at || "";
        section.dataset.sampleAge = numeric(gpu.age_seconds) ? gpu.age_seconds : "";
        section.dataset.sampleReceived = receivedAt;
        section.dataset.reportedFresh = gpu.fresh === true ? "true" : "false";
        const state = make("span", "live-gpu-state", "", section);
        const measured = make("small", "live-gpu-age", "", section);
        const devices = Array.isArray(gpu.devices) ? gpu.devices : [];
        const loads = devices.filter((device) => numeric(device.utilization_percent)
            && device.utilization_percent >= 0 && device.utilization_percent <= 100)
            .map((device) => formatted(device.utilization_percent, "٪"));
        if (loads.length) make("span", "live-gpu-summary", loads.join(" / "), section).dir = "ltr";
        for (const device of devices) {
            const row = make("div", "live-device", undefined, section);
            const index = Number.isInteger(device.index) ? device.index : "?";
            const name = device.name || "GPU";
            make("span", "live-device-name", "GPU " + index + " · " + name, row).dir = "ltr";
            const valid = numeric(device.utilization_percent)
                && device.utilization_percent >= 0 && device.utilization_percent <= 100;
            make("strong", "", valid ? formatted(device.utilization_percent, "٪") : "—", row);
            if (numeric(device.memory_used_bytes) && numeric(device.memory_total_bytes)
                && device.memory_total_bytes > 0) {
                make("small", "", formatted(device.memory_used_bytes / 1073741824)
                    + " از " + formatted(device.memory_total_bytes / 1073741824) + " گیگابایت حافظه", row);
            }
        }
        if (!devices.length) make("span", "live-muted", "اندازه‌گیری استفادهٔ GPU موجود نیست.", section);
        state.dataset.gpuState = "true";
        measured.dataset.gpuAge = "true";
    }

    function renderJob(job, parent, account) {
        const article = make("section", "live-job", undefined, parent);
        const header = make("div", "live-job-heading", undefined, article);
        badge(job.status || "UNKNOWN", header);
        const url = validKaggleURL(job.url);
        const title = url ? make("a", "live-job-ref", job.ref || job.id, header)
            : make("span", "live-job-ref", job.ref || job.id || "اجرای بدون شناسه", header);
        title.dir = "ltr";
        title.title = safe(job.ref || job.id || "");
        if (url) {
            title.href = url;
            title.target = "_blank";
            title.rel = "noopener noreferrer";
        }
        const details = make("details", "live-logs");
        const key = account + ":" + (job.ref || job.id || "");
        details.dataset.logKey = key;
        details.open = openDetails.has(key);
        const summary = make("summary", "", "جزئیات و لاگ‌ها", details);
        summary.dataset.liveFocus = key;
        details.addEventListener("toggle", () => {
            if (details.open) openDetails.add(key);
            else openDetails.delete(key);
        });
        make("p", "live-version", Number.isInteger(job.version)
            ? "نسخهٔ دقیق " + number.format(job.version) + " · وضعیت از API کگل"
            : "نسخه‌ای ارسال نشده است.", details);
        const current = job.phase || job.stage;
        if (current) make("p", "live-phase", phases[current] || current, article);
        if (job.batches && numeric(job.batches.done) && numeric(job.batches.total) && job.batches.total > 0) {
            const terminal = ["COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"].includes(job.status);
            const progress = make("div", "live-progress-block", undefined, terminal ? details : article);
            const ratio = Math.max(0, Math.min(1, job.batches.done / job.batches.total));
            make("p", "", "آخرین لاگ پیشرفت · " + number.format(job.batches.done) + " از " + number.format(job.batches.total)
                + " دسته · " + number.format(ratio * 100) + "٪", progress);
            const bar = make("progress", "live-progress", undefined, progress);
            bar.max = job.batches.total;
            bar.value = job.batches.done;
            bar.setAttribute("aria-label", "دسته‌های گزارش‌شده");
        }
        renderGPU(job, article);
        renderGPU(job, details);
        const artifacts = job.artifacts || {};
        if (numeric(artifacts.verified_files)) {
            make("p", "live-artifacts", number.format(artifacts.verified_files) + " فایل کنترل‌شده"
                + (numeric(artifacts.bytes) ? " · " + formatted(artifacts.bytes / 1048576) + " مگابایت" : ""), details);
        }
        if (job.checked_at) {
            const checked = make("p", "live-checked", "بررسی نسخهٔ دقیق " + stamp(job.checked_at), details);
            checked.dataset.checkedAt = job.checked_at;
        }
        if (job.cli) {
            const cli = make("p", "live-cli", undefined, details);
            make("strong", "", "CLI · آخرین نسخه", cli);
            make("span", "", " " + statusText(job.cli.status) + " · " + stamp(job.cli.checked_at), cli);
            if (job.cli.error) make("small", "", "دریافت CLI ناموفق بود.", cli);
        }
        article.append(details);
        const lines = Array.isArray(job.logs) ? job.logs : [];
        if (lines.length) {
            make("pre", "", lines.slice(-16).map(safe).join("\n"), details).dir = "ltr";
        } else {
            make("p", "live-muted", "لاگی برای این نسخه دریافت نشده است.", details);
        }
    }

    function renderAccount(account, parent) {
        const card = make("article", "live-account", undefined, parent);
        const header = make("header", "live-account-heading", undefined, card);
        make("h2", "", account.account, header).dir = "ltr";
        make("span", "live-account-role", "حساب محاسباتی", header);
        const quota = account.quota || {};
        const quotaBox = make("div", "live-quota", undefined, card);
        quotaBox.dataset.quotaAt = quota.checked_at || "";
        quotaBox.dataset.quotaStatus = quota.status || "";
        const available = numeric(quota.remaining_hours);
        metric(quotaBox, "GPU باقی‌مانده", available ? formatted(quota.remaining_hours, " ساعت") : "دریافت نشده",
            numeric(quota.total_hours) ? "از " + formatted(quota.total_hours, " ساعت") : "");
        make("p", "live-quota-age", "", quotaBox);
        if (numeric(quota.used_hours) && numeric(quota.total_hours) && quota.total_hours > 0) {
            const progress = make("progress", "live-quota-progress", undefined, quotaBox);
            progress.max = quota.total_hours;
            progress.value = Math.max(0, Math.min(quota.total_hours, quota.used_hours));
            progress.setAttribute("aria-label", "سهمیهٔ مصرف‌شدهٔ حساب");
        }
        const jobs = Array.isArray(account.jobs) ? account.jobs : [];
        if (!jobs.length) {
            make("p", "live-empty", "کاری برای این حساب در نمای فعلی ثبت نشده است.", card);
        } else {
            jobs.forEach((job) => renderJob(job, card, account.account));
        }
    }

    function render(data) {
        const focused = document.activeElement && document.activeElement.dataset.liveFocus;
        const accounts = Array.isArray(data.accounts) ? data.accounts : [];
        const byName = new Map(accounts.map((account) => [account.account, account]));
        const shown = roster.map((account) => byName.get(account) || {account, jobs: [], quota: {}});
        stage.textContent = safe(phases[data.stage] || data.stage || "مرحله در انتظار دریافت است.");
        localProgress.replaceChildren();
        const local = Array.isArray(data.local) ? data.local : [];
        localProgress.hidden = local.length === 0;
        for (const fit of local) {
            if (fit.task === "both") {
                const step = fit.stage || "initialize";
                const caption = step.startsWith("ask") ? "پیشنهاد پارامترهای بعدی"
                    : step.startsWith("prepare") ? "آماده‌سازی اجرای مدار"
                    : step.startsWith("input-review") ? "بررسی ورودی‌های اجرا"
                    : step.startsWith("native") ? "راه‌اندازی و پیگیری کگل"
                    : step.startsWith("score") ? "محاسبهٔ خطای رفتاری"
                    : step.startsWith("tell") ? "ثبت نتیجه در بهینه‌ساز" : "آماده‌سازی بهینه‌ساز";
                const state = fit.status === "needs_cause_review" ? "نیاز به بررسی خطا"
                    : fit.status === "finite_block_complete" ? "این دور پایان یافت" : caption;
                make("strong", "", "برازش پارامترهای ونگ · سه و چهارکلاسه", localProgress);
                make("p", "", state + " · " + formatted(fit.attempts_complete) + " نامزد بررسی‌شده", localProgress);
                continue;
            }
            make("strong", "", "اتصال دوهدفهٔ چهارکلاسه · آخرین پیشرفت ثبت‌شده", localProgress);
            make("p", "", (phases[fit.status] || fit.status) + " · "
                + formatted(fit.attempts_complete) + " تلاش ذخیره‌شده"
                + " · محاسبهٔ CPU " + formatted(fit.charged_process_seconds, " ثانیه"), localProgress);
            if (fit.stage) make("small", "", fit.stage + " · بخش داخلی "
                + (numeric(fit.inner_fold) ? number.format(fit.inner_fold + 1) : "—")
                + " · وزن تصویری " + formatted(fit.mixing), localProgress);
        }
        totals.replaceChildren();
        const jobs = shown.flatMap((account) => Array.isArray(account.jobs) ? account.jobs : []);
        const counts = [
            ["RUNNING", "در حال اجرا"], ["QUEUED", "در صف"], ["COMPLETE", "پایان‌یافته"],
            ["PREPARED_NOT_SUBMITTED", "آماده"], ["ERROR", "خطای اجرا"],
        ];
        counts.forEach(([status, title]) => {
            const box = make("div", "live-total", undefined, totals);
            box.dataset.liveStatus = status;
            make("strong", "", number.format(jobs.filter((job) => job.status === status).length), box);
            make("span", "", title, box);
        });
        grid.replaceChildren();
        shown.forEach((account) => renderAccount(account, grid));
        if (focused) {
            const target = Array.from(grid.querySelectorAll("[data-live-focus]"))
                .find((element) => element.dataset.liveFocus === focused);
            if (target) target.focus({preventScroll: true});
        }
        updateAges();
    }

    function updateAges() {
        if (activeView !== "live") return;
        if (!latest) {
            freshness.textContent = "هنوز وضعیت کگل دریافت نشده است.";
            return;
        }
        const seconds = age(latest.updated_at);
        freshness.textContent = latest.updated_at
            ? "آخرین دریافت " + stamp(latest.updated_at) + " · " + duration(seconds) + " پیش"
            : "اولین بررسی کگل در حال انجام است.";
        if (latest.started_at) {
            const elapsed = age(latest.started_at);
            freshness.textContent += " · زمان فعالیت نمایشگر " + duration(elapsed);
        }
        if (seconds !== null && seconds > 90) freshness.classList.add("is-stale");
        else freshness.classList.remove("is-stale");
        panel.querySelectorAll(".live-gpu").forEach((element) => {
            let sampleAge = age(element.dataset.sampleAt);
            if (sampleAge === null && element.dataset.sampleAge !== "") {
                sampleAge = Number(element.dataset.sampleAge)
                    + Math.max(0, (Date.now() - Number(element.dataset.sampleReceived)) / 1000);
            }
            const current = element.dataset.reportedFresh === "true"
                && sampleAge !== null && sampleAge <= 90;
            element.classList.toggle("is-live", current);
            const state = element.querySelector("[data-gpu-state]");
            state.textContent = current ? "نمونهٔ زندهٔ GPU"
                : sampleAge !== null ? "نمونهٔ قدیمی GPU" : "استفادهٔ GPU اندازه‌گیری نشده";
            element.querySelector("[data-gpu-age]").textContent = sampleAge !== null
                ? duration(sampleAge) + " از اندازه‌گیری" : "";
        });
        panel.querySelectorAll(".live-quota").forEach((element) => {
            const seconds = age(element.dataset.quotaAt);
            const current = element.dataset.quotaStatus === "available"
                && seconds !== null && seconds <= 180;
            element.classList.toggle("is-stale", !current);
            element.querySelector(".live-quota-age").textContent = seconds === null
                ? "زمان بررسی سهمیه در دسترس نیست."
                : (current ? "بررسی سهمیه " : "آخرین سهمیهٔ ثبت‌شده · ") + duration(seconds) + " پیش";
        });
    }

    function message(text, isError = false) {
        banner.textContent = safe(text);
        banner.classList.toggle("is-error", isError);
    }
    function schedule() {
        clearTimeout(timer);
        if (activeView === "live") timer = setTimeout(() => request(false), 3000);
    }
    async function request(manual) {
        if (inFlight) {
            if (manual) manualPending = true;
            return;
        }
        if (activeView !== "live" || document.hidden) {
            schedule();
            return;
        }
        clearTimeout(timer);
        inFlight = true;
        refresh.disabled = true;
        refresh.setAttribute("aria-busy", "true");
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 15000);
        try {
            if (manual) {
                message("درخواست بررسی دوبارهٔ کگل ثبت می‌شود…");
                const response = await fetch("/api/refresh", {
                    method: "POST", cache: "no-store", credentials: "same-origin", signal: controller.signal,
                });
                if (!response.ok) throw new Error("درخواست بررسی دوباره پذیرفته نشد.");
            }
            const response = await fetch("/api/status", {
                cache: "no-store", credentials: "same-origin", signal: controller.signal,
            });
            if (!response.ok) throw new Error("دریافت وضعیت نمایشگر ناموفق بود.");
            const data = await response.json();
            if (!data || typeof data !== "object" || !Array.isArray(data.accounts)) {
                throw new Error("پاسخ نمایشگر قابل خواندن نیست.");
            }
            receivedAt = Date.now();
            latest = data;
            const signature = JSON.stringify(data);
            if (signature !== lastSignature) {
                lastSignature = signature;
                render(data);
            } else updateAges();
            if (data.error) message("بررسی کگل با خطا روبه‌رو شد. آخرین وضعیت ثبت‌شده نمایش داده می‌شود. " + safe(data.error), true);
            else if (data.refreshing) message("بررسی کگل در حال انجام است؛ صفحه با دریافت بعدی به‌روز می‌شود.");
            else message("نمایش وضعیت هر ۳ ثانیه تازه می‌شود؛ بررسی کگل هر "
                + number.format(data.refresh_interval_seconds || 30) + " ثانیه انجام می‌شود.");
        } catch (error) {
            message(error.name === "AbortError"
                ? "پاسخ نمایشگر دیر رسید. آخرین اطلاعات روی صفحه حفظ شده است."
                : safe(error.message) + " آخرین اطلاعات روی صفحه حفظ شده است.", true);
        } finally {
            clearTimeout(timeout);
            inFlight = false;
            refresh.disabled = false;
            refresh.removeAttribute("aria-busy");
            if (manualPending && activeView === "live") {
                manualPending = false;
                request(true);
            } else schedule();
        }
    }

    function switchView(view, writeHistory) {
        activeView = view === "live" ? "live" : "tree";
        panel.hidden = activeView !== "live";
        tree.hidden = activeView === "live";
        navigation.forEach((button) => {
            const current = button.dataset.portalView === activeView;
            button.classList.toggle("is-active", current);
            button.setAttribute("aria-pressed", String(current));
            if (current) button.setAttribute("aria-current", "page");
            else button.removeAttribute("aria-current");
        });
        if (writeHistory) {
            const url = new URL(window.location.href);
            url.searchParams.set("view", activeView === "live" ? "live" : "graph");
            window.history.replaceState(null, "", url);
        }
        clearTimeout(timer);
        if (activeView === "live") {
            updateAges();
            request(false);
        }
    }
    refresh.addEventListener("click", () => request(true));
    navigation.forEach((button) => button.addEventListener("click", (event) => {
        event.preventDefault();
        switchView(button.dataset.portalView, true);
    }));
    window.addEventListener("popstate", () => {
        switchView(new URL(window.location.href).searchParams.get("view"), false);
    });
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden && activeView === "live") request(false);
    });
    setInterval(updateAges, 1000);
    switchView(new URL(window.location.href).searchParams.get("view"), false);
})();

