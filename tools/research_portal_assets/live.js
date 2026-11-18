(() => {
    "use strict";

    const liveOrigin = document.querySelector('meta[name="research-portal-live-origin"]')?.content;
    const page = new URL(window.location.href);
    if (liveOrigin) {
        const canonical = new URL(liveOrigin);
        const loopback = new Set(["127.0.0.1", "localhost"]);
        if (canonical.protocol === "http:" && loopback.has(canonical.hostname) && loopback.has(page.hostname)
                && page.origin !== canonical.origin) {
            const next = new URL(canonical.origin);
            next.pathname = page.pathname;
            next.search = page.search;
            next.hash = page.hash;
            if (!next.searchParams.has("view")) next.searchParams.set("view", "live");
            window.location.replace(next.href);
            return;
        }
    }

    const panel = document.getElementById("live-dashboard");
    const tree = document.getElementById("research-tree-panel");
    const navigation = Array.from(document.querySelectorAll("[data-portal-view]"));
    if (!panel || !tree) return;

    const labels = {
        RUNNING: "در حال اجرا", QUEUED: "در صف", PENDING: "در انتظار", CANCEL_REQUESTED: "در حال لغو",
        COMPLETE: "پایان اجرا", ERROR: "خطای اجرا", CANCEL_ACKNOWLEDGED: "لغو تأییدشده",
        PREPARED_NOT_SUBMITTED: "آماده · ارسال نشده", NOT_SUBMITTED: "ارسال نشده",
        IDLE: "کاری در این نما ثبت نشده", READ_ERROR: "دریافت ناموفق", UNKNOWN: "نامشخص",
        SUBMISSION_UNCONFIRMED: "ارسال نامشخص",
    };
    const priority = ["RUNNING", "QUEUED", "PENDING", "CANCEL_REQUESTED", "SUBMISSION_UNCONFIRMED", "READ_ERROR", "UNKNOWN"];
    const phases = {
        matched_TRAIN_pilot_review_ready: "بررسی پایلوت آموزش آماده است",
        monitoring_two_exact_matched_jobs: "پیگیری دو پایلوت دقیق",
        technical_smoke_verified: "بازپخش فنی مستقل تأیید شد",
        no_new_choice_qualified_candidate: "نامزد تازه‌ای شروط انتخاب را نگذراند",
        PREPARED_NOT_SUBMITTED: "آماده برای ارسال پس از بررسی",
        column_joint_actual_image_R1: "پایلوت اتصال و ورودی ونگ · یک تکرار واقعی",
        goal37_temporal_contrast_actual_image_R1: "کنترل زمان‌بندی شواهد سه‌کلاسه · اجرای واقعی ونگ",
        goal37_recurrence_interaction_full_noisy_native_R1: "برازش رقابت ونگ · اجرای تصاویر نویزی",
        goal37_composition_paired_k4_images: "چهارکلاسه · تغییر ترکیب ورودی ونگ",
        goal37_composition_ownTRAIN_paired_K4_R0: "چهارکلاسه · پایلوت جفت‌شدهٔ ورودی",
        goal47_regional_timing_paired_R0: "زمان‌بندی ناحیه‌ای · انتخاب مستقیم ونگ",
        fixed_parent_native_anchor: "بازپخش نسخهٔ محفوظ",
        parallel_gpu_validation_and_compile: "آماده‌سازی و کامپایل GPU",
        paired_native_anchors_and_controls: "بازپخش مرجع و اجرای کنترل‌ها",
        CPU_screen_complete: "پایان غربال CPU",
        running: "در حال برازش",
        "Finished; published results available": "اجرا پایان یافته و خروجی‌ها منتشر شده‌اند",
    };
    const number = new Intl.NumberFormat("fa-IR", {maximumFractionDigits: 1});
    const clock = new Intl.DateTimeFormat("fa-IR", {
        hour: "2-digit", minute: "2-digit", second: "2-digit", timeZone: "Asia/Tehran",
    });
    const detailChoices = new Map();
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
    function retryCountdown(seconds) {
        if (seconds >= 3600) return duration(seconds);
        const units = Math.floor(seconds / 60);
        return (units ? formatted(units, " دقیقه و ") : "") + formatted(seconds % 60, " ثانیه");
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
    function disclosure(parent, className, key, openByDefault = false) {
        const details = make("details", className, undefined, parent);
        const summary = make("summary", "", undefined, details);
        summary.dataset.liveFocus = key;
        const initiallyOpen = detailChoices.get(key) ?? openByDefault;
        details.open = initiallyOpen;
        details.addEventListener("toggle", () => {
            if (details.isConnected && details.open !== initiallyOpen) detailChoices.set(key, details.open);
        });
        return {details, summary};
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
    make("h1", "", "اجراهای زنده", headingText);
    const freshness = make("p", "live-freshness", "", headingText);
    const refresh = make("button", "live-refresh", "تازه‌سازی", heading);
    refresh.type = "button";
    const banner = make("p", "live-message", "", panel);
    banner.hidden = true;
    banner.setAttribute("role", "status");
    banner.setAttribute("aria-live", "polite");
    const feedStatus = make("div", "live-feeds", undefined, panel);
    const kagitchStatus = make("p", "", "", feedStatus);
    const cliStatus = make("p", "", "", feedStatus);
    feedStatus.hidden = true;
    const stage = make("p", "live-stage", "", panel);
    const runControls = make("div", "live-run-controls", undefined, panel);
    make("h2", "live-subheading", "اجراهای Kaggle", runControls);
    const accountLabel = make("label", "live-account-filter", "حساب", runControls);
    const accountFilter = make("select", "", undefined, accountLabel);
    make("option", "", "همهٔ حساب‌ها", accountFilter).value = "";
    accountFilter.disabled = true;
    accountFilter.addEventListener("change", () => {
        if (accountFilter.value) history.details.open = true;
        render(latest);
    });
    const statusPause = make("p", "live-status-pause", undefined, panel);
    statusPause.hidden = true;
    statusPause.setAttribute("role", "status");
    const statusPauseText = make("span", "", "", statusPause);
    const statusPauseCountdown = make("span", "", "", statusPause);
    statusPauseCountdown.setAttribute("aria-hidden", "true");
    const activeList = make("section", "live-active", undefined, panel);
    activeList.setAttribute("aria-label", "اجراهای در جریان و وضعیت‌های نامشخص");
    const secondary = make("div", "live-secondary", undefined, panel);
    const history = disclosure(secondary, "live-section", "section:history");
    const quotas = disclosure(secondary, "live-section", "section:quotas");
    const localPanel = disclosure(secondary, "live-section", "section:local", true);
    for (const section of [history, quotas, localPanel]) section.details.hidden = true;
    make("span", "", "حساب‌ها و سهمیهٔ GPU", quotas.summary);
    localPanel.summary.textContent = "اجراهای CLI محلی";
    const historyList = make("div", "live-section-body", undefined, history.details);
    const quotaList = make("div", "live-quota-list live-section-body", undefined, quotas.details);
    const localProgress = make("div", "live-local live-section-body", undefined, localPanel.details);

    function renderJobList(rows, parent) {
        const grid = make("div", "live-grid", undefined, parent);
        const columns = make("div", "live-columns", undefined, grid);
        columns.setAttribute("aria-hidden", "true");
        for (const title of ["نوت‌بوک", "وضعیت", "دسته‌ها", "GPU"]) make("span", "", title, columns);
        rows.forEach(({job, account}) => renderJob(job, grid, account));
    }

    function renderGPU(job, parent, compact = false) {
        const gpu = job.gpu || {};
        const section = make("span", compact ? "live-gpu live-gpu-compact" : "live-gpu", undefined, parent);
        section.dataset.sampleAt = gpu.measured_at || "";
        section.dataset.sampleAge = numeric(gpu.age_seconds) ? gpu.age_seconds : "";
        section.dataset.sampleReceived = receivedAt;
        section.dataset.reportedFresh = job.status === "RUNNING" && gpu.fresh === true ? "true" : "false";
        const devices = Array.isArray(gpu.devices) ? gpu.devices : [];
        const loads = devices.filter((device) => numeric(device.utilization_percent)
            && device.utilization_percent >= 0 && device.utilization_percent <= 100)
            .map((device) => formatted(device.utilization_percent, "٪"));
        if (compact) {
            if (loads.length) {
                const load = make("span", "live-gpu-load", loads.join(" / "), section);
                load.dir = "ltr";
                load.setAttribute("aria-label", "استفادهٔ زندهٔ GPU " + loads.join(" / "));
            }
            const empty = make("span", "live-gpu-empty", "—", section);
            empty.title = "نمونهٔ زندهٔ GPU در دسترس نیست";
            return;
        }
        make("span", "live-gpu-state", "", section).dataset.gpuState = "true";
        make("small", "live-gpu-age", "", section).dataset.gpuAge = "true";
        for (const device of devices) {
            const row = make("span", "live-device", undefined, section);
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
    }

    function renderJob(job, parent, account) {
        const key = account + ":" + (job.ref || job.id || "") + ":" + (job.version ?? "");
        const lines = Array.isArray(job.logs) ? job.logs : [];
        const {details, summary: header} = disclosure(
            parent, "live-job", key, job.status === "RUNNING" && lines.length > 0,
        );
        const ref = job.ref || job.id || "اجرای بدون شناسه";
        const name = make("span", "live-job-name", undefined, header);
        make("span", "live-job-account", account, name).dir = "ltr";
        const title = make("span", "live-job-ref", ref.split("/").pop(), name);
        title.dir = "ltr";
        title.title = safe(ref);
        if (Number.isInteger(job.version)) make("span", "live-job-version", "v" + job.version, name).dir = "ltr";
        if (lines.length) make("span", "live-job-output", "لاگ", name);
        badge(job.status || "UNKNOWN", header);
        const current = job.phase || job.stage || "";
        const phase = current.split(" | ", 1)[0];
        const batches = job.batches;
        const hasProgress = batches && numeric(batches.done) && numeric(batches.total) && batches.total > 0;
        const progress = make("span", "live-progress-block", undefined, header);
        if (hasProgress) {
            const count = make("span", "", number.format(batches.done) + " / " + number.format(batches.total), progress);
            count.dir = "ltr";
            const split = [];
            if (Number.isInteger(batches.cached_data_batches) && batches.cached_data_batches >= 0) {
                split.push("استفادهٔ مجدد: " + number.format(batches.cached_data_batches));
            }
            if (Number.isInteger(batches.fresh_data_batches_done) && batches.fresh_data_batches_done >= 0) {
                split.push("تازه محاسبه‌شده: " + number.format(batches.fresh_data_batches_done));
            }
            const caption = "آخرین لاگ · " + number.format(batches.done) + " از " + number.format(batches.total)
                + " دسته در مجموع" + (split.length ? " · " + split.join(" · ") : "");
            count.title = caption;
            count.setAttribute("aria-label", caption);
            if (split.length) {
                make("br", "", undefined, progress);
                make("small", "live-muted", split.join(" · "), progress);
            }
            if (job.status === "RUNNING" && batches.done === 0 && phase === "parallel_gpu_validation_and_compile") {
                make("small", "live-muted", "کنترل و کامپایل", progress);
            } else if (job.status === "RUNNING") {
                const bar = make("progress", "live-progress", undefined, progress);
                bar.max = batches.total;
                bar.value = batches.done;
                bar.setAttribute("aria-label", "پیشرفت اجرا");
            }
        } else make("span", "live-muted", "—", progress);
        renderGPU(job, header, true);
        const arrow = make("span", "live-chevron", undefined, header);
        arrow.setAttribute("aria-hidden", "true");
        const content = make("div", "live-job-detail", undefined, details);
        make("h3", "live-log-title", "خروجی اجرا", content);
        if (lines.length) {
            const log = make("pre", "live-job-log", undefined, content);
            log.dir = "ltr";
            log.tabIndex = 0;
            log.dataset.liveFocus = key + ":log";
            log.setAttribute("aria-label", "خروجی " + safe(ref));
            log.textContent = lines.map(safe).join("\n");
        } else {
            make("p", "live-muted", "هنوز لاگی برای این اجرا در دسترس نیست.", content);
        }
        const url = validKaggleURL(job.url);
        if (url) {
            const link = make("a", "live-job-link", ref, content);
            link.dir = "ltr";
            link.href = url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.dataset.liveFocus = key + ":link";
        }
        make("p", "live-version", Number.isInteger(job.version)
            ? "نسخهٔ دقیق " + number.format(job.version) + " · API کگل"
            : job.latest_only ? "کشف مستقیم از CLI کگل · وضعیت آخرین نسخه"
                : job.status === "SUBMISSION_UNCONFIRMED" ? "نسخهٔ ارسال‌شده در انتظار تأیید است."
                    : "آمادهٔ ارسال", content);
        if (current) make("p", "live-phase", phases[current] || phases[phase] || current, content);
        if (job.error) make("p", "live-job-error", job.error, content);
        renderGPU(job, content);
        const artifacts = job.artifacts || {};
        if (numeric(artifacts.verified_files)) {
            make("p", "live-artifacts", number.format(artifacts.verified_files) + " فایل کنترل‌شده"
                + (numeric(artifacts.bytes) ? " · " + formatted(artifacts.bytes / 1048576) + " مگابایت" : ""), content);
        }
        if (job.checked_at) {
            make("p", "live-checked", (job.latest_only ? "بررسی CLI " : "بررسی نسخهٔ دقیق ")
                + stamp(job.checked_at), content);
        }
        if (job.cli && !job.latest_only) {
            const cli = make("p", "live-cli", undefined, content);
            make("strong", "", "CLI · آخرین نسخه", cli);
            make("span", "", " " + statusText(job.cli.status) + " · " + stamp(job.cli.checked_at), cli);
            if (job.cli.error) make("small", "", "دریافت CLI ناموفق بود.", cli);
        }
    }

    function renderQuota(account, parent) {
        const {details: quotaBox, summary: header} = disclosure(parent, "live-quota", "quota:" + account.account);
        make("span", "live-account-name", account.account, header).dir = "ltr";
        const quota = account.quota || {};
        quotaBox.dataset.quotaAt = quota.checked_at || "";
        quotaBox.dataset.quotaStatus = quota.status || "";
        make("span", "live-quota-remaining", numeric(quota.remaining_hours)
            ? formatted(quota.remaining_hours, " ساعت باقی‌مانده") : "سهمیه نامشخص", header);
        const quotaDetail = make("div", "live-quota-detail", undefined, quotaBox);
        make("p", "live-quota-age", "", quotaDetail);
        if (numeric(quota.total_hours)) make("p", "", "سهمیهٔ کل " + formatted(quota.total_hours, " ساعت"), quotaDetail);
        if (numeric(quota.used_hours) && numeric(quota.total_hours) && quota.total_hours > 0) {
            const progress = make("progress", "live-quota-progress", undefined, quotaDetail);
            progress.max = quota.total_hours;
            progress.value = Math.max(0, Math.min(quota.total_hours, quota.used_hours));
            progress.setAttribute("aria-label", "سهمیهٔ مصرف‌شدهٔ حساب");
        }
    }

    function render(data) {
        const focused = document.activeElement && document.activeElement.dataset.liveFocus;
        const scrollByLog = new Map(Array.from(panel.querySelectorAll(".live-job[open] .live-job-log"))
            .filter((log) => log.clientHeight > 0)
            .map((log) => [log.dataset.liveFocus, {
                top: log.scrollTop,
                atEnd: log.scrollHeight - log.clientHeight - log.scrollTop < 2,
            }]));
        const shown = data.accounts;
        const accountNames = shown.map(({account}) => account);
        const options = Array.from(accountFilter.options).slice(1);
        if (options.length !== accountNames.length || options.some(({value}, index) => value !== accountNames[index])) {
            const selected = accountFilter.value;
            options.forEach((option) => option.remove());
            for (const account of accountNames) {
                const option = make("option", "", account, accountFilter);
                option.value = account;
                option.dir = "ltr";
            }
            accountFilter.value = accountNames.includes(selected) ? selected : "";
        }
        accountFilter.disabled = accountNames.length === 0;
        stage.textContent = safe(phases[data.stage] || data.stage || "");
        stage.hidden = Boolean(data.feeds) || !stage.textContent;
        localProgress.replaceChildren();
        const local = Array.isArray(data.local) ? data.local : [];
        localPanel.details.hidden = local.length === 0;
        localPanel.summary.textContent = "اجراهای CLI محلی (" + number.format(local.length) + ")";
        for (const fit of local) {
            const card = make("article", "live-local-card", undefined, localProgress);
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
                make("strong", "", "برازش پارامترهای ونگ · سه و چهارکلاسه", card);
                make("p", "", state + " · " + formatted(fit.attempts_complete) + " نامزد بررسی‌شده", card);
                continue;
            }
            const taskName = {"3class": "سه‌کلاسه", "4class": "چهارکلاسه"}[fit.task];
            const localStatus = {verified: "تأییدشده", running: "در حال اجرا", pending: "در انتظار"};
            make("strong", "", fit.title || fit.stage || taskName || "محاسبهٔ محلی", card);
            if (fit.title && fit.stage) make("p", "", fit.stage, card);
            const info = [localStatus[fit.status] || phases[fit.status] || fit.status];
            if (fit.measured_at) info.push("آخرین ثبت " + stamp(fit.measured_at));
            if (numeric(fit.charged_process_seconds)) info.push("CPU " + formatted(fit.charged_process_seconds, " ثانیه"));
            make("small", "", info.filter(Boolean).join(" · "), card);
        }
        const selected = accountFilter.value;
        const rows = shown.filter(({account}) => !selected || account === selected)
            .flatMap(({account, jobs}) => Array.isArray(jobs) ? jobs.map((job) => ({account, job})) : []);
        const rank = ({job}) => priority.indexOf(job.status || "UNKNOWN");
        const active = rows.filter((row) => rank(row) >= 0).sort((a, b) => rank(a) - rank(b));
        const other = rows.filter((row) => rank(row) < 0);
        activeList.replaceChildren();
        if (active.length) {
            renderJobList(active, activeList);
        } else {
            make("p", "live-empty", latest.updated_at
                ? "در آخرین بررسی، اجرایی در جریان یا در صف ثبت نشده است."
                : "در انتظار نخستین بررسی کگل…", activeList);
        }
        history.details.hidden = other.length === 0;
        history.summary.textContent = "اجراهای پایان‌یافته و پیشین (" + number.format(other.length) + ")";
        historyList.replaceChildren();
        if (other.length) renderJobList(other, historyList);
        quotas.details.hidden = false;
        quotaList.replaceChildren();
        shown.forEach((account) => renderQuota(account, quotaList));
        panel.querySelectorAll(".live-job[open] .live-job-log").forEach((log) => {
            const scroll = scrollByLog.get(log.dataset.liveFocus);
            log.scrollTop = !scroll || scroll.atEnd ? log.scrollHeight : scroll.top;
        });
        if (focused) {
            const target = Array.from(panel.querySelectorAll("[data-live-focus]"))
                .find((element) => element.dataset.liveFocus === focused);
            if (target?.closest(".live-section") === history.details && !history.details.open) {
                history.summary.focus({preventScroll: true});
            } else if (target) target.focus({preventScroll: true});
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
        freshness.textContent = seconds !== null
            ? (seconds > 90 ? "دریافت قدیمی · " : "آخرین دریافت · ") + duration(seconds) + " پیش"
            : "اولین بررسی کگل در حال انجام است.";
        if (seconds !== null && latest.refreshing) freshness.textContent += " · در حال بررسی";
        freshness.title = stamp(latest.updated_at) + " · بررسی کگل هر "
            + number.format(latest.refresh_interval_seconds || 30) + " ثانیه";
        if (seconds !== null && seconds > 90) freshness.classList.add("is-stale");
        else freshness.classList.remove("is-stale");
        const paused = latest.accounts.find((account) => Number.isFinite(Date.parse(account.status_retry_at)));
        statusPause.hidden = !paused;
        if (paused) {
            const retryAt = paused.status_retry_at;
            const remaining = Math.ceil((Date.parse(retryAt) - Date.now()) / 1000);
            const message = remaining > 0
                ? "مکث بررسی وضعیت " + paused.account + " پس از خطای ۴۲۹ کگل · بررسی بعدی " + stamp(retryAt)
                : "مکث بررسی وضعیت " + paused.account + " پایان یافت · در انتظار وضعیت تازه";
            if (statusPauseText.textContent !== message) statusPauseText.textContent = message;
            statusPauseCountdown.textContent = remaining > 0 ? " · " + retryCountdown(remaining) + " مانده" : "";
        }
        const feeds = latest.feeds;
        feedStatus.hidden = !feeds;
        if (feeds) {
            const profiles = feeds.kagitch;
            const kagitchAge = age(profiles.checked_at);
            kagitchStatus.textContent = "Kagitch · " + number.format(profiles.registered)
                + " از " + number.format(profiles.total) + " پروفایل ثبت‌شده";
            kagitchStatus.classList.toggle("is-stale", profiles.registered < profiles.total
                || kagitchAge === null || kagitchAge > 120);
            kagitchStatus.title = stamp(profiles.checked_at);
            const checked = feeds.cli.filter((item) => age(item.checked_at) !== null)
                .sort((a, b) => Date.parse(a.checked_at) - Date.parse(b.checked_at));
            const current = checked.filter((item) => item.status === "available" && age(item.checked_at) <= 120);
            const unavailable = feeds.cli.filter((item) => item.status !== "available").map((item) => item.account);
            cliStatus.textContent = "Kaggle CLI · " + number.format(current.length) + " از "
                + number.format(feeds.cli.length) + " حساب به‌روز";
            if (unavailable.length) cliStatus.textContent += " · دریافت ناموفق " + unavailable.join("، ");
            if (checked.length) cliStatus.textContent += " · آخرین بررسی " + stamp(checked.at(-1).checked_at);
            cliStatus.classList.toggle("is-stale", current.length < feeds.cli.length);
        }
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
            if (!state) return;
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
        banner.hidden = !text;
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
            else message("");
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

