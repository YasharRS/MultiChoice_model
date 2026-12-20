const form = document.querySelector("#receipt-form");
const refInput = document.querySelector("#notebook-ref");
const versionInput = document.querySelector("#notebook-version");
const ownerStatus = document.querySelector("#owner-status");
const message = document.querySelector("#receipt-message");
const packageList = document.querySelector("#smoke-packages");
const receiptList = document.querySelector("#operator-receipts");
const probeForm = document.querySelector("#probe-form");
const probeInput = document.querySelector("#probe-json");
const probeMessage = document.querySelector("#probe-message");
const overlapLabel = document.querySelector("#gpu-overlap");
const oauthPanel = document.querySelector("#oauth-panel");
const oauthConfig = document.querySelector("#oauth-config");
const oauthAccounts = document.querySelector("#oauth-accounts");
const oauthSmoke = document.querySelector("#oauth-smoke");
const oauthCheck = document.querySelector("#oauth-check");
const oauthMessage = document.querySelector("#oauth-message");
const oauthRound = document.querySelector("#oauth-round");
const refPattern = /^[a-z0-9_][a-z0-9_-]{0,63}\/[a-z0-9][a-z0-9_-]{0,95}$/;
let packages = [];
let archivedCuda = [];
let runs = [];
let probes = [];
let gpuOverlap = null;
let busy = false;
let oauthSnapshot = null;
let oauthBusy = false;
let oauthPoll = null;
let oauthRevision = 0;
const oauthActivePhases = new Set(["preparing", "submitting", "running"]);
const oauthPhaseLabels = {
    preparing: "بررسی دسترسی و سهمیه",
    submitting: "ارسال نوت‌بوک‌ها",
    running: "در انتظار نتیجهٔ Kaggle",
    ambiguous: "نیازمند تطبیق رسید ارسال",
    finished: "دور به پایان رسید",
    preflight_failed: "بررسی پیش از ارسال ناموفق بود",
};

function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
}

async function request(path, payload) {
    const response = await fetch(path, payload === undefined ? {} : {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "پاسخ پرتال معتبر نیست.");
    return result;
}

function parseRef(input) {
    let ref = input.trim().toLowerCase();
    if (ref.startsWith("https://")) {
        const url = new URL(ref);
        const [, route, owner, slug] = url.pathname.split("/");
        if (url.protocol !== "https:" || !["www.kaggle.com", "kaggle.com"].includes(url.host)
            || url.username || url.password || route !== "code" || !owner || !slug) {
            throw new Error("لینک نوت‌بوک Kaggle را وارد کن.");
        }
        ref = owner + "/" + slug;
    }
    if (!refPattern.test(ref)) throw new Error("نام نوت‌بوک را به شکل owner/slug وارد کن.");
    return ref;
}

function say(text, error = false) {
    message.textContent = text;
    message.dataset.error = String(error);
}

function badge(row) {
    let label = "در انتظار رسید";
    if (row?.last_check === "verified") {
        label = row.kaggle_status;
    } else if (row?.owner_status) {
        label = "گزارش صاحب حساب · " + row.owner_status;
    } else if (row?.last_check === "unavailable") {
        label = "خوانده نشد";
    } else if (row) {
        label = "رسید ثبت شد";
    }
    const item = node("span", label, "status");
    item.dataset.tone = row?.last_check === "unavailable" || row?.kaggle_status === "ERROR" ? "warn"
        : row?.kaggle_status === "COMPLETE" ? "ok" : "neutral";
    return item;
}

function manualCudaProof(pack, row) {
    const proof = pack.cuda_proof;
    if (row?.last_check !== "verified" || row.kaggle_status !== "COMPLETE" || row.ref !== pack.ref
        || !Number.isSafeInteger(proof?.version) || proof.version < 1 || proof.version !== row.version
        || typeof proof.sha256 !== "string" || !/^[0-9a-f]{64}$/i.test(proof.sha256)
        || !Array.isArray(proof.devices) || !proof.devices.length
        || !proof.devices.every(device => typeof device === "string" && device.trim())) return null;
    const result = node("p", `خروجی CUDA نسخهٔ ${proof.version} تأیید شد · `, "note");
    result.append(node("bdi", proof.devices.join(", ")));
    return result;
}

const probeErrors = {
    authentication: "احراز هویت (401 یا عدم تطابق حساب)",
    forbidden: "دسترسی رد شد (403)",
    not_found: "نوت‌بوک پیدا نشد (404)",
    rate_limited: "محدودیت درخواست (429)",
    local: "خطای محلی پروفایل یا CLI",
    cli: "خطای CLI",
};

function renderPackages() {
    packageList.replaceChildren(...packages.map(pack => {
        const card = node("div", null, "package");
        const top = node("div", null, "package-top");
        const current = runs.filter(row => row.ref === pack.ref).sort((a, b) => b.version - a.version)[0];
        top.append(node("bdi", pack.owner), badge(current));
        const actions = node("div", null, "actions");
        const download = node("a", "دانلود بسته");
        download.href = "./" + pack.archive;
        download.download = pack.archive;
        download.setAttribute("aria-label", "دانلود بستهٔ " + pack.owner);
        const fill = node("button", "وارد کردن رسید");
        fill.type = "button";
        fill.setAttribute("aria-label", "وارد کردن رسید " + pack.owner);
        fill.addEventListener("click", () => {
            refInput.value = pack.ref;
            versionInput.value = current?.version || 1;
            ownerStatus.value = "";
            refInput.focus();
        });
        actions.append(download, fill);
        card.append(top, actions);
        const report = probes.find(probe => probe.account === pack.owner);
        if (report) {
            const status = report.latest_status || probeErrors[report.status_error];
            const quota = report.quota_error ? probeErrors[report.quota_error]
                : `${report.remaining_gpu_hours.toLocaleString("fa-IR")} ساعت`;
            const summary = node("p", "گزارش صاحب حساب · " + localTime(report.checked_at), "note");
            const statusLine = node("p", "وضعیت آخرین نسخه · " + status, "note");
            statusLine.append(document.createTextNode(" · "), node("bdi", report.ref));
            card.append(summary, statusLine, node("p", "سهمیهٔ GPU · " + quota, "note"));
        } else {
            card.append(node("p", "در انتظار استعلام از پروفایل صاحب حساب", "note"));
        }
        const proof = manualCudaProof(pack, current);
        if (proof) card.append(proof);
        return card;
    }));
}

function localTime(stamp) {
    return new Intl.DateTimeFormat("fa-IR", {dateStyle: "short", timeStyle: "short", timeZone: "Asia/Tehran"}).format(new Date(stamp));
}

function renderRuns() {
    overlapLabel.textContent = gpuOverlap
        ? `هم‌پوشانی آزمون GPU · ${gpuOverlap.accounts.length.toLocaleString("fa-IR")} حساب · ${gpuOverlap.seconds.toLocaleString("fa-IR", {maximumFractionDigits: 1})} ثانیه`
        : "هم‌پوشانی آزمون GPU هنوز تأیید نشده است.";
    if (gpuOverlap) overlapLabel.append(document.createTextNode(" · "), node("bdi", gpuOverlap.accounts.join(", ")));
    if (!runs.length) {
        receiptList.replaceChildren(node("p", "هنوز رسیدی ثبت نشده است.", "muted"));
        return;
    }
    receiptList.replaceChildren(...runs.map(row => {
        const article = node("article", null, "receipt");
        const details = node("div");
        const title = node("div", null, "receipt-title");
        const link = node("a");
        link.append(node("bdi", row.ref));
        link.href = "https://www.kaggle.com/code/" + row.ref;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        title.append(link, node("span", "نسخهٔ " + row.version), badge(row));
        details.append(title);
        if (row.verified_at) {
            details.append(node("p", "آخرین تأیید Kaggle · " + row.kaggle_status + " · " + localTime(row.verified_at), "receipt-meta"));
        }
        if (row.owner_reported_at) {
            details.append(node("p", "گزارش صاحب حساب · " + row.owner_status + " · " + localTime(row.owner_reported_at), "receipt-meta"));
        }
        if (row.cuda_proof) {
            const evidence = node("p", "خروجی nvidia-smi و محاسبهٔ GPU همین نسخه تأیید شد · ", "receipt-meta");
            evidence.append(node("bdi", row.cuda_proof.devices.join(", ")));
            details.append(evidence);
        } else {
            const historical = archivedCuda.find(pack => pack.ref === row.ref);
            const evidence = historical && manualCudaProof(historical, row);
            if (evidence) details.append(evidence);
        }
        if (row.last_check === "unavailable") {
            details.append(node("p", "Kaggle وضعیت این نسخه را برنگرداند. شمارهٔ نسخه و دسترسی مشاهده را بررسی کن.", "receipt-meta"));
        }
        const actions = node("div", null, "actions");
        const target = {ref: row.ref, version: row.version};
        const check = node("button", "بررسی همین نسخه");
        const forget = node("button", "برداشتن رسید");
        check.type = forget.type = "button";
        check.addEventListener("click", () => update("/check", target));
        forget.addEventListener("click", () => update("/forget", target));
        actions.append(check, forget);
        article.append(details, actions);
        return article;
    }));
}

function applyReceipts(snapshot) {
    runs = snapshot.runs;
    gpuOverlap = snapshot.gpu_overlap || null;
}

probeForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    probeMessage.dataset.error = "false";
    try {
        const report = JSON.parse(probeInput.value);
        probes = (await request("/api/operator-probes", report)).reports;
        probeInput.value = "";
        probeMessage.textContent = "نتیجهٔ استعلام ثبت شد.";
        renderPackages();
    } catch (error) {
        probeMessage.dataset.error = "true";
        probeMessage.textContent = error instanceof SyntaxError ? "خروجی JSON معتبر را وارد کن." : error.message;
    } finally {
        setBusy(false);
    }
});

function setBusy(value) {
    busy = value;
    for (const button of document.querySelectorAll("main section:not(#oauth-panel) button")) button.disabled = value;
}

async function update(suffix, target) {
    if (busy) return;
    setBusy(true);
    say(suffix === "/forget" ? "در حال برداشتن رسید…" : "در حال بررسی نسخه در Kaggle…");
    const {ref, version} = target;
    try {
        if (!suffix) {
            applyReceipts(await request("/api/operator-runs", target));
            ownerStatus.value = "";
            renderRuns();
            setBusy(true);
        }
        applyReceipts(await request("/api/operator-runs" + (suffix || "/check"), {ref, version}));
        const row = runs.find(run => run.ref === ref && run.version === version);
        if (suffix === "/forget") {
            say("رسید از پرتال برداشته شد.");
        } else if (row?.last_check === "verified") {
            say("وضعیت همین نسخه از Kaggle تأیید شد.");
        } else {
            say("رسید ذخیره شد. وضعیت این نسخه از Kaggle در دسترس نیست.", true);
        }
    } catch (error) {
        say(error.message, true);
    } finally {
        if (packages.length) renderPackages();
        renderRuns();
        setBusy(false);
    }
}

form.addEventListener("submit", event => {
    event.preventDefault();
    try {
        const target = {ref: parseRef(refInput.value), version: versionInput.valueAsNumber};
        if (ownerStatus.value) target.owner_status = ownerStatus.value;
        update("", target);
    } catch (error) {
        say(error.message, true);
    }
});

function oauthSay(text, error = false) {
    oauthMessage.textContent = text;
    oauthMessage.dataset.error = String(error);
}

function renderOAuth() {
    const configured = oauthSnapshot?.configured === true;
    oauthPanel.hidden = !configured;
    const accounts = oauthSnapshot?.accounts || [];
    const round = oauthSnapshot?.latest_round;
    const connected = accounts.filter(account => account.connected === true).length;
    if (configured) {
        oauthConfig.textContent = `${connected} از ${accounts.length} حساب متصل‌اند. با اتصال هر ۶ حساب، پرتال برای هر حساب یک نوت‌بوک آزمون خصوصی می‌فرستد.`;
    } else {
        oauthConfig.textContent = oauthSnapshot?.reason
            || "تنظیمات OAuth در دسترس نیست. ثبت برنامه نزد Kaggle و تنظیم شناسهٔ آن در پرتال را بررسی کن.";
    }
    oauthAccounts.replaceChildren(...accounts.map(account => {
        const card = node("div", null, "package");
        const top = node("div", null, "package-top");
        const indicator = node("span", account.connected ? "متصل" : "در انتظار تأیید صاحب حساب", "status");
        indicator.dataset.tone = account.connected ? "ok" : "neutral";
        top.append(node("bdi", account.owner), indicator);
        const action = account.connected ? "disconnect" : "connect";
        const button = node("button", account.connected ? "قطع اتصال در پرتال" : "اتصال در Kaggle");
        button.type = "button";
        button.disabled = oauthBusy || !configured;
        button.setAttribute("aria-label", button.textContent + " " + account.owner);
        button.addEventListener("click", () => oauthUpdate(action, account.owner));
        card.append(top, button);
        return card;
    }));
    oauthSmoke.disabled = oauthBusy || !configured || accounts.length !== 6 || connected !== 6 || round !== null;
    oauthCheck.hidden = !round;
    oauthCheck.disabled = oauthBusy || !configured || !round;
    renderOAuthRound(round);
    clearTimeout(oauthPoll);
    oauthPoll = !oauthBusy && oauthActivePhases.has(round?.phase)
        ? setTimeout(readOAuthProgress, 4000) : null;
}

function renderOAuthRound(round) {
    oauthRound.replaceChildren();
    if (!round) return;
    const title = node("p", "دور آزمون · ", "note");
    title.append(node("bdi", round.id));
    if (round.phase) title.append(document.createTextNode(" · "), node("bdi", oauthPhaseLabels[round.phase] || round.phase));
    oauthRound.append(title);
    for (const run of round.runs || []) {
        const row = node("div", null, "package");
        const details = node("div", null, "receipt-title");
        details.append(node("bdi", run.owner));
        if (refPattern.test(run.ref || "") && run.ref.startsWith(run.owner + "/")) {
            const link = node("a");
            link.append(node("bdi", run.ref));
            link.href = "https://www.kaggle.com/code/" + run.ref;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            details.append(link);
        }
        if (Number.isSafeInteger(run.version) && run.version > 0) {
            details.append(node("span", "نسخهٔ " + run.version));
        }
        details.append(node("bdi", run.status, "status"));
        row.append(details);
        if (run.cuda_verified === true) {
            const proof = node("p", "خروجی محاسبهٔ CUDA تأیید شد.", "note");
            if (run.devices?.length) proof.append(document.createTextNode(" · "), node("bdi", run.devices.join(", ")));
            row.append(proof);
        }
        oauthRound.append(row);
    }
}

async function readOAuthProgress() {
    const revision = oauthRevision;
    try {
        const snapshot = await request("/api/oauth");
        if (revision === oauthRevision) oauthSnapshot = snapshot;
    } catch {
        // Keep the last displayed snapshot and try the local status again.
    }
    if (revision === oauthRevision) renderOAuth();
}

async function oauthUpdate(action, owner) {
    if (oauthBusy) return;
    oauthRevision += 1;
    oauthBusy = true;
    renderOAuth();
    oauthSay("در حال انجام درخواست…");
    let redirecting = false;
    try {
        const snapshot = await request("/api/oauth/" + action, owner ? {owner} : {});
        if (action === "connect") {
            const url = new URL(snapshot.url);
            if (url.protocol !== "https:" || !["www.kaggle.com", "kaggle.com"].includes(url.host)
                || url.username || url.password || url.pathname !== "/api/v1/oauth2/authorize") {
                throw new Error("Unexpected authorization destination");
            }
            window.location.assign(url.href);
            redirecting = true;
        } else {
            oauthSnapshot = snapshot;
            oauthSay(action === "disconnect" ? "اتصال محلی حساب برداشته شد." : "آخرین وضعیت دور آزمون دریافت شد.");
        }
    } catch {
        oauthSay("پرتال نتوانست درخواست را انجام دهد. وضعیت اتصال و دور آزمون را بررسی کن.", true);
        if (action === "smoke" || action === "check") {
            try {
                oauthSnapshot = await request("/api/oauth");
            } catch {
                oauthSnapshot = null;
            }
        }
    } finally {
        oauthBusy = redirecting;
        renderOAuth();
    }
}

oauthSmoke.addEventListener("click", () => oauthUpdate("smoke"));
oauthCheck.addEventListener("click", () => oauthUpdate("check"));

function showOAuthCallback() {
    const url = new URL(window.location.href);
    const result = url.searchParams.get("oauth");
    if (result === "connected") {
        oauthSay("اتصال حساب تأیید شد.");
    } else if (result === "error") {
        oauthSay("اتصال تأیید نشد. نشست حساب موردنظر و مجوز در Kaggle را بررسی کن.", true);
    } else {
        return;
    }
    url.searchParams.delete("oauth");
    window.history.replaceState(null, "", url.pathname + url.search + url.hash);
}

async function start() {
    setBusy(true);
    showOAuthCallback();
    const [smoke, receipts, oauth, profileReports] = await Promise.allSettled([
        request("/operator-smoke.json"), request("/api/operator-runs"), request("/api/oauth"), request("/api/operator-probes"),
    ]);
    if (profileReports.status === "fulfilled") probes = profileReports.value.reports;
    if (receipts.status === "fulfilled") {
        applyReceipts(receipts.value);
        renderRuns();
    } else {
        receiptList.replaceChildren(node("p", "خواندن رسیدها ممکن نشد.", "muted"));
    }
    if (smoke.status === "fulfilled") {
        packages = smoke.value.packages;
        archivedCuda = smoke.value.archived_cuda_proofs || [];
        renderPackages();
        if (receipts.status === "fulfilled") renderRuns();
    } else {
        packageList.replaceChildren(node("p", "بسته‌های آزمون در دسترس نیستند.", "muted"));
    }
    if (oauth.status === "fulfilled") oauthSnapshot = oauth.value;
    renderOAuth();
    setBusy(false);
}

start();
