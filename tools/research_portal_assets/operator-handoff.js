const form = document.querySelector("#receipt-form");
const refInput = document.querySelector("#notebook-ref");
const versionInput = document.querySelector("#notebook-version");
const ownerStatus = document.querySelector("#owner-status");
const message = document.querySelector("#receipt-message");
const packageList = document.querySelector("#smoke-packages");
const receiptList = document.querySelector("#operator-receipts");
const refPattern = /^[a-z0-9_][a-z0-9_-]{0,63}\/[a-z0-9][a-z0-9_-]{0,95}$/;
let packages = [];
let runs = [];
let busy = false;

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
        return card;
    }));
}

function localTime(stamp) {
    return new Intl.DateTimeFormat("fa-IR", {dateStyle: "short", timeStyle: "short", timeZone: "Asia/Tehran"}).format(new Date(stamp));
}

function renderRuns() {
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

function setBusy(value) {
    busy = value;
    for (const button of document.querySelectorAll("main button")) button.disabled = value;
}

async function update(suffix, target) {
    if (busy) return;
    setBusy(true);
    say(suffix === "/forget" ? "در حال برداشتن رسید…" : "در حال بررسی نسخه در Kaggle…");
    const {ref, version} = target;
    try {
        if (!suffix) {
            runs = (await request("/api/operator-runs", target)).runs;
            ownerStatus.value = "";
            renderRuns();
            setBusy(true);
        }
        runs = (await request("/api/operator-runs" + (suffix || "/check"), {ref, version})).runs;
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

async function start() {
    setBusy(true);
    const [smoke, receipts] = await Promise.allSettled([request("/operator-smoke.json"), request("/api/operator-runs")]);
    if (receipts.status === "fulfilled") {
        runs = receipts.value.runs;
        renderRuns();
    } else {
        receiptList.replaceChildren(node("p", "خواندن رسیدها ممکن نشد.", "muted"));
    }
    if (smoke.status === "fulfilled") {
        packages = smoke.value.packages;
        renderPackages();
    } else {
        packageList.replaceChildren(node("p", "بسته‌های آزمون در دسترس نیستند.", "muted"));
    }
    setBusy(false);
}

start();
