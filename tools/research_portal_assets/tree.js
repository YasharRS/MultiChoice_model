(() => {
    "use strict";

    const get = (id) => document.getElementById(id);
    const source = get("tree-data");
    const treePanel = get("research-tree-panel");
    const viewport = get("graph-viewport");
    const space = get("graph-space");
    const canvas = get("graph-canvas");
    const edges = get("graph-edges");
    const nodes = get("graph-nodes");
    const detail = get("graph-detail");
    const fitCharts = get("fit-charts");
    const fitModel = get("fit-charts-model");
    const fitImage = get("fit-charts-image");
    const fitFull = get("fit-charts-full");
    const fitBack = get("fit-charts-back");
    const fitCaption = get("fit-charts-caption");
    const count = get("graph-count");
    const zoomValue = get("zoom-value");
    const zoomIn = get("zoom-in");
    const zoomOut = get("zoom-out");
    const zoomFit = get("zoom-fit");
    const toggleAll = get("toggle-all");
    const currentTitle = get("tree-current-title");
    const currentStatus = get("tree-current-status");
    const currentNote = get("tree-current-note");
    const updateTimes = get("tree-update-times");
    const feedBanner = get("tree-feed-error");
    const recentSteps = get("tree-recent-steps");
    const activeLocations = get("tree-active-locations");
    const jumpActive = get("jump-active");
    if (!source || !treePanel || !viewport || !space || !canvas || !edges || !nodes || !detail) return;

    const branches = JSON.parse(source.textContent);
    const statuses = {
        best: "بهترین محفوظ",
        promising: "امیدوارکننده",
        failed: "تأیید نشد",
        control: "کنترل و تشخیص",
        pending: "آماده یا در انتظار",
        running: "در حال اجرا",
        untested: "آزموده‌نشده",
    };
    const filters = Array.from(document.querySelectorAll("[data-filter]"));
    const fa = new Intl.NumberFormat("fa-IR");
    const svg = "http://www.w3.org/2000/svg";
    const rootTitle = "مدل بینایی، ونگ و برازش رفتار انسان";
    const latestBranch = branches.findIndex((branch) => branch.id === "goal38");
    const initialBranch = latestBranch >= 0 ? latestBranch : Math.min(6, branches.length - 1);
    const progressLeaves = branches[latestBranch]?.leaves.filter((leaf) => leaf.progressKey) ?? [];
    const progressFigures = new Map(progressLeaves.filter((leaf) => leaf.fitFigure)
        .map((leaf) => [leaf.progressKey, leaf.fitFigure]));
    const defaultFitCaption = fitCaption.textContent;
    const open = new Set(initialBranch >= 0 ? [initialBranch] : []);
    let selected = initialBranch >= 0 ? {branch: initialBranch} : {};
    let filter = "all";
    let scale = 1;
    let size = {width: 1, height: 1};
    let priorWidth = 0;
    let scaleChosen = false;
    let pan = null;
    let progressTimer;
    let progressInFlight = false;
    let dynamicInitialized = false;
    let treeTouched = false;
    let lastTreeState = null;
    let lastMonitor = {};
    let feedError = "";
    let stepsSignature = "";
    let executing = new Set();
    let executionSignature = "";
    let activeCursor = 0;
    const treeClock = new Intl.DateTimeFormat("fa-IR", {
        month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit", timeZone: "Asia/Tehran",
    });

    function publicText(value, limit = 1800) {
        return typeof value === "string" ? value.slice(0, limit) : "";
    }

    function officialNotebookURL(value) {
        if (typeof value !== "string") return null;
        try {
            const url = new URL(value);
            return url.protocol === "https:" && url.hostname === "www.kaggle.com"
                && !url.username && !url.password && !url.port && !url.search && !url.hash
                && /^\/code\/[A-Za-z0-9_-]+\/[A-Za-z0-9_-]+\/?$/.test(url.pathname) ? url.href : null;
        } catch {
            return null;
        }
    }

    function treeStamp(value) {
        const parsed = Date.parse(value);
        return Number.isFinite(parsed) ? treeClock.format(parsed) + " تهران" : "هنوز ثبت نشده";
    }

    function updateFeedHealth(repaint = true) {
        if (!feedBanner) return;
        if (!lastTreeState) {
            feedBanner.textContent = feedError;
            feedBanner.hidden = !feedError;
            return updateActiveLocations(repaint);
        }
        const checked = Date.parse(lastTreeState.checked_at);
        const age = (Date.now() - checked) / 1000;
        const stale = !Number.isFinite(age) || age < -1 || age > 90;
        let warning = feedError;
        if (!warning && ["error", "stale", "degraded"].includes(lastMonitor.state)) {
            warning = "خواندن وضعیت اجراها متوقف یا ناقص است؛ آخرین وضعیت ثبت‌شده نمایش داده می‌شود.";
        }
        if (!warning && stale) warning = "گزارش درخت قدیمی است؛ زمان آخرین خواندن را بررسی کن.";
        if (lastTreeState.persistence_error) warning += (warning ? " " : "")
            + "ذخیرهٔ تاریخچهٔ گام‌ها ناموفق بود؛ وضعیت موجود روی صفحه حفظ شده است.";
        if (Number(lastTreeState.read_errors) > 0) warning += (warning ? " " : "")
            + "خواندن بخشی از شواهد پژوهش ناموفق بود؛ اطلاعات قبلی تا خواندن موفق بعدی حفظ شده است.";
        feedBanner.textContent = warning;
        feedBanner.hidden = !warning;
        return updateActiveLocations(repaint);
    }

    function updateActiveLocations(repaint = true) {
        const checked = Date.parse(lastTreeState?.checked_at);
        const age = (Date.now() - checked) / 1000;
        const healthy = !feedError && !["error", "stale"].includes(lastMonitor.state)
            && Number.isFinite(age) && age >= 0 && age <= 90;
        const active = [];
        if (healthy) branches.forEach((branch, branchIndex) => {
            branch.leaves.forEach((leaf, leafIndex) => {
                const activity = leaf.activity;
                const readAge = (Date.now() - Date.parse(activity?.checked_at)) / 1000;
                if (activity?.state === "running" && readAge >= 0 && readAge <= 90)
                    active.push({id: leaf.id, title: leaf.title, phase: activity.phase, branchIndex, leafIndex});
            });
        });
        const signature = JSON.stringify({healthy, active});
        if (signature === executionSignature) return false;
        executionSignature = signature;
        executing = new Set(active.map((entry) => entry.id));
        if (jumpActive) {
            jumpActive.disabled = !active.length;
            jumpActive.textContent = active.length ? "رفتن به مرحلهٔ فعال (" + fa.format(active.length) + ")" : "مرحلهٔ فعالی گزارش نشده";
        }
        if (activeLocations) {
            activeLocations.replaceChildren();
            for (const entry of active) {
                const button = addText(activeLocations, "button", "در حال بررسی · " + entry.title + " · " + entry.phase, "tool");
                button.type = "button";
                button.dataset.activeId = entry.id;
            }
            if (!active.length) addText(activeLocations, "p", healthy
                ? "اکنون اجرای فعالی با وضعیت تازه گزارش نشده است."
                : "محل اجرای فعال پس از دریافت وضعیت تازه مشخص می‌شود.", "muted");
        }
        if (repaint) {
            const position = {left: viewport.scrollLeft, top: viewport.scrollTop};
            render();
            viewport.scrollLeft = position.left;
            viewport.scrollTop = position.top;
        }
        return true;
    }

    function revealActive(identity) {
        updateFeedHealth();
        const choices = branches.flatMap((branch, branchIndex) => branch.leaves
            .map((leaf, leafIndex) => ({leaf, branchIndex, leafIndex})).filter(({leaf}) => executing.has(leaf.id)));
        if (!choices.length) return;
        const target = identity ? choices.find(({leaf}) => leaf.id === identity) : choices[activeCursor++ % choices.length];
        if (!target) return;
        treeTouched = true;
        if (filter !== "all" && target.leaf.status !== filter) {
            filter = "all";
            filters.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.filter === "all")));
        }
        open.add(target.branchIndex);
        selected = {branch: target.branchIndex, leaf: target.leafIndex};
        render();
        const key = "leaf:" + target.branchIndex + ":" + target.leafIndex;
        const targetNode = Array.from(nodes.querySelectorAll("[data-node-key]")).find((element) => element.dataset.nodeKey === key);
        if (targetNode) {
            viewport.scrollLeft = targetNode.offsetLeft * scale - (viewport.clientWidth - targetNode.offsetWidth * scale) / 2;
            viewport.scrollTop = targetNode.offsetTop * scale - (viewport.clientHeight - targetNode.offsetHeight * scale) / 2;
            viewport.scrollIntoView({block: "nearest"});
            targetNode.focus({preventScroll: true});
        }
    }

    function updateTreeState(state, monitor) {
        if (!state || state.schema !== "research_tree_state_v1" || !Array.isArray(state.branches)) return false;
        let changed = false;
        let initialSelection = null;
        let nextFocusKey;
        for (const incoming of state.branches) {
            // Runtime discovery owns this branch; historical reviewed results
            // and protected best leaves remain owned by their original records.
            if (!incoming || incoming.id !== "current-runs" || !Array.isArray(incoming.leaves)) continue;
            let branchIndex = branches.findIndex((branch) => branch.id === incoming.id);
            if (branchIndex < 0) {
                branchIndex = branches.length;
                branches.push({id: incoming.id, title: "اجرای پژوهش جاری", note: "", leaves: []});
                changed = true;
            }
            const branch = branches[branchIndex];
            const selectedId = selected.branch === branchIndex ? branch.leaves[selected.leaf]?.id : null;
            const focusParts = document.activeElement?.dataset.nodeKey?.split(":") || [];
            const focusedHere = focusParts[0] === "leaf" && Number(focusParts[1]) === branchIndex;
            const focusedId = focusedHere ? branch.leaves[Number(focusParts[2])]?.id : null;
            const incomingIds = new Set();
            const note = publicText(incoming.note);
            if (branch.note !== note) { branch.note = note; changed = true; }
            for (const entry of incoming.leaves) {
                if (!entry || typeof entry.id !== "string" || !entry.id || entry.id.length > 300) continue;
                incomingIds.add(entry.id);
                const next = {
                    id: entry.id, title: publicText(entry.title, 350) || "گام پژوهش",
                    status: Object.hasOwn(statuses, entry.status) && !["best", "promising"].includes(entry.status)
                        ? entry.status : "control",
                    note: publicText(entry.note), url: officialNotebookURL(entry.url),
                    activity: entry.activity && typeof entry.activity === "object" ? {
                        state: entry.activity.state, phase: publicText(entry.activity.phase, 200),
                        checked_at: entry.activity.checked_at,
                    } : null,
                };
                const index = branch.leaves.findIndex((leaf) => leaf.id === next.id);
                if (index < 0) { branch.leaves.push(next); changed = true; }
                else if (JSON.stringify(branch.leaves[index]) !== JSON.stringify(next)) {
                    Object.assign(branch.leaves[index], next);
                    changed = true;
                }
            }
            // This one dynamic branch is an authoritative bounded snapshot.
            // Match IDs before pruning so retained selections survive reindexing.
            const retained = branch.leaves.filter((leaf) => incomingIds.has(leaf.id));
            if (retained.length !== branch.leaves.length) { branch.leaves = retained; changed = true; }
            if (selectedId) {
                const index = branch.leaves.findIndex((leaf) => leaf.id === selectedId);
                selected = index < 0 ? {branch: branchIndex} : {branch: branchIndex, leaf: index};
            }
            if (focusedHere) {
                const index = branch.leaves.findIndex((leaf) => leaf.id === focusedId);
                nextFocusKey = index < 0 ? "branch:" + branchIndex : "leaf:" + branchIndex + ":" + index;
            }
            if (!dynamicInitialized && branch.leaves.length) {
                dynamicInitialized = true;
                if (!treeTouched) {
                    open.add(branchIndex);
                    selected = {branch: branchIndex};
                    initialSelection = branchIndex;
                    changed = true;
                }
            }
        }
        lastTreeState = state;
        lastMonitor = monitor && typeof monitor === "object" ? monitor : {};
        if (currentTitle) currentTitle.textContent = publicText(state.current?.title, 350) || "وضعیت جاری پژوهش";
        if (currentStatus) {
            const status = Object.hasOwn(statuses, state.current?.status)
                && !["best", "promising"].includes(state.current.status) ? state.current.status : "control";
            currentStatus.textContent = statuses[status];
            currentStatus.dataset.status = status;
            currentStatus.hidden = false;
        }
        if (currentNote) currentNote.textContent = publicText(state.current?.note);
        if (updateTimes) updateTimes.textContent = "آخرین تغییر مؤثر: " + treeStamp(state.changed_at)
            + " · آخرین خواندن: " + treeStamp(state.checked_at);
        const steps = (Array.isArray(state.recent_steps) ? state.recent_steps : [])
            .filter((step) => step && typeof step.id === "string")
            .slice().sort((a, b) => (Date.parse(b.at) || 0) - (Date.parse(a.at) || 0)).slice(0, 6);
        const signature = JSON.stringify(steps);
        if (recentSteps && signature !== stepsSignature) {
            stepsSignature = signature;
            recentSteps.replaceChildren();
            if (!steps.length) addText(recentSteps, "li", "هنوز تغییر مؤثری ثبت نشده است.");
            for (const step of steps) {
                const item = addText(recentSteps, "li", "");
                addText(item, "strong", publicText(step.title, 350) || "گام پژوهش");
                const time = addText(item, "time", treeStamp(step.at));
                if (Number.isFinite(Date.parse(step.at))) time.dateTime = step.at;
                if (step.note) addText(item, "p", publicText(step.note));
            }
        }
        const activityChanged = updateFeedHealth(false);
        if (changed || activityChanged) {
            const position = {left: viewport.scrollLeft, top: viewport.scrollTop};
            render(nextFocusKey);
            viewport.scrollLeft = position.left;
            viewport.scrollTop = position.top;
            if (initialSelection !== null) {
                const initialNode = nodes.querySelector('[data-node-key="branch:' + initialSelection + '"]');
                if (initialNode) viewport.scrollTop = initialNode.offsetTop * scale
                    - (viewport.clientHeight - initialNode.offsetHeight * scale) / 2;
            }
        }
        return true;
    }

    function matching(branch) {
        return branch.leaves
            .map((leaf, index) => ({...leaf, index}))
            .filter((leaf) => filter === "all" || leaf.status === filter);
    }

    function desktopLayout(groups) {
        const rootX = 650;
        const branchX = 342;
        const leafX = 20;
        const branchHeight = 48;
        const leafHeight = 76;
        const leafStep = 86;
        const margin = 20;
        const multi = groups.filter((group) => group.visible.length).length > 1;
        const heights = groups.map(({visible}) => multi
            ? Math.max(60, visible.length * leafStep + 8)
            : 60);
        const spineHeight = heights.reduce((sum, height) => sum + height, 0);
        const tallestLeaves = Math.max(0, ...groups.map(({visible}) => visible.length * leafStep));
        const contentHeight = Math.max(spineHeight, tallestLeaves);
        let y = margin + (contentHeight - spineHeight) / 2;
        const layouts = groups.map((group, index) => {
            const centerY = y + heights[index] / 2;
            y += heights[index];
            const stackHeight = Math.max(0, (group.visible.length - 1) * leafStep + leafHeight);
            const top = Math.max(margin, Math.min(centerY - stackHeight / 2, margin + contentHeight - stackHeight));
            return {
                branch: {x: branchX, y: centerY - branchHeight / 2, w: 248, h: branchHeight},
                leaves: group.visible.map((_, leaf) => ({
                    x: leafX, y: top + leaf * leafStep, w: 262, h: leafHeight,
                })),
            };
        });
        return {
            width: 894,
            height: contentHeight + 2 * margin,
            root: {x: rootX, y: margin + (contentHeight - 76) / 2, w: 224, h: 76},
            groups: layouts,
            narrow: false,
        };
    }

    function mobileLayout(groups, viewportWidth) {
        const width = Math.max(268, viewportWidth);
        const root = {x: 12, y: 12, w: width - 24, h: 58};
        let y = 94;
        const layouts = groups.map(({visible}) => {
            const branch = {x: 12, y, w: width - 44, h: 48};
            y += 58;
            const leaves = visible.map(() => {
                const leaf = {x: 12, y, w: width - 70, h: 76};
                y += 84;
                return leaf;
            });
            if (leaves.length) y += 6;
            return {branch, leaves};
        });
        return {width, height: y + 8, root, groups: layouts, narrow: true};
    }

    function addText(parent, tag, text, className) {
        const element = document.createElement(tag);
        if (className) element.className = className;
        element.textContent = text;
        parent.append(element);
        return element;
    }

    function node(fragment, key, kind, title, box, options = {}) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "node node-" + kind + (options.empty ? " is-empty" : "");
        button.dataset.nodeKey = key;
        if (options.status) button.dataset.status = options.status;
        button.setAttribute("aria-pressed", String(Boolean(options.selected)));
        if (kind === "branch") button.setAttribute("aria-expanded", String(Boolean(options.expanded)));
        if (options.selected) button.classList.add("is-selected");
        if (options.executing) {
            button.classList.add("is-executing");
            button.setAttribute("aria-label", title + " · در حال بررسی" + (options.phase ? " · " + options.phase : ""));
            addText(button, "span", "", "node-active-dot").setAttribute("aria-hidden", "true");
        }
        Object.assign(button.style, {
            left: box.x + "px",
            top: box.y + "px",
            width: box.w + "px",
            height: box.h + "px",
        });
        button.title = title + (options.executing ? " · در حال بررسی" + (options.phase ? " · " + options.phase : "") : "");
        if (options.index !== undefined) addText(button, "span", fa.format(options.index), "node-index");
        const copy = addText(button, "span", "", "node-copy");
        addText(copy, "span", title, "node-label");
        if (kind === "leaf" && options.executing)
            addText(copy, "span", "در حال بررسی · " + (options.phase || "اجرای محاسبه"), "node-activity");
        if (options.count !== undefined) addText(button, "span", fa.format(options.count), "node-count");
        fragment.append(button);
    }

    function edge(fragment, from, to, kind, options = {}) {
        const fromY = from.y + from.h / 2;
        const toY = to.y + to.h / 2;
        const toX = to.x + to.w;
        let command;
        if (options.narrow && kind === "root") {
            const rail = from.x + from.w;
            const stem = from.y + from.h;
            command = "M " + rail + " " + stem + " V " + toY + " H " + toX;
        } else if (options.narrow) {
            const rail = from.x + from.w - 8;
            command = "M " + rail + " " + (from.y + from.h) + " V " + toY + " H " + toX;
        } else {
            const fromX = from.x;
            const midX = (fromX + toX) / 2;
            command = "M " + fromX + " " + fromY + " C " + midX + " " + fromY + ", "
                + midX + " " + toY + ", " + toX + " " + toY;
        }
        const path = document.createElementNS(svg, "path");
        path.setAttribute("d", command);
        path.setAttribute("class", "edge edge-" + kind + (options.selected ? " is-selected" : "")
            + (options.executing ? " is-executing" : ""));
        path.setAttribute("fill", "none");
        path.setAttribute("stroke", "currentColor");
        path.setAttribute("vector-effect", "non-scaling-stroke");
        if (options.status) path.setAttribute("data-status", options.status);
        fragment.append(path);
    }

    function applyScale(next, anchor) {
        const bounded = Math.max(0.20, Math.min(2, next));
        const center = anchor && {
            x: (viewport.scrollLeft + anchor.x) / scale,
            y: (viewport.scrollTop + anchor.y) / scale,
        };
        scale = bounded;
        canvas.style.transform = "scale(" + scale + ")";
        space.style.width = Math.ceil(size.width * scale) + "px";
        space.style.height = Math.ceil(size.height * scale) + "px";
        if (center) {
            viewport.scrollLeft = center.x * scale - anchor.x;
            viewport.scrollTop = center.y * scale - anchor.y;
        }
        if (zoomValue) zoomValue.textContent = fa.format(Math.round(scale * 100)) + "٪";
        if (zoomOut) zoomOut.disabled = scale <= 0.20;
        if (zoomIn) zoomIn.disabled = scale >= 2;
    }

    function fit() {
        treeTouched = true;
        scaleChosen = true;
        applyScale(Math.min(1, viewport.clientWidth / size.width, viewport.clientHeight / size.height));
        viewport.scrollLeft = 0;
        viewport.scrollTop = 0;
    }

    function detailFor(groups) {
        detail.replaceChildren();
        const group = groups[selected.branch];
        const leaf = group?.leaves.find((item) => item.index === selected.leaf);
        const figure = leaf?.fitFigure;
        fitCharts.hidden = !figure;
        if (figure) {
            fitModel.textContent = leaf.title;
            fitCaption.textContent = figure.caption || defaultFitCaption;
            fitImage.alt = leaf.title + "، مقایسهٔ انسان و مدل در دقت، زمان تصمیم، زمان واکنش و اطمینان";
            if (fitImage.getAttribute("src") !== figure.path) {
                fitImage.width = figure.width;
                fitImage.height = figure.height;
                fitImage.src = figure.path;
                fitFull.href = figure.path;
                fitImage.parentElement.scrollLeft = 0;
            }
        }
        if (!group) {
            addText(detail, "h3", "نمای کلی پروژه", "detail-title");
            addText(detail, "p", "شاخه‌ها را باز کنید و یک نتیجه را برای دیدن جزئیات انتخاب کنید.", "detail-note");
            return;
        }
        if (leaf) {
            addText(detail, "p", group.branch.title, "detail-parent");
            const badge = addText(detail, "span", statuses[leaf.status] || "", "detail-status");
            badge.dataset.status = leaf.status;
            addText(detail, "h3", leaf.title, "detail-title");
            addText(detail, "p", leaf.note, "detail-note");
            if (executing.has(leaf.id)) addText(detail, "p", "در حال بررسی: " + leaf.activity.phase, "detail-activity");
            const notebook = officialNotebookURL(leaf.url);
            if (notebook) {
                const link = addText(detail, "a", "مشاهدهٔ نوت‌بوک در Kaggle");
                link.href = notebook;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
            }
            if (leaf.plan) {
                const list = document.createElement("dl");
                list.className = "detail-plan";
                for (const [label, value] of [
                    ["اولویت پیشنهادی", leaf.plan.priority],
                    ["دلیل بررسی", leaf.plan.why],
                    ["آزمون پیشنهادی", leaf.plan.test],
                ]) {
                    addText(list, "dt", label);
                    addText(list, "dd", value);
                }
                addText(list, "dt", "مدرک پژوهش");
                const sources = document.createElement("dd");
                for (const file of leaf.plan.sources) {
                    addText(sources, "code", file).dir = "ltr";
                }
                list.append(sources);
                detail.append(list);
            }
            return;
        }
        addText(detail, "h3", group.branch.title, "detail-title");
        if (group.branch.note) addText(detail, "p", group.branch.note, "detail-note");
        if (!group.leaves.length) {
            addText(detail, "p", "برای فیلتر فعلی نتیجه‌ای در این شاخه نیست.", "detail-note");
            return;
        }
        const list = document.createElement("ul");
        list.className = "detail-leaves";
        for (const entry of group.leaves) {
            const item = document.createElement("li");
            const button = addText(item, "button", entry.title, "detail-leaf");
            button.type = "button";
            button.dataset.nodeKey = "leaf:" + selected.branch + ":" + entry.index;
            button.dataset.status = entry.status;
            list.append(item);
        }
        detail.append(list);
    }

    function render(focusKey) {
        const width = viewport.clientWidth;
        if (width <= 0) return;
        priorWidth = width;
        const groups = branches.map((branch, index) => {
            const leaves = matching(branch);
            return {branch, leaves, visible: open.has(index) ? leaves : []};
        });
        const layout = width <= 620 ? mobileLayout(groups, width) : desktopLayout(groups);
        size = {width: layout.width, height: layout.height};
        for (const layer of [canvas, nodes]) {
            layer.style.width = size.width + "px";
            layer.style.height = size.height + "px";
        }
        edges.setAttribute("width", String(size.width));
        edges.setAttribute("height", String(size.height));
        edges.setAttribute("viewBox", "0 0 " + size.width + " " + size.height);
        const nodeFragment = document.createDocumentFragment();
        const edgeFragment = document.createDocumentFragment();
        const activeKey = typeof focusKey === "string" ? focusKey
            : document.activeElement && document.activeElement.dataset.nodeKey;
        node(nodeFragment, "root", "root", rootTitle, layout.root, {selected: selected.branch === undefined, executing: executing.size > 0});
        let shown = 0;
        let drawn = 0;
        groups.forEach((group, index) => {
            const positions = layout.groups[index];
            const focused = selected.branch === index;
            const branchExecuting = group.branch.leaves.some((leaf) => executing.has(leaf.id));
            shown += group.leaves.length;
            drawn += group.visible.length;
            edge(edgeFragment, layout.root, positions.branch, "root", {narrow: layout.narrow, selected: focused, executing: branchExecuting});
            node(nodeFragment, "branch:" + index, "branch", group.branch.title, positions.branch, {
                index: index + 1, count: group.leaves.length, selected: focused && selected.leaf === undefined,
                expanded: open.has(index), empty: group.leaves.length === 0,
                executing: branchExecuting,
            });
            group.visible.forEach((leaf, i) => {
                const active = focused && selected.leaf === leaf.index;
                edge(edgeFragment, positions.branch, positions.leaves[i], "leaf", {
                    narrow: layout.narrow, status: leaf.status, selected: active,
                    executing: executing.has(leaf.id),
                });
                node(nodeFragment, "leaf:" + index + ":" + leaf.index, "leaf", leaf.title, positions.leaves[i], {
                    status: leaf.status, selected: active,
                    executing: executing.has(leaf.id), phase: leaf.activity?.phase,
                });
            });
        });
        edges.replaceChildren(edgeFragment);
        nodes.replaceChildren(nodeFragment);
        detailFor(groups);
        if (count) {
            const totalLeaves = branches.reduce((total, branch) => total + branch.leaves.length, 0);
            count.textContent = fa.format(shown) + " از " + fa.format(totalLeaves)
                + " نتیجه · " + fa.format(drawn) + " گره باز";
        }
        const eligible = groups.map((group, i) => group.leaves.length ? i : -1).filter((i) => i >= 0);
        const allOpen = eligible.length > 0 && eligible.every((i) => open.has(i));
        if (toggleAll) {
            toggleAll.disabled = eligible.length === 0;
            toggleAll.setAttribute("aria-pressed", String(allOpen));
            toggleAll.textContent = allOpen ? "بستن همهٔ شاخه‌ها" : "باز کردن همهٔ شاخه‌ها";
        }
        const initialScale = layout.narrow ? 1 : Math.min(1, width / size.width);
        applyScale(scaleChosen ? scale : initialScale);
        if (activeKey) {
            const active = Array.from(nodes.querySelectorAll("[data-node-key]"))
                .find((element) => element.dataset.nodeKey === activeKey);
            if (active) active.focus({preventScroll: true});
        }
    }

    function choose(event) {
        const button = event.target.closest("[data-node-key]");
        if (!button) return;
        treeTouched = true;
        const [type, branchKey, leafKey] = button.dataset.nodeKey.split(":");
        if (type === "root") {
            selected = {};
        } else {
            const branch = Number(branchKey);
            if (type === "leaf") {
                open.add(branch);
                selected = {branch, leaf: Number(leafKey)};
            } else {
                if (open.has(branch)) open.delete(branch);
                else if (matching(branches[branch]).length) open.add(branch);
                selected = {branch};
            }
        }
        render();
        if (type === "leaf" && !fitCharts.hidden) {
            fitCharts.focus({preventScroll: true});
            fitCharts.scrollIntoView({block: "start"});
        }
    }

    nodes.addEventListener("click", choose);
    detail.addEventListener("click", choose);
    jumpActive?.addEventListener("click", () => revealActive());
    activeLocations?.addEventListener("click", (event) => {
        const identity = event.target.closest("[data-active-id]")?.dataset.activeId;
        if (identity) revealActive(identity);
    });
    fitBack.addEventListener("click", () => {
        const leaf = nodes.querySelector('[data-node-key="leaf:' + selected.branch + ':' + selected.leaf + '"]');
        const target = leaf || viewport;
        target.focus({preventScroll: true});
        target.scrollIntoView({block: "center", inline: "nearest"});
    });
    filters.forEach((button) => {
        button.addEventListener("click", () => {
            treeTouched = true;
            filter = button.dataset.filter;
            filters.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
            const current = branches[selected.branch];
            const first = branches.findIndex((branch) => matching(branch).length);
            if (!current || !matching(current).length) selected = first >= 0 ? {branch: first} : {};
            else if (!matching(current).some((leaf) => leaf.index === selected.leaf)) {
                selected = {branch: selected.branch};
            }
            if (selected.branch !== undefined) open.add(selected.branch);
            render();
            const branchNode = nodes.querySelector('[data-node-key="branch:' + selected.branch + '"]');
            if (branchNode) {
                viewport.scrollTop = branchNode.offsetTop * scale
                    - (viewport.clientHeight - branchNode.offsetHeight * scale) / 2;
            }
        });
    });
    if (toggleAll) toggleAll.addEventListener("click", () => {
        treeTouched = true;
        const allOpen = toggleAll.getAttribute("aria-pressed") === "true";
        open.clear();
        if (!allOpen) {
            branches.forEach((branch, index) => { if (matching(branch).length) open.add(index); });
        } else if (selected.branch !== undefined) {
            selected = {branch: selected.branch};
        }
        render();
    });
    function zoomBy(multiplier) {
        treeTouched = true;
        scaleChosen = true;
        applyScale(scale * multiplier, {x: viewport.clientWidth / 2, y: viewport.clientHeight / 2});
    }
    if (zoomIn) zoomIn.addEventListener("click", () => zoomBy(1.18));
    if (zoomOut) zoomOut.addEventListener("click", () => zoomBy(1 / 1.18));
    if (zoomFit) zoomFit.addEventListener("click", fit);

    viewport.addEventListener("pointerdown", (event) => {
        if (event.pointerType !== "mouse" || event.button !== 0 || event.target.closest("button, a")) return;
        treeTouched = true;
        pan = {
            pointer: event.pointerId, x: event.clientX, y: event.clientY,
            left: viewport.scrollLeft, top: viewport.scrollTop,
        };
        viewport.setPointerCapture(event.pointerId);
        viewport.classList.add("is-panning");
        event.preventDefault();
    });
    viewport.addEventListener("pointermove", (event) => {
        if (!pan || pan.pointer !== event.pointerId) return;
        viewport.scrollLeft = pan.left + pan.x - event.clientX;
        viewport.scrollTop = pan.top + pan.y - event.clientY;
    });
    function endPan(event) {
        if (!pan || pan.pointer !== event.pointerId) return;
        pan = null;
        viewport.classList.remove("is-panning");
    }
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
        viewport.addEventListener(event, endPan);
    }

    function updateProgress(progress) {
        let changed = false;
        for (const leaf of progressLeaves) {
            const entry = progress?.[leaf.progressKey];
            if (!entry) continue;
            const next = {
                status: Object.hasOwn(statuses, entry.status) ? entry.status : leaf.status,
                title: typeof entry.title === "string" && entry.title ? entry.title : leaf.title,
                note: typeof entry.note === "string" && entry.note ? entry.note : leaf.note,
            };
            const figure = progressFigures.get(leaf.progressKey);
            const path = typeof entry.fitFigure === "string" ? entry.fitFigure : entry.fitFigure?.path;
            if (figure && (path === figure.path || path === figure.path.slice(2))) next.fitFigure = figure;
            for (const [key, value] of Object.entries(next)) {
                if (leaf[key] === value) continue;
                leaf[key] = value;
                changed = true;
            }
        }
        if (changed) render();
    }

    const treeVisible = () => !document.hidden && !treePanel.hidden;
    async function pollProgress() {
        clearTimeout(progressTimer);
        if (!treeVisible() || progressInFlight) return;
        progressInFlight = true;
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 15000);
        try {
            const response = await fetch("/api/status", {
                cache: "no-store", credentials: "same-origin", signal: controller.signal,
            });
            if (!response.ok) throw new Error("status unavailable");
            const data = await response.json();
            if (!data || typeof data !== "object") throw new Error("invalid status");
            if (treeVisible()) {
                feedError = data.error ? "خواندن وضعیت پژوهش با خطا روبه‌رو شد؛ آخرین اطلاعات ثبت‌شده حفظ شده است." : "";
                updateProgress(data.tree_progress);
                if (!updateTreeState(data.tree_state, data.monitor)) {
                    feedError = "گزارش گام‌های جاری پژوهش در دسترس نیست؛ آخرین درخت ثبت‌شده نمایش داده می‌شود.";
                }
                updateFeedHealth();
            }
        } catch {
            feedError = "اتصال به گزارش خودکار پژوهش برقرار نشد؛ آخرین درخت و انتخاب شما حفظ شده است.";
            updateFeedHealth();
        } finally {
            clearTimeout(timeout);
            progressInFlight = false;
            if (treeVisible()) progressTimer = setTimeout(pollProgress, 15000);
        }
    }

    render();
    if (typeof ResizeObserver === "function") {
        new ResizeObserver(() => { if (viewport.clientWidth !== priorWidth) render(); }).observe(viewport);
    } else {
        window.addEventListener("resize", render);
    }
    new MutationObserver(pollProgress).observe(treePanel, {attributes: true, attributeFilter: ["hidden"]});
    document.addEventListener("visibilitychange", pollProgress);
    setInterval(() => { if (treeVisible()) updateFeedHealth(); }, 1000);
    pollProgress();
})();

