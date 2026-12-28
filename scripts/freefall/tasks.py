"""Short tasks on nine CUA-Gym-Hub mock apps, with one checker: the requested change happened and nothing else did.
Task: app, split, path, goal, set = [[collection, record title, field, value]], new = [[collection, {field: value}]], ok = names of other fields of the same record the app may change by itself.
Splits: train and dev on six apps (dev is never training data), exam on three apps never used for training."""

import re

TRAIN, EXAM = (
    "zendesk trello airtable quickbooks bamboohr calendar".split(),
    "asana hubspot greenhouse".split(),
)
PORT = dict(
    zendesk=8001,
    trello=8002,
    asana=8003,
    calendar=8004,
    airtable=8005,
    hubspot=8006,
    quickbooks=8007,
    bamboohr=8008,
    greenhouse=8009,
)
START = dict(
    zendesk="/views/3",
    trello="/board/board-1",
    asana="/projects/project-2",
    calendar="/",
    airtable="/",
    hubspot="/",
    quickbooks="/sales/invoices",
    bamboohr="/",
    greenhouse="/candidates",
)
# Bookkeeping an app does by itself: dates of the last change, logs, open tabs, notices.
NOISE = re.compile(
    r"^(ui|view|currentDate|sidebarOpen|activityFeed|activityLog|notifications|appState|stored_state|has_custom_state|sid|activeTableId|activeBaseId)\b|"
    r"(updated_?At|modified(Date|At)?|lastVisitedAt|lastActivity(At|Date)?|last_?updated)$",
    re.I,
)
IDS = (
    "commentId",
    "id",
    "taskId",
    "projectId",
    "userId",
    "sectionId",
)  # first match wins: a comment also has a taskId
T = []


def t(app, goal, set=(), new=(), ok="", path=None):
    T.append(
        dict(
            id=f"{app}-{sum(x['app'] == app for x in T) + 1}",
            app=app,
            split="train" if app in TRAIN else "exam",
            path=path or START[app],
            goal=goal,
            set=[list(s) for s in set],
            new=[list(n) for n in new],
            ok=ok,
        )
    )


G = {"Tier 2 Support": 2, "Billing": 3, "Engineering": 4}
for title, g in (
    ("Cannot login to dashboard after password reset", "Tier 2 Support"),
    ("Two-factor authentication setup failing", "Engineering"),
):
    t(
        "zendesk",
        f'Open the ticket "{title}" and move it to the {g} group.',
        [("tickets", title, "group_id", G[g])],
    )
t(
    "zendesk",
    'Set the priority of the ticket "Cannot access API documentation" to High.',
    [("tickets", "Cannot access API documentation", "priority", "high")],
)
t(
    "zendesk",
    'Set the priority of the ticket "Request for team training session" to Normal.',
    [("tickets", "Request for team training session", "priority", "normal")],
)
t(
    "zendesk",
    'Assign the ticket "Need to change organization admin" to Priya Patel.',
    [("tickets", "Need to change organization admin", "assignee_id", 5)],
    ok="group_id|status",
)
t(
    "zendesk",
    'Change the type of the ticket "Two-factor authentication setup failing" to Problem.',
    [("tickets", "Two-factor authentication setup failing", "type", "problem")],
)
t(
    "zendesk",
    'Assign the ticket "Cannot login to dashboard after password reset" to Marcus Johnson.',
    [("tickets", "Cannot login to dashboard after password reset", "assignee_id", 2)],
    ok="group_id",
)
for name, lst, lid in (
    ("Order new laptops", "Backlog", "list-1"),
    ("Fix the login page", "To Do", "list-2"),
    ("Write release notes", "In Progress", "list-3"),
):
    t(
        "trello",
        f'Add a card named "{name}" to the {lst} list.',
        new=[("cards", dict(title=name, listId=lid))],
    )
t(
    "trello",
    'Rename the card "Design System Draft" to "Design System v2".',
    [("cards", "Design System Draft", "title", "Design System v2")],
    ok="comments",
)
t(
    "trello",
    'Open the card "API Integration" and tick its complete checkbox. Leave the card in its list.',
    [("cards", "API Integration", "completed", True)],
    ok="comments",
)
t(
    "trello",
    'Archive the card "Database schema design".',
    [("cards", "Database schema design", "archived", True)],
    ok="comments",
)
t(
    "trello",
    "Star the board Marketing Campaign.",
    [("boards", "Marketing Campaign", "starred", True)],
    path="/",
)
for row, f, v in (
    ("Q1 Marketing Campaign", "Status", "Done"),
    ("Website Redesign", "Status", "Todo"),
    ("Database Migration", "Status", "In Progress"),
    ("Database Migration", "Name", "Database Upgrade"),
    ("Q1 Marketing Campaign", "Budget", 9000),
    ("Website Redesign", "Notes", "Waiting for the new logo."),
    ("Q1 Marketing Campaign", "Approved", True),
):
    t(
        "airtable",
        (
            f'Tick Approved for "{row}".'
            if v is True
            else f'In the row "{row}", change {f} to {v}'.rstrip(".") + "."
        ),
        [("records", row, f, v)],
    )
PAID = "paidAmount|paidDate"
for n in ("1001", "1002", "1003", "1004"):
    t(
        "quickbooks",
        f"Receive the payment for invoice {n}.",
        [("invoices", n, "status", "Paid"), ("invoices", n, "paidAmount", "@total")],
        ok=PAID,
    )
for n, m, d in (
    ("Rosa Keller", "rosa@example.org", None),
    ("Blue Lake Bakery", "hello@bluelake.example", None),
):
    t(
        "quickbooks",
        f'Add a new customer named "{n}" with the email {m}.',
        new=[("customers", dict(name=n, email=m))],
        path="/sales/customers",
    )
t(
    "quickbooks",
    'Add a service named "Garden check" with the price 60.',
    new=[("products", dict(name="Garden check", price=60, type="Service"))],
    path="/sales/products",
)
for kind, pid, a, b, note in (
    ("Vacation", 1, "2027-01-11", "2027-01-12", "Family visit"),
    ("Sick", 2, "2027-02-03", "2027-02-03", "Dentist"),
    ("Personal", 5, "2027-03-05", "2027-03-05", "Moving house"),
    ("Vacation", 1, "2027-04-19", "2027-04-23", "Spring trip"),
):
    t(
        "bamboohr",
        f'Request {kind} time off from {a} to {b} with the note "{note}".',
        new=[
            (
                "timeOffRequests",
                dict(
                    policyId=pid,
                    startDate=a,
                    endDate=b,
                    note=note,
                    employeeId="@me",
                    status="pending",
                ),
            )
        ],
    )
for who, rid in (("David Park", None), ("Michael Adams", None)):
    t(
        "bamboohr",
        f"Approve the pending vacation request from {who}.",
        [("timeOffRequests", who, "status", "approved")],
        ok="reviewedAt|reviewedBy",
        path="/time-off",
    )
t(
    "bamboohr",
    'Put the job opening "Software Engineer" on hold.',
    [("jobOpenings", "Software Engineer", "status", "On Hold")],
    path="/hiring",
)
for n in ("Dentist", "Call with Marco", "Gym"):
    t(
        "calendar",
        f'Create an event named "{n}". Keep the suggested date and time.',
        new=[("events", dict(title=n, allDay=False, start="@today", end="@today"))],
    )
t(
    "calendar",
    'Create an all-day event named "Company holiday" today.',
    new=[("events", dict(title="Company holiday", allDay=True, start="@today", end="@today"))],
)
t(
    "calendar",
    'Create an event named "Project review" with the location "Room 4".',
    new=[("events", dict(title="Project review", location="Room 4", start="@today", end="@today"))],
)
t(
    "calendar",
    'Rename the event "Team Standup" to "Daily Standup".',
    [("events", "Team Standup", "title", "Daily Standup")],
    ok="recurring|reminders",
)
t("calendar", "Hide the Family calendar.", [("calendars", "Family", "visible", False)])
DONE = "completedDate"
t(
    "asana",
    'Mark the task "Conduct user testing" as complete.',
    [("tasks", "Conduct user testing", "completed", True)],
    ok=DONE,
)
t(
    "asana",
    'Mark the task "Design mobile navigation" as complete.',
    [("tasks", "Design mobile navigation", "completed", True)],
    ok=DONE,
)
t(
    "asana",
    'Rename the task "Conduct user testing" to "Run user tests".',
    [("tasks", "Conduct user testing", "name", "Run user tests")],
)
t(
    "asana",
    'Assign the task "Conduct user testing" to David Kim.',
    [("tasks", "Conduct user testing", "assigneeId", "@users:David Kim")],
    ok="followers",
)
t(
    "asana",
    'Add the comment "Ready for review" to the task "Design mobile navigation".',
    new=[("comments", dict(content="Ready for review", taskId="@tasks:Design mobile navigation"))],
)
t(
    "asana",
    'Change the priority of the task "Conduct user testing" to High.',
    [("tasks", "Conduct user testing", "customFieldValues", {"field-1": "High"})],
)
for n, p in (("Call the new supplier", "high"), ("Send the price list", "medium")):
    t(
        "hubspot",
        f'Create a task named "{n}" with {p} priority.',
        new=[("tasks", dict(title=n, priority=p))],
    )
t(
    "hubspot",
    "Create a contact: Tomas Lindqvist, email tomas@example.org.",
    new=[("contacts", dict(firstName="Tomas", lastName="Lindqvist", email="tomas@example.org"))],
)
t(
    "hubspot",
    'Create a company named "Northwind Cycles" with the domain northwind.example.',
    new=[("companies", dict(name="Northwind Cycles", domain="northwind.example"))],
)
t(
    "hubspot",
    'Create a ticket with the subject "Printer offline".',
    new=[("tickets", dict(subject="Printer offline"))],
)
t(
    "hubspot",
    'Mark the task "Follow up with Alice on enterprise proposal" as completed.',
    [("tasks", "Follow up with Alice on enterprise proposal", "status", "completed")],
    ok="completedDate",
)
for a, b, m in (
    ("Ingrid", "Solberg", "ingrid@example.org"),
    ("Omar", "Haddad", "omar@example.org"),
):
    t(
        "greenhouse",
        f"Add a candidate: {a} {b}, email {m}. No job is needed.",
        new=[("candidates", dict(firstName=a, lastName=b, email=m))],
    )
t(
    "greenhouse",
    "Add a candidate: Lena Fischer, email lena@example.org, source Referral. No job is needed.",
    new=[
        (
            "candidates",
            dict(firstName="Lena", lastName="Fischer", email="lena@example.org", source="referral"),
        )
    ],
)
t(
    "greenhouse",
    'Add the note "Call back on Monday" to the candidate Amy Sato.',
    new=[("notes", dict(body="Call back on Monday", candidateId="@candidates:Amy Sato"))],
)
t(
    "greenhouse",
    "Move Hannah Kim to the next stage.",
    [("applications", "Hannah Kim", "currentStageId", "@next")],
    ok="daysInCurrentStage|actionRequired",
)
t(
    "greenhouse",
    "Reject the application of Sophie Martin.",
    [("applications", "Sophie Martin", "status", "rejected")],
    ok="rejectedAt|rejectionReason|rejectionReasonId|actionRequired",
)

# --- 53 more tasks on the training apps (pilot). Two or three per app are "dev": never training data, used to compare models.
AG = {"Marcus Johnson": 2, "Emily Rodriguez": 3, "David Kim": 4, "Priya Patel": 5, "Sarah Chen": 1}


def z(title, what, v):
    f, val, text = {
        "group": ("group_id", G.get(v), f'Move the ticket "{title}" to the {v} group.'),
        "prio": ("priority", v.lower(), f'Change the priority of the ticket "{title}" to {v}.'),
        "who": ("assignee_id", AG.get(v), f'Give the ticket "{title}" to {v}.'),
        "type": ("type", v.lower(), f'Set the type of the ticket "{title}" to {v}.'),
    }[what]
    t("zendesk", text, [("tickets", title, f, val)], ok="group_id|status" if what == "who" else "")


TK = [
    "App crashes when uploading files > 10MB",
    "Feature request: Dark mode support",
    "Subscription upgrade not reflected",
    "Mobile app performance issues on Android",
    "Billing discrepancy on January invoice",
]
for a in (
    (TK[0], "prio", "Normal"),
    (TK[0], "group", "Engineering"),
    (TK[1], "who", "Sarah Chen"),
    (TK[1], "prio", "Low"),
    (TK[2], "prio", "Urgent"),
    (TK[2], "group", "Engineering"),
    (TK[3], "who", "Marcus Johnson"),
    (TK[3], "group", "Billing"),
    (TK[4], "prio", "High"),
    (TK[4], "who", "Emily Rodriguez"),
):
    z(*a)
for name, lst, lid, path in (
    ("Book the meeting room", "Done", "list-4", None),
    ("Update the price list", "To Do", "list-2", None),
    ("Check the backups", "Backlog", "list-1", None),
    ("Plan the summer sale", "Ideas", "@lists:Ideas", "/board/board-2"),
):
    t(
        "trello",
        f'Add a new card "{name}" to the list {lst}.',
        new=[("cards", dict(title=name, listId=lid))],
        path=path,
    )
for old, neu in (
    ("Set up CI/CD pipeline", "Set up the build server"),
    ("Research Competitors", "Compare three competitors"),
    ("API Integration", "Connect the payment API"),
):
    t(
        "trello",
        f'Change the title of the card "{old}" to "{neu}".',
        [("cards", old, "title", neu)],
        ok="comments",
    )
t(
    "trello",
    'Open the card "Set up CI/CD pipeline" and tick its complete checkbox. Leave the card in its list.',
    [("cards", "Set up CI/CD pipeline", "completed", True)],
    ok="comments",
)
t(
    "trello",
    'Add a new card "Buy a birthday present" to the list This Week.',
    new=[("cards", dict(title="Buy a birthday present", listId="@lists:This Week"))],
    path="/board/board-3",
)
t(
    "trello",
    'Rename the card "Social media campaign" to "Spring campaign".',
    [("cards", "Social media campaign", "title", "Spring campaign")],
    ok="comments",
    path="/board/board-2",
)
for row, f, v in (
    ("Website Redesign", "Status", "Done"),
    ("Q1 Marketing Campaign", "Status", "In Progress"),
    ("Database Migration", "Status", "Todo"),
    ("Website Redesign", "Name", "New Website"),
    ("Q1 Marketing Campaign", "Name", "Q2 Marketing Campaign"),
    ("Website Redesign", "Budget", 6500),
    ("Database Migration", "Budget", 3000),
    ("Q1 Marketing Campaign", "Budget", 15000),
):
    t("airtable", f'Set {f} to {v} for the row "{row}".', [("records", row, f, v)])
for n, m in (
    ("Marta Ricci", "marta@ricci.example"),
    ("Hill Street Garage", "info@hillstreet.example"),
    ("Jonas Weber", "jonas@weber.example"),
    ("Green Door Cafe", "orders@greendoor.example"),
):
    t(
        "quickbooks",
        f"Create the customer {n}, email {m}.",
        new=[("customers", dict(name=n, email=m))],
        path="/sales/customers",
    )
for n, p in (
    ("Window cleaning", 45),
    ("Tax advice", 120),
    ("Website update", 80),
    ("Van rental", 95),
):
    t(
        "quickbooks",
        f'Create a service called "{n}" that costs {p}.',
        new=[("products", dict(name=n, price=p, type="Service"))],
        path="/sales/products",
    )
for kind, pid, a, b, note in (
    ("Vacation", 1, "2027-05-10", "2027-05-14", "Trip to Lisbon"),
    ("Sick", 2, "2027-01-20", "2027-01-21", "Flu"),
    ("Personal", 5, "2027-02-15", "2027-02-15", "School meeting"),
    ("Vacation", 1, "2027-06-07", "2027-06-08", "Long weekend"),
    ("Bereavement", 3, "2027-01-25", "2027-01-27", "Funeral"),
    ("Vacation", 1, "2027-08-02", "2027-08-13", "Summer holiday"),
    ("Personal", 5, "2027-04-01", "2027-04-02", "House repairs"),
    ("Sick", 2, "2027-03-15", "2027-03-15", "Eye test"),
):
    t(
        "bamboohr",
        f'Ask for {kind} time off, first day {a}, last day {b}. Note: "{note}".',
        new=[
            (
                "timeOffRequests",
                dict(
                    policyId=pid,
                    startDate=a,
                    endDate=b,
                    note=note,
                    employeeId="@me",
                    status="pending",
                ),
            )
        ],
    )
for n, loc in (
    ("Budget meeting", "Room 2"),
    ("Lunch with Anna", "Cafe Roma"),
    ("Interview", "Office 12"),
    ("Yoga class", "City gym"),
):
    t(
        "calendar",
        f'Create one event "{n}" at the location "{loc}". Keep the suggested date and time. Create it only once: a full day hides new events behind "more".',
        new=[("events", dict(title=n, location=loc, allDay=False, start="@today", end="@today"))],
    )
for n in ("Car service", "Moving day"):
    t(
        "calendar",
        f'Create one all-day event "{n}" for today. Create it only once: a full day hides new events behind "more".',
        new=[("events", dict(title=n, allDay=True, start="@today", end="@today"))],
    )
for c in ("Personal", "Work", "Holidays"):
    t("calendar", f"Hide the {c} calendar.", [("calendars", c, "visible", False)])
DEV = "zendesk-9 zendesk-12 zendesk-16 trello-9 trello-13 trello-15 airtable-9 airtable-12 airtable-14 quickbooks-9 quickbooks-11 quickbooks-14 bamboohr-9 bamboohr-12 bamboohr-15 calendar-9 calendar-13 calendar-15".split()
for x in T:
    if x["id"] in DEV:
        x["split"] = "dev"


def flat(o, p=()):
    """Every leaf by path. Records in lists are keyed by their id; a list of plain values is one leaf."""
    if isinstance(o, dict) and o:
        return {k2: v2 for k, v in o.items() for k2, v2 in flat(v, p + (str(k),)).items()}
    if isinstance(o, list) and any(isinstance(v, dict) for v in o):
        out = {}
        seen = set()
        for i, v in enumerate(o):
            key = str(next((v[x] for x in IDS if isinstance(v, dict) and v.get(x) is not None), i))
            if key in seen:
                key += f"~{i}"  # two records with one id must not hide each other
            seen.add(key)
            out.update(flat(v, p + (key,)))
        return out
    return {p: tuple(map(str, o)) if isinstance(o, list) else o}


def table(s):
    return next(
        x
        for x in (s["tables"] if isinstance(s["tables"], list) else s["tables"].values())
        if x["name"] == "Tasks"
    )


def rows(s, c):
    if c == "records":  # Airtable: name the fields
        tb = table(s)
        names = {f["id"]: f["name"] for f in tb["fields"]}
        return {r["id"]: {names[k]: v for k, v in r["fields"].items()} for r in tb["records"]}
    v = s.get(c) or {}
    return (
        v
        if isinstance(v, dict)
        else {str(next(x[i] for i in IDS if x.get(i) is not None)): x for x in v}
    )


def label(s, c, r):
    if c == "timeOffRequests":
        e = rows(s, "employees").get(str(r["employeeId"]), {})
        return f"{e.get('firstName')} {e.get('lastName')}"
    if c == "applications":
        return rows(s, "candidates").get(str(r["candidateId"]), {}).get("name")
    if c == "users":
        return r.get("name")  # their title is a job title
    return next(
        (r[k] for k in ("title", "subject", "name", "Name", "number") if r.get(k) is not None), None
    )


def target(s, c, name):
    m = [
        i
        for i, r in rows(s, c).items()
        if label(s, c, r) == name and not (c == "timeOffRequests" and r["status"] != "pending")
    ]
    return m[0] if len(m) == 1 else None


def same(a, b):
    if isinstance(b, bool) or isinstance(a, bool):
        return a is b
    return (
        a == b
        or str(a).strip() == str(b).strip()
        or (
            isinstance(b, (int, float))
            and str(a).replace("$", "").replace(",", "") in (str(b), f"{b}.0", f"{b}.00")
        )
    )


def want(s, c, i, f, v):
    """Resolve @names against the state before the task."""
    if not (isinstance(v, str) and v.startswith("@")):
        return v
    if v == "@me":
        return s["currentUser"]["employeeId"]
    if v == "@total":
        return rows(s, c)[i]["total"]
    if v == "@next":
        r = rows(s, c)[i]
        st = sorted(
            (x for x in rows(s, "jobStages").values() if x["jobId"] == r["jobId"]),
            key=lambda x: x.get("orderIndex", x.get("order", 0)),
        )
        ids = [x["id"] for x in st]
        return ids[ids.index(r[f]) + 1]
    if v.startswith("@today"):
        return v
    col, name = v[1:].split(":", 1)
    return target(s, col, name)


def fits(s, a, v):
    return str(a)[:10] == str(s["currentDate"])[:10] if v == "@today" else same(a, v)


def check(task, before, after):
    """(reward, reason). 1 only if every requested change is there and nothing else changed. None = the run cannot be judged."""
    if not before or not after:
        return None, "no saved state"
    a, b = flat(before), flat(after)
    used, fresh, near = set(), set(), {}
    for c, name, f, v in task["set"]:
        i = target(before, c, name)
        if i is None:
            return None, f"bad task: {name!r} missing or not unique in {c}"
        v = want(before, c, i, f, v)
        x, y = rows(before, c)[i].get(f), rows(after, c).get(i, {}).get(f)
        if v is None:
            return None, f"bad task: value of {f} not found"
        if same(x, v):
            return None, f"bad task: {f} of {name!r} already is {v!r}"
        if not same(y, v):
            return 0, f"{f} of {name!r} is {y!r}, wanted {v!r}"
        used.add((c, i, f))
        near[i] = c
    for c, w in task["new"]:
        n = [i for i in rows(after, c) if i not in rows(before, c)]
        if len(n) != 1:
            return 0, f"{len(n)} new records in {c}, wanted 1"
        r = rows(after, c)[n[0]]
        for k, v in w.items():
            v = want(before, c, None, k, v)
            if v is None:
                return None, f"bad task: value of {k} not found"
            if not fits(before, r.get(k), v):
                return 0, f"new {c}: {k} is {r.get(k)!r}, wanted {v!r}"
        fresh.add((c, n[0]))
        near[n[0]] = c
    ids = set(near)
    names = (
        {f["id"]: f["name"] for f in table(before)["fields"]} if task["app"] == "airtable" else {}
    )
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, "-"), b.get(k, "-")
        if x == y or NOISE.search(".".join(k)):
            continue
        c, i, f = (
            ("records", k[3], names.get(k[5]) if len(k) > 5 else None)
            if names and len(k) > 3 and k[2] == "records"
            else (k[0], k[1] if len(k) > 1 else None, k[2] if len(k) > 2 else None)
        )
        if (
            (c, i) in fresh
            or (c, i, f) in used
            or (near.get(i) == c and f and task["ok"] and re.fullmatch(task["ok"], f))
        ):
            continue
        # Lists of ids on other records (cards of a list): only our record may enter or leave, the rest keeps its order.
        lx, ly = (tuple(v) if isinstance(v, tuple) else () for v in (x, y))
        if f in ("cardIds", "archivedCardIds") and [z for z in lx if z not in ids] == [
            z for z in ly if z not in ids
        ]:
            continue
        return 0, f"unexpected change: {'.'.join(k)}: {str(x)[:40]!r} -> {str(y)[:40]!r}"
    return 1, "ok"
