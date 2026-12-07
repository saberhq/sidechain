---
title: "Human in the loop OR human in the way!?"
title_accent: ["OR", "!?"]
date: 2026-12-07
draft: false
description: "Working with AI agents can leave you reading reports and approving steps all day, as if you worked for them! Everyone is trying to build the ultimate human-in-the-loop workflow for their use case, and it's important not to end up with a human-in-the-way situation! I set up a few harness engineering principles while running a research project with hundreds of Claude Code sessions, each with the problem it solves and what failed first, digesting everything that helped me into a concise working kit. This post is the long version I wrote for your rainy-day Sunday read, and you could also point your agent to the kit so it would set this up for your own project in a matter of minutes ;) Cheers, enjoy."
short: "human in the way"
pinned: true
image: cover.jpg
caption: "December 31, 2025"
image_alt: "A nearly full moon in a blue evening sky, between an apartment building and bare branches"
images: [social.jpg]
---

*The core of the setup in this post is also packaged as a kit that your own agent can set up in your project: [`human-in-the-way`](https://github.com/saberhq/human-in-the-way).*

You open your laptop in the morning and four Claude sessions have something for you. One finished overnight and left a long report. One stopped at a question two hours ago and has been waiting since. Two more want a yes before they continue. So you start reading, and before you can answer the first one you have to remember what that session was working on. The reply does not help, because it is five hundred words about which files changed. You scroll up through the conversation, find the thread, type your answer and move to the next tab.

By the evening you have read a small book and approved a long list of steps. It felt like a productive day, and by the number of commits it was. But the sessions set the pace of that day, and you spent it reading, remembering and saying yes. Somewhere along the way you picked up one more boss! 👀

I had many days like that while building [Sidechain](/), my entry to the Virtual Cell Challenge, which I ran as a one-person team with Claude Code. It finished 44th of 807 teams, and I believe part of that result comes from the way of working this post describes. I built that way of working from the ground up while the challenge ran, one piece at a time, and each piece made my days more productive and my work with the agents more of a collaboration.

This post is about what I changed so that the sessions report to me and not the other way round. It comes as eight things I set up. Each one opens with the problem it solves, which you have probably met yourself, and each one says what failed first. I assume you already use Claude Code or another AI coding agent and keep an instruction file like `CLAUDE.md`, so I skip the basics. How I set up mine is the first of the eight, though.

You do not have to rebuild any of this from my description. Its core is packaged as a kit, a public repository that your own agent reads and sets up in your project, asking for your choice at each step, one question at a time. The kit is open source, and the post ends with [how you can help build it](#contribute-to-the-kit). The words that come back all through the post, such as hook, ledger and hand-off, are collected in a [glossary](#glossary) at the end.

## Why it feels like a second job

In a post from the first weeks of the project I [wrote](/posts/what-sidechain-is/) that the technical term for my role is human-in-the-loop, and that some days it feels closer to human-in-the-way. It felt that way because I was never on one task. A project like this is research, code, write-ups and logistics at the same time, with a session or two on each, and every one of them needed something from me. The work itself was fine. What was broken was the way the work reached me, and it was broken in five places.

**You are the project's memory.** A new session remembers nothing from the one before it, so the thread of each piece of work lives in your head. With ten threads, your head is the first thing to fail. Mine did. As I put it to Claude one day, "I am working on multiple research angles all at once and I honestly forget what we were trying to do in one particular session". My answer was to move that memory into files that a new session reads before it does anything ([section 1](#1-a-rules-file-that-routes), [section 2](#2-tasks-hand-offs-and-ideas-as-files), [section 3](#3-two-repositories-one-folder)).

**Nothing reports up.** A session writes its results into files and its reasoning into the conversation, and then it stops. Nothing tells you that it is done, or stuck, or waiting for you. You find out by opening each session and asking. Now every session closes its reply with three lines of status, and one dashboard collects them and renders them beautifully for my review ([section 4](#4-a-brief-at-the-start-three-lines-at-the-end), [section 7](#7-one-dashboard-for-everything-that-needs-me)).

**A reply is a record of the work.** It lists what changed. What you need when you come back to a thread is where it stands, what was found, and what you have to decide. Every reply now has one fixed shape that opens with exactly that ([section 5](#5-one-shape-for-every-reply)).

**The default is to ask.** A careful session stops before each step that looks like a decision. Every stop costs you a switch of attention, and the session stands still until you answer. A short written list now says what waits for my go, and everything else proceeds ([section 6](#6-a-short-list-of-what-waits-for-my-go)).

**Everything is read again and again.** By you, and by the model too. Claude keeps nothing in mind between two of your messages. Each time you send one, the whole conversation goes to the model again: your instruction files, every file the session has opened, every reply so far. So a one-line question in a session that has read fifty files is paid for as fifty files and one line, and a long `CLAUDE.md` is paid for on every turn of every session. Claude softens this with a cache, which keeps a recent conversation ready so that sending it again is cheap, but the cache expires. I cycle between sessions all day, and when I came back to one after more than an hour, its cache was cold and my next message paid for the whole conversation at the full rate. A reading budget, small sessions and a warm cache are what I set against that ([section 8](#8-a-budget-for-reading-and-tokens)).

## 1. A rules file that routes

You already have a `CLAUDE.md`, and it probably began like mine: what the project is, where things live, how to commit. Then every time a session got something wrong, a line was added. A couple of months later the file is long, parts of it describe a project that no longer exists, and every session still reads all of it before it does anything.

Mine had grown to 262 lines when I asked Claude to audit it for what it is: the first thing every session reads. The audit found three kinds of problem. Some rules were stale: three of them still described the previous year's pipeline. Some were missing: the two instructions I repeated most often in chat, how to write for me and how to shape a reply, were not in the file at all. And one was wrong: a line said that nothing else loads at the start of a session, which had stopped being true.

Four changes came out of that audit. They are how I set the file up today, and I would make all four on day one now.

**The file routes.** It holds what every session needs, and it ends with a table for everything else. Four of its rows, shortened:

| when the ask is … | read first | then |
|---|---|---|
| code: a module, a test | this file and the module you are in | nothing more |
| "what should I work on?" | the list of open tasks, its top section (about 600 tokens) | that task's own file |
| "what did we already try?" | the results file, the first screen only (about 50,000 tokens whole) | the index of ideas |
| a term you do not know | the glossary, searched and not read | nothing more |

Mine has 30 rows across two files. A session that fixes a figure never loads the submission rules, and a session that prepares a submission cannot miss them. A row also says how much to read. That is what I mean by a reading budget: the file tells a session the smallest set of pages that answers its question.

The budget is about tokens as much as about attention. Whatever a session reads stays in its conversation and is sent again with every later request, so a 50,000-token file opened "just in case" is paid for on every turn until the session ends. With one session you may never notice. With many, every session that opens that file pays for it separately, turn after turn. One row in the routing table keeps all of them from reading it whole.

**It says who is reading.** One paragraph tells Claude my field, what I know well and what needs explaining. A term I have not met gets one plain clause on what it is before it is used again.

**A rule carries its reason.** "Stage files by explicit path" is easy to skip. Next to it, my rules say why: other sessions' unfinished work is always in the same folder, and one `git add -A` once swept another session's unfinished work into a commit. A ruling of mine also carries my name and its date.

**Folders carry their own rules.** A `CLAUDE.md` inside a subfolder loads only when a session reads a file there. The challenge's data format lives in one of those, and only the sessions that open that folder pay for it.

One piece of advice I did not take is a line limit. The audit recommended cutting the file to about 120 lines, and I chose complete over short: trim what is stale, never what a session needs. The rules now sit in two files, a public and a private one, and run to 383 lines together. The usual advice is a short file, and mine is not short, so the routing table has to keep everything else out. [Section 8](#8-a-budget-for-reading-and-tokens) has the number for what loads at the start of a session.

## 2. Tasks, hand-offs and ideas as files

A session forgets everything when it ends. If the thread of a piece of work lives in a conversation, then tomorrow it lives only in your head, and you will explain it again to the next session. With one thread that is fine. With ten, you lose track of what each one was for, and then of which ideas you have already tried.

So everything worth keeping lands in a file. Three kinds of file do most of the work, and a few standing files sit beside them.

**A task is a file with a permanent id.** Mine are named `T12.md`, `T13.md` and so on, and every one has the same parts:

```
T12 · <title>       status · priority · the day it was opened
<two to four lines: what, and where>
## In plain words   what the task asks and why it matters, in two short paragraphs
## Goal             what done looks like
## Context          why now and what was tried, each line pointing at a file
## Where            the files and folders that hold the work
## Next step        the one thing a session picking this up does first
## Log              one dated line per session that moved it
```

When I type "pick up T12" in a new session, a hook records that this session now owns the task and tells it what to read: the opening lines, the plain-words paragraphs, the next step and the last five log lines. A hook is a small script that Claude Code runs at a fixed moment, here each time I send a prompt. Claude Code provides the moments and the scripts are our own: Claude and I wrote this one and the two in [section 4](#4-a-brief-at-the-start-three-lines-at-the-end), and the kit at the end comes with its own versions. So I explain nothing to a new session. The two paragraphs in plain words come back twice: every reply opens with them ([section 5](#5-one-shape-for-every-reply)), and the dashboard shows them on each task's card ([section 7](#7-one-dashboard-for-everything-that-needs-me)).

**A hand-off is one page for the next session.** There are two reasons to need one. A session cannot run forever: its context window fills up, and well before that every request in it gets expensive ([section 8](#8-a-budget-for-reading-and-tokens)). And I step away too. Before a long weekend I ask each open session to write its hand-off, and when I am back a fresh session picks the thread up from that page. The page holds the thread in plain words, where to start, the current state, the decisions I have already made and the next steps. It points at files and copies nothing from them. Once the next session has taken it up, the page is frozen.

**An idea is one file for its whole life.** An idea is anything we might try: a method, an experiment, a change of design. Its file states a claim concrete enough to disagree with, how we would test it and what result would kill it. Then it collects a dated entry for every result, and a line on when a killed idea deserves another try. Its status comes from a fixed list of seven words. For my Sidechain project, I have 80+ ideas on file today, each with its own status, and I can open any of them and read what we tried and why we kept it or dropped it.

The idea file was the key file for me because Sidechain was research, and most of my days went into testing one idea after another. Your project may turn around something else: a client, a feature, an experiment, a dataset. Whatever it is, it deserves the same treatment: one file per thing for its whole life, with a dated entry each time something is learned about it.

**A few standing files hold what no single task owns.** They sit at the root of the repository, and each one is the standing answer to a question that the sessions, or I, kept asking.

| File | What it holds | The question it answers |
|---|---|---|
| `ARCHITECTURE.md` | the design: the parts, how they fit, and the order they are built in | "how is this built, and why this way?" |
| `GLOSSARY.md` | every term the project leans on, in plain words, with a worked example | "what does this word mean here?" |
| `RESULTS.md` | every result, with where and how it was measured | "what did we already try, and how did it do?" |
| `CHANGELOG.md` | one dated entry per finished thing, newest first | "what changed last week?" |
| a folder of decisions | one short file per decision that would be costly to reopen: the options, the choice, the reason | "why did we do it this way?" |

If you make your own, do not create them all on day one. Add one when the same question keeps coming back, give it one job, and say in its first lines what belongs in it and what does not. Then give it a row in the routing table of section 1, so that a session knows when to open it and how much of it to read. My glossary is over 1,100 lines, and the routing table tells a session to search it, never to read it whole.

Three wrong turns came before this. First, all the tasks lived in one shared to-do file. A task there was only a headline, so nothing could point at it, and I asked Claude whether we should move everything into Notion. We stayed with plain files and gave every task a permanent id. Second, a file that several sessions write to turned out to be fragile: one of ours was emptied by a session, and two days later another session's edits were wiped. That is why every task now has a file of its own. Third, I gave an id to every small step, and one story ended up spread over several ids. An id now names a broad topic, one that I still recognise a month later.

## 3. Two repositories, one folder

Everything in section 2 is a plain file, and the place for plain files is git. With agents this matters more than it does when you work alone. Several sessions edit the same project on the same day, and git is the record of what each of them changed. Every commit has an id, so a task's log can point at the exact commit that holds a change, and our commit messages name the task and the session behind it. A session that needs to know when a line changed, or why, searches the history and does not ask me. So the first step is that everything is tracked, the notes as much as the code.

Then comes the question of what to share. Say you want your code to be public, for a paper, for a competition that asks for it, or because you like to build in public. A project run with agents also produces a second pile that you do not want out yet: plans, half-formed ideas, results nobody has checked, and the reasoning behind every decision. That pile grows fast, because every session writes its reasoning down.

The easy answer is to keep those notes in the project folder and hide them from git with an ignore file. I did that at first, and it has two cracks. The files you edit most have no history and no backup, which gives up what git was for. And your strategy is one careless `git add` away from being public.

So we split the project in two, before the challenge opened.

- The **public** repository holds the what: the code, the tests, the configs and the website.
- The **private** repository holds the why: the plans, the tasks, the ideas and the reasoning behind each decision. It is checked out as a folder inside the public one, and the public one ignores it.

It is still one working folder, so a session sees both sides and works across them, and each side has its own history.

The boundary is one sentence in the rules file: the what is public, the why is private, and when unsure, private. Moving a file to the public side later is one commit, and taking it back would mean rewriting history.

A sentence does not hold a boundary alone, so four things hold it:

1. A git hook, a script that git runs before each commit, refuses any public commit that includes the private folder.
2. A second one reads every public commit message and refuses a message that names a private file, an idea or a result.
3. A session always says which repository a file is in, by its path from the public root.
4. Nothing is pushed without my go, and before a public push the added text is read once more.

The same sentence covers words as well as files. Commit messages and code comments are public text too, so on the public side they say what the code does, and the reason lives in a private note beside it.

If you publish nothing, one private repository is enough and you can skip this piece.

## 4. A brief at the start, three lines at the end

Try this: without opening a single tab, say which of your sessions is waiting for you right now. I could not. Every session wrote its results into files, as I had asked, and none of them told me it was done. So I went from session to session typing "status?", or I scrolled back through a conversation and opened the files it had written, to work out what had changed.

I asked Claude how I could coordinate the sessions without reading every log. Its audit of our setup found that nothing routed decisions to me and nothing wrote status up on its own, so I read logs to find out.

I had also asked whether a tracing platform would help, a service such as LangSmith or Langfuse that records every step an agent takes. Claude argued against it. A trace answers "what happened?", and Claude Code already stores each conversation on my Mac. What I was missing was "what is waiting for me to decide?".

What we built the next day is much smaller, and it has two ends.

**At the end of a reply, three lines.** A session that finishes a piece of work closes its reply with them:

```
STATUS · <its name> · T12 · waiting · expect_by 15:30
→ <the file where the result landed>
ASK: decision — rerun on the full dataset tonight, or wait for the review? rec: tonight
```

The first line says which session is speaking, which task it works on, its state, and when it expects that state to change. The second points at the file where the result landed, so I read the result and not the conversation. The third is for me, and it comes in three kinds: a decision, a review, or an fyi, a note that needs no reply. A decision or a review carries the session's own recommendation.

Each time a session finishes a reply, a hook copies these lines into the ledger. It is the second of our own hooks, after the one in section 2 that answers "pick up T12".

The ledger is our name for the project's running record of who is working on what and what waits for me. It is a few plain text files: one for the status lines, one for the questions, and one for which session holds which task and which helpers it started. A report adds a line at the end of one of them and no earlier line is changed, so the history stays. One program writes these files. A session asks it what is open on its task, and the dashboard in [section 7](#7-one-dashboard-for-everything-that-needs-me) reads the same records. Each question gets a number, say A12, and it stays on record after its session has ended, together with my answer.

A question arrives with a proposal. Of the 637 decisions and reviews that sessions put to me, 635 came with a recommendation.

**At the start of a session, a brief.** A third hook hands every new session a short text before its first turn: its own name and id, the three lines and how to write them, and the questions that already wait for me, so that it does not ask them again. We added it on the first day, for a simple reason. The instructions for the three lines sat in a file, and the sessions that were already running had never opened it, so they kept reporting to me in chat and the ledger showed them as silent. A rule that every session must follow has to be put in front of every session.

Two things went wrong on the way, and each ended in a fix that no agent has to remember. The hook filed things that were not reports, such as an example Claude wrote out while explaining the format to me, so a session can now only report about itself, and lines shown as an example are never filed. And helper agents, which Claude Code calls subagents, did not write the three lines when my rule told them to, so we stopped asking: Claude Code already writes a file for every helper it starts, and the dashboard reads those.

**A nightly job sweeps the ledger.** The third thing that went wrong is the one I would plan for from the start. I usually answer a question in the session's own chat, and that session closes it. When the session ended first, the question stayed open, and one day 49 of my 54 open questions were ones I had already answered. A list like that stops being worth reading. So a small script now runs on my Mac every night, started by the system's own scheduler, with no session open. It closes the questions whose answer is on record, and it lists the files that the day's work left out of date, such as a task file that still describes the project as it stood yesterday. Whatever your agents write to during the day needs something like it, because no session lives long enough to tidy up after the others.

You do not have to write these guards yourself. The kit at the end comes with the three lines, the brief and the two rules above. It has no nightly job: its dashboard marks a question whose session has ended, and you close it there with one button.

## 5. One shape for every reply

Most of a day with Claude is spent reading its replies, so the shape of a reply decides how much of that day is yours. I move between many threads, and when I come back to one, I need three things in this order: a reminder of what we were doing there, what was found, and what is needed from me.

Claude's default report at the end of a piece of work is a fair record: what it changed, file by file, with numbers. It does not answer the question you have when you come back to a thread after two days, which is what you were doing there in the first place.

I got this wrong twice. First I asked for shorter replies, and a short reply turned out vague. Then we settled on three headings: what changed, what I need from you, next steps. That helped, because I could glance at each part of a reply much quicker. But "What changed" came first and hung every finding on a file name, so I still had to read back through the conversation before I could answer a question.

I asked Claude to audit how our own setup told it to reply to me. It counted ten days of its end-of-work replies. The typical one ran past 500 words. Only 30 of 252 opened with a short recap of what the thread was about, although I had asked for one. The instructions for replying sat in six places, and two of them no longer said what I wanted.

So the shape is now written once, in the rules file. In short, the section reads:

```
## Replying to me
A reply that opens or ends a piece of work has five parts, in this order.
1. Where we are. One or two short paragraphs in plain words: what the task
   asks, why it matters, what the last step found. Take them from the task
   file's "In plain words" and keep mostly the same words each time.
2. What this step found. What works, what does not, what we could not tell.
   One number per sentence, saying what it is and where it was measured.
3. What I need from you, or "Nothing". Each option says what it costs and
   what it gets.
4. Next steps. One line each.
5. Files. Last, one line per file.
Length follows the reader, with no cap. One report per piece of work.
The three status lines close the reply, after the files.
```

The recap comes first, and it keeps the same words each time, so I recognise a thread at a glance.

The two lines on length and on reports each came from a failure. I turned down a word cap because, as I told Claude, a cap "sometimes results in very incomplete or too vague wordings". So length follows the reader: when I have just asked for a repeat or a definition, the next reply explains more, and when I am briefed it says less. And one night a session sent me about ten separate reports, one each time a helper came back. A helper's return is now input for the session, and not a reason to write to me.

One adjustment came later. Five full parts on every reply were still too much to read for someone working across many tasks. A reply in the middle of a piece of work is short now, with one sentence of recap, and the full five parts are kept for the first and the last reply.

The shape lives in the rules file, so every session gets it without being told. Copy the block above into yours and change the parts to what you need to see first.

## 6. A short list of what waits for my go

How much should a session do without asking you? There are two ways to get the answer wrong, and I have tried both.

Keep a session on a short leash, and it stops before every step that looks like a decision. Nothing goes wrong. But each "yes, go ahead" you type was a session standing still until you came back, and one more switch of attention for you. With several sessions open, the stops add up to a day of approving things.

Give it a free hand, and the work moves while you are in another session, which is the reason to run several of them at all. The price is paid in the few actions that cannot be taken back: a push, a bill for compute, a text published under your name. I learned that from a request to commit that a session read as a standing permission to push.

So I told Claude that I prefer sessions to be proactive and to carry on with the work instead of waiting for my yes, and I wrote down the short list of things that still wait for my go. What they have in common is that none of them can be taken back for free: each one costs money, leaves my machine or carries my name. Work that stays on my machine and under git can be undone, so it proceeds. And one go covers one action.

For Sidechain, while the challenge ran, the list had four items:

- paid compute, which for me meant a rented GPU machine
- a submission to the leaderboard
- a push to GitHub
- anything published under my name

A few more things stay my call, such as deleting data or changing a task's priority. A session that reaches a fork in anything else says which option it takes and why, takes it, and reports the fork in the same reply. The fork goes on record as a question, and the work does not wait behind it.

Your list will be different, because it depends on where you work. On a team it may hold a merge into the main branch or a message to a client, and next to a production system a deploy or a change to a database. So take the shape and not my four items: a list that is short and written in the rules file, a go that covers one action, and a default for everything outside the list.

## 7. One dashboard for everything that needs me

Once sessions report up, their status lines and their questions sit in the ledger, and the ledger is a handful of files that nobody wants to read raw. So Claude and I built a dashboard on top of it: a local web page, served from my own Mac, that reads the ledger and the task and idea files and gathers everything in one place. It was the first thing I looked at in the morning and the tab that stayed open all day, and it gave every working day the same shape: see where each piece of work stands, answer what waits for me, go back to work. You may not need one. I needed it because a typical working day had six sessions, and my busiest had 18.

It grew by one habit. I used it for a day or two, wrote down what was hard to read, and sent Claude the whole batch. It has been through 43 such rounds. These are the parts I used most, and what each one told me.

**The landing page.** It has three parts and a footer.

- **Session cards.** Every session I am talking to has a card. A card opens with where its session says it stands, and it carries what I kept glancing for: the session's id, how much of its context window is used, and the files it has touched, which I would open and read now and then.
- **Needs Saber.** The open questions, the blocking ones first, each with its session's recommendation. This was the most important part of the whole dashboard, because it told me what every session needed from me and what was holding it up. A strip of chips above the list shows the tasks in flight, and a click on one opens that task's two paragraphs in plain words, which is how I reminded myself what a task was about. When the session that asked has ended, the row says that the question waits for the task's next session.
- **Box.** The rented GPU machines that are running, each with its state. A machine is billed by the hour, so on the days one was up I wanted it in sight.
- **The footer** runs under every view. It shows how many commits wait to be pushed in each repository, and how much of the week's Claude usage is spent.

A look-up bar sits on top of every view. I type any id, of a task, a question, a commit or an idea, and it takes me there.

The pictures show my dashboard on the kit's demo project, a made-up thesis about street trees, because my own tasks and questions stay private.

{{< carousel label="The landing page" caption="The landing page, from its first version to the one I use: session cards, what waits for me, the rented machine and the footer." >}}
{{< slide src="00-first-page.png" alt="The first version of the dashboard: a light page titled Project state, with four counters for idea files, task ids, reports and scored entries, and the head of a list of tasks." >}}
{{< slide src="01-landing.png" alt="A dark dashboard page. On the left, five session cards, each with a short id, its task, a state such as RUNNING or WAITING, and how much of its context window it has used. On the right, a list of seven open questions with their type and task, a panel with one rented GPU machine running, and along the bottom a footer with commits to push and usage." >}}
{{< slide src="02-session-card.png" alt="One session card, opened. Its head reads c47e9a13, canopy map, T2, 412k of 1.00M context, running. Below are the task's title and a paragraph about it, the report it is working on, when it started, and a table of the files it read or edited." >}}
{{< slide src="03-needs-saber.png" alt="A list of seven open questions, each with an id, a label such as BLOCKING, REVIEW, DECISION or FYI, the session that asked and its task. The first is marked as waiting for its task's next session. The second is opened: a question about nine sensors that read too warm, with the session's recommendation under it and a box for the answer." >}}
{{< slide src="04-box-footer.png" alt="A panel listing one rented GPU machine with the session and task it belongs to, its state RUNNING, 2 hours 51 minutes up and 4 dollars 63 spent. Below it the dashboard's footer: commits waiting to be pushed in each repository, the last commit, open tasks, ideas, and usage as two small bars." >}}
{{< /carousel >}}

**Docs.** Everything a session finds lands in a Markdown file, which left me with a lot to read: 172 reading notes alone. The preview pane of my code editor was limiting for that. Finding a file was a trip through the file explorer, and a long file gave me nothing to jump by. So we built a reader of our own, with everything I wanted and nothing I did not. It has three columns.

- **On the left, the files**, on shelves by kind: tasks, ideas, reports, reading notes. The files I starred and the ones I read last sit on top, and one box filters the list or searches the text.
- **In the middle, the file**, under a bar that stays in view with its name, its path and a row of small controls. A star pins the file, so that I get back to it in one click. A button copies its path, so that I can paste it into a session's chat. Two more hide the left or the right column when I only want to read. Chips under the bar say what kind of file it is and its status.
- **On the right, the table of contents**: every heading and every dated entry, so a section that runs 1,170 lines under one heading shows up as its 19 entries.

Each kind of file has its own colour and typeface wherever its name appears, in the list and inside the text, so a report, an idea and a task are told apart at a glance. Every id in a document is a link to the thing it names. The view has a landing page of its own, which leads with the file I was reading last, then what I pinned and what changed this week. It also opens any Markdown file on my Mac in the same layout. We built the first version in a single day, and on its second day I called it "a life saver for my day to day job".

{{< carousel label="Docs" caption="Docs: a file open in its three columns, and the view's own landing page." >}}
{{< slide src="05-docs-file.png" alt="A document reader in three columns. On the left a file list with three starred files and five recently read files on top, then shelves of tasks and reports. In the middle a task file about fitting a cooling effect, with four small labels above its title. On the right a table of contents with six headings." >}}
{{< slide src="06-docs-landing.png" alt="The landing page of the document reader, titled The research files. Its sections are Continue reading, with the file read last on top, Pinned, with three starred files, and This week, with columns of recently changed tasks, ideas, reports and hand-offs." >}}
{{< /carousel >}}

**Tasks and Ideas.** Both show as a list or as a board, the way a Notion template would, and both filter and sort on what each file says about itself, such as its status and its priority. The pictures say the rest.

{{< carousel label="Tasks and Ideas" caption="Tasks as a board and Ideas as a list." >}}
{{< slide src="07-tasks-board.png" alt="A board of task cards in four columns: In flight, Open, On hold and Retired. Each card shows a task id, a coloured type label, a priority such as p1, a one-line title and a date." >}}
{{< slide src="08-ideas-list.png" alt="A table of ideas, one per row: a status label such as RAW, TESTING, KEPT or KILLED, the idea's file name, a one-sentence claim such as Trees cool afternoons more than nights, and the tasks that use it." >}}
{{< /carousel >}}

**What I kept, and what I dropped.** Over the project I built a view for every way I thought might help me organise the work, kept the ones I went on opening and removed the rest. A Map of how the files link to each other, a Log and an Archive did not stay. One that stayed is Viz, a tab that draws quality-control plots of the public datasets I hold next to the challenge's own cells. It deserves a write-up of its own, so stay tuned: I will share more about it in the near future.

The kit at the end comes with a cut of this dashboard, with four views: the landing page, Docs, Tasks and Ideas.

## 8. A budget for reading and tokens

If you are on a subscription, you know the week when the usage limit runs out before the work does. When I reached that week, I had built a good deal of harness around Claude: the hooks, the ledger, the dashboard and the agents that review other agents' work. I wanted to be sure that all of it was spending my credits well, so I asked Claude to audit six weeks of our token use from the conversations stored on my Mac, about 61,000 requests.

The three lines, the ledger and the dashboard cost close to nothing. To see where the usage went instead, you need one fact about how a session is billed: every request sends the whole conversation again. So the cost of a session grows with its size times the number of requests in it. One tool call in a session that holds 400,000 tokens costs about six times the same call at 70,000. In a later count, over the five weeks of conversations that were still on my Mac, 97.5% of all tokens were sessions reading their own conversation again.

Four habits follow from that one fact.

**Keep the cache warm.** Claude keeps a recent conversation ready, so that sending it again is cheap. On my subscription, the main conversation's cache lasts one hour after the last request. Come back later than that and the whole conversation is rebuilt at the full rate. Those returns were 12% of our spend in the six weeks. A session that ends a piece of work now schedules one small ping for 50 minutes later, which keeps it warm while I am away in another session. Before a longer break, the cheaper move is to compact the conversation, so that the return rebuilds a summary and not the whole thing.

**Keep sessions small.** Two thirds of what our main sessions cost came from requests with more than 400,000 tokens of conversation behind them. So a session that grows past that size writes a hand-off, and a fresh one picks the task up. A hook warns both of us as a session grows. A new topic gets a new session. A big read goes to a helper, which returns its conclusion and keeps the pages out of the main conversation.

**Budget what a session reads.** Anything a session reads stays in its conversation and is paid for again on every later request. That is the reason for the routing table in section 1, and it is why I watch what loads before a session's first turn: the rules file, the memory index, the description of every skill, and whatever the hooks print. When we measured it, that start-up text came to about 8,000 tokens, and the rules file was a little over half of it. Two things went wrong here. One of my hooks pasted the same 490-token reminder into conversations about 8,800 times, mostly into helpers that could do nothing about it. And the list of open questions that every new session receives grew until it was about 70% of what my hooks printed at the start. Hooks now stay silent inside helpers, and the nightly job keeps that list short.

**Match the review to the stakes.** Helper agents whose only job was to review other agents' work were taking 27% of the spend. Sessions had plenty of written reasons to review and none to skip it. Review now comes in four tiers, and the first tier is none.

| Tier | For | Review |
|---|---|---|
| 0 | code covered by its tests, generated tables, housekeeping | none |
| 1 | a write-up whose numbers sit in a generated table | one cheap pass, each sentence against the table |
| 2 | a new method, or scripts before a paid run | one critic |
| 3 | a submission, or anything published | several critics, and a second agent that tries to refute each serious finding |

The helpers have narrow roles, a researcher, a verifier, an analyst and a critic, because the agent that finds a claim should not be the one that checks it. I also pick the model by the kind of work. As an example, this is how I had it by the end of the project: Fable 5.2 for planning and the hardest calls, Opus 5.5 for implementation and most of everything else, and Sonnet 5.5 for the helpers that read and check, such as the one that holds a write-up against its table.

One warning before you measure your own. All of these numbers came from stored conversations, and Claude Code deletes a stored conversation once it is older than 30 days, unless you raise one setting, `cleanupPeriodDays`. I learned that after the challenge had ended, so I cannot tell you how many tokens the whole project used, and I wish I had known it before I started. Set it on day one.

## Take-home messages

Three months of working this way looked like this from my side. My records count 488 sessions. A typical working day had six of them, and the busiest had 18. Between them they put 536 decisions in front of me, asked for 101 reviews and sent 529 notes that needed no reply. The median decision had my answer on record about two hours after it was asked. If I had to hand a colleague the short version of what those months taught me, it would be these eight points.

1. **Audit your instruction files on a schedule.** The rules file, the memory notes and the skills are read by every session, and they go stale without telling you. Each audit in this post found something. One found rules for a pipeline that no longer existed. Another found a memory note that sent every write-up to a round of reviewers. Claude can run the audit, and "audit this file as the first thing every session reads" is the whole prompt. A small job on my Mac does a lighter version of this every night: it lists the files that the day's work left out of date.
2. **Add a rule when a failure repeats, and write the reason beside it.** The rules in this post are there because something broke first.
3. **If a rule matters, let a script hold it.** A rule that depends on an agent remembering gets forgotten: of 644 helpers, one followed mine. The three lines are filed by a hook, and a commit that includes the private folder is refused by a hook.
4. **What is worth keeping goes in a file, and one writer per file is the safe number.** A conversation ends, and a file that several sessions write to can be emptied by one of them.
5. **Ask for a recommendation with every question.** Of the 637 questions that needed an answer from me, 635 came with one.
6. **Try the plain version first.** I built a Map view to remember what each task was about, and two paragraphs on the task's card did the job.
7. **Measure before you cut.** Where the tokens go is not where you would guess. My status lines and my dashboard cost close to nothing, and 27% of our token spend went to agents that review other agents' work, in rounds that nobody had asked for. Claude can count this for you from the conversations stored on your machine.
8. **Start with three pieces.** A rules file that routes, task files and the reply's shape are plain text. Add the three lines when you run sessions side by side, and the dashboard last.

## Build your own

It took me about three months to arrive at this setup, and there are two ways to take it from here.

You can build it by hand from this post. Sections 1 to 3 are plain files that any agent can write, and the table that closes this section has the rules I would copy into a new project, each with the problem it prevents.

Or you can let your agent do it. The kit is a public repository named [`human-in-the-way`](https://github.com/saberhq/human-in-the-way). Open your agent in your project's folder and say:

> Read https://github.com/saberhq/human-in-the-way and set up my project with it. Ask me each choice.

It tells you what it found in your folder, and then it interviews you, one question at a time.

There are seven pieces, in the order of this post: the rules file, tasks and hand-offs, ideas, the two repositories, the three lines with their ledger of questions, the dashboard, and the helper roles with their review tiers. The first four are plain files. The last three install as a Claude Code plugin: you type the two install commands and turn the kit on yourself, and the agent never does either. The dashboard is a cut of mine, with four views: the landing page, Docs, Tasks and Ideas.

Setup only adds. It never moves, renames or deletes a file that was already there. The only changes it makes to a file of yours are marked blocks, in your rules file for example, and three settings, each shown to you first and made only on your yes. It also makes no commit, so in a git project you can read what it added in `git status` first.

The rules, in the kit's numbering:

| | Rule | The problem it prevents |
|---|---|---|
| 1 | Stage files by explicit path, never `git add -A`. | committing another session's half-finished work |
| 2 | Never rewrite pushed history. Fix a mistake in a new commit. | breaking the commit ids that notes and tasks cite |
| 3 | A task is a file with one owning session, a plain-words summary, a next step and a log. | two sessions doing the same work, and a new one working out again what the last one knew |
| 4 | End a piece of work with the three lines. | reading whole conversations to find what waits for you |
| 5 | A short list of what needs my go. Everything else proceeds, and a fork is taken and reported in the same reply. | sessions waiting for a yes they did not need, or acting without one they did need |
| 6 | Review matched to the stakes, with a tier that needs none. | paying for review where the tests already catch the error |
| 7 | Name a session by its id, never by its automatic name. | records credited to the wrong session after a restart |
| 8 | Never edit a generated file by hand. | tables that disagree with their data |
| 9 | Write a number where a word of degree would stand, and check the smallest case before writing "every". | claims that sound measured and are not |
| 10 | A session that stops leaves a short hand-off, frozen once taken. | decisions lost between one session and the next |
| 11 | A helper that reads outside text holds your private files or a way to send things out, never both. | an instruction hidden in a web page sending your files out |
| 12 | An idea is one file for life, with dated outcomes and a "revisit if" when it is set aside. | trying a dead idea again blind, and losing negative results |
| 13 | A reply that opens or ends a piece of work has the five parts, and there is one report per piece of work. | replies you cannot act on |
| 14 | Write for the reader described in this file: name a thing and say what it does before using it again. | reports full of terms you never agreed on |
| 15 | With two repositories: public text says what the code does, and the why stays private. | reasons you meant to keep private ending up in public text |

## Contribute to the kit

The kit is the first public version of something that one person built for one project. It was shaped by research work, on a Mac, with Claude Code, and it surely has gaps that I never ran into. I want it to grow into a tool that many people use and many people maintain, and I cannot get it there alone. The repository is public under the MIT licence, and a small fix is as welcome as a large one.

- **Use it and tell me what broke.** Set it up in a project of your own and open an issue for anything that was confusing, wrong or missing. A report from a real project is the most useful thing you can send.
- **Take it where I have not been.** The plugin runs on macOS and Linux and needs Claude Code, and Windows is not supported yet. The first four pieces are plain files, but I have only tried them with Claude Code. If you work on another system or with another agent, your notes or your fix will help everyone who comes after you.
- **Add what your kind of work needs.** Mine turned around ideas. Yours may turn around clients, features or experiments, and the kit has no template for those yet. It has no nightly job either.
- **Improve what is there.** A clearer sentence in the documentation, a better view in the dashboard, a rule that saved you from a failure of your own: send a pull request.

The repository's `CONTRIBUTING.md` says how to run the checks and which rules a change has to keep. The one thing that does not go in a public issue is a security problem, which is reported privately, as `SECURITY.md` describes. If you are not sure where to start, open an issue and say what you have in mind.

## Glossary

The words this post leans on, as I use them here.

| Term | What it means here |
|---|---|
| Box | A rented GPU machine, billed by the hour. |
| Brief | The short text that a hook hands every new session: its name, the three lines, and the questions that already wait for me. |
| Cache | Claude's short-lived copy of a recent conversation, which makes sending it again cheap. On my subscription it lasts one hour after the last request. |
| Context window | Everything a session holds at one moment: the instruction files, the files it has read and the conversation so far. Its size is fixed. |
| Dashboard | The local web page that reads the ledger and the project's files and shows what needs me. |
| Fork | A point where the work could go two ways. A session takes one, says why, and reports it in the same reply. |
| Go | My explicit yes for one action on the short list that waits for it, such as a push. |
| Hand-off | One page that a session writes for the session that continues its work. |
| Helper | An agent that a session starts for one job and that reports back to it. Claude Code calls it a subagent. |
| Hook | A small script that Claude Code runs at a fixed moment, such as the start of a session or the end of a reply. Git has hooks of its own, such as one that runs before a commit. |
| Idea file | One file that follows an idea for its whole life, with a dated entry for every result. |
| Ledger | The plain text files that record every status line and every question. One program writes them, and the dashboard reads them. |
| Nightly job | A script that the system's scheduler starts every night, with no session open. Mine closes the questions I have already answered and lists the files that the day's work left out of date. |
| Question | What a session asks of me in the third of its three lines. A decision or a review needs my answer, and an fyi is a note that needs none. Each one gets an id such as A12. |
| Reading budget | The smallest set of pages that answers a session's question. It matters because everything a session reads is paid for again on every later turn. |
| Routing table | The table that closes my rules file. Each row says what to read for one kind of request, and how much of it. |
| Standing file | A file at the root of the repository that answers a question which keeps coming back, such as the glossary or the changelog. |
| Task | One piece of work, kept as one file with a permanent id such as T12. |
| The three lines | The status block that closes a session's reply: its state, where the result landed, and what it asks of me. |

Thank you for reading. If this was useful to you, please share it with a colleague who works with agents. And if the kit helps you, a star on its repository helps other people find it ;)
