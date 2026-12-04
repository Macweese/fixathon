# The AI agents

The repo has five AI agents. Each agent has one job.
They work in [Claude Code](https://claude.com/claude-code). You start them with a short command.

Do [SETUP.md](SETUP.md) first.

## The five agents

| Agent | Its job | What it writes |
|---|---|---|
| **researcher** | Does deep research for one task and makes a build plan. | `docs/research/L2.md` |
| **research-verifier** | Checks the research against its sources. It tries to find errors. | `docs/research/L2.verify.md` |
| **builder** | Writes and runs the code, from the verified plan. | Code and tests on a branch |
| **reviewer** | Runs the finished code and looks for errors. | `docs/reviews/L2.md` |
| **project-manager** | Makes a GitHub issue for each task in the plan. | Issues in the team repo |

The first four agents work as a pipeline. The result of one agent starts the next agent.

```
 researcher --> research-verifier --> builder --> reviewer --> pull request --> a person merges
     ^               |                  ^            |
     +---- FAIL -----+                  +-- CHANGES -+
        (2 times at most)               (2 times at most)
```

Each agent starts with an empty memory. The verifier and the reviewer do not see how the work was made. They see only the result. This is why they can find errors that the first agent did not see.

## The commands

Type these in Claude Code, in the project folder.

| You type | What happens |
|---|---|
| `/job L2` | The complete pipeline for job L2: research, verify, build, review, pull request. |
| `/job L2 research` | Only research and verify. The result is a pull request with the research. |
| `/job ready` | Builds each job that has verified research on `main` but no build yet. |
| `/board` | Makes or updates the GitHub issues from the plan. |

You can run the same command again after a stop. The pipeline reads the files in `docs/research/` and `docs/reviews/`, and continues where it stopped.

A quick task (Q1, Q2, ...) has no research stage: `/job Q7` goes directly to build and review.
If you want research for a quick task, type `/job Q7 research` first, then `/job Q7`.

## Before you start

1. Select the strongest model that you have. Type `/model` in Claude Code.
2. Get the newest code (SETUP.md, Part 2, Step 2).
3. Tell the team in the group chat which job you start. Two people must not run the same job.

## How to run one job

1. Type the command, for example:

```
/job L2
```

2. Claude asks for permission before it runs some commands. For safe commands such as `git` and `python`, select "Yes, and don't ask again".
3. Wait. A long job can take a long time. You can do a quick task in a second terminal.
4. The pipeline stops by itself in these cases:

| It stops when | What you do |
|---|---|
| The research has a question for a person. | Answer the question. The pipeline continues. |
| The verifier or the reviewer still finds errors after 2 repair rounds. | Read the errors. Decide with the team: make the task smaller, or fix it by hand. |
| The pull request is open. | Read the summary and the review file. Then follow SETUP.md, Part 2, Step 8. |

5. Read the summary before you merge. The agents can be wrong. You are responsible for what you merge.

## The builder that listens

One person can let Claude Code wait for verified research and build it automatically.

1. Open Claude Code in a separate terminal.
2. Type:

```
/loop 10m /job ready
```

Each 10 minutes, Claude gets the newest `main` and looks for research with the verdict `PASS` that has no build. If it finds one, it builds it, reviews it and opens a pull request.

Use this when one person (or a different AI tool) writes the research and merges it to `main` first.
Only one person runs the listener. To stop it, press `Esc` or close the terminal.

## Set up the issues and the board (repo owner, one time)

### Step 1. Turn on issues

1. Open https://github.com/Macweese/fixathon
2. Click **Settings**.
3. Go down to **Features**.
4. Put a check mark next to **Issues**.

### Step 2. Make the issues

Type this in Claude Code:

```
/board
```

For this, Claude needs access to GitHub. One of these is sufficient:

- Claude Code on the web, with the Claude GitHub App installed on the team repo.
- Claude Code on your computer, with the GitHub command line tool. Install it from https://cli.github.com and then run:

```bash
gh auth login
```

Run `/board` again each time the plan changes. It does not make duplicates.

### Step 3. Make the Kanban board

GitHub changes the names of its buttons from time to time. If a name below is not there, look for a similar one.

1. Open the team repo on GitHub and click the **Projects** tab.
2. Click **Link a project**, then **New project**.
3. Select the template **Board**. Give it the name `Fixathon`. Click **Create project**.
4. In the project, click the **...** menu (top right), then **Workflows**.
5. Click **Auto-add to project**. Select the repo `fixathon`. Set the filter to `is:issue`. Click **Save and turn on workflow**.
6. Issues that exist already are not added automatically. Click **+ Add item** at the bottom of a column, then **Add item from repository**, and select all issues.

Now the board has three columns: **Todo**, **In Progress** and **Done**.

### How the team uses the board

1. When you take a task, open its issue and put yourself under **Assignees**. Move the card to **In Progress**.
2. When the pull request with `Closes #12` is merged, GitHub closes the issue and moves the card to **Done**.

## Rules for work with the agents

1. One job at a time for each person. A long job uses a lot of your Claude usage limit.
2. Do not merge a pull request that has `VERDICT: CHANGES` in its review file.
3. A `PASS` or `APPROVE` verdict lowers the risk. It does not remove it. Open the app and look at the result yourself.
4. Do not give an API key to an agent in the chat. Put keys in a file named `.env`. Git ignores this file.

## If you use a different AI tool

The agents are plain text files in `.claude/agents/`. For a different tool (for example Gemini or ChatGPT):

1. Open the file for the role that you want, for example `.claude/agents/researcher.md`.
2. Copy the text below the second `---` line.
3. Paste it as the first message, and add: "The task ID is L2. Here is docs/PLAN.md:" and then the plan text.

The automatic steps between the agents work only in Claude Code. With a different tool, you move the result from one agent to the next by hand.
