# How to set up and work together

Read Part 1 one time and do each step in order.
Then use Part 2 each time you start a task.

## Words you need

| Word | Meaning |
|---|---|
| Repository (repo) | The project folder that Git tracks. |
| Team repo | `Macweese/fixathon` on GitHub. All finished work goes here. |
| Fork | Your own copy of the team repo on GitHub. |
| Clone | A copy of your fork on your computer. |
| Branch | A separate line of work. One task has one branch. |
| Commit | A saved step, with a short message. |
| Push | Send your commits from your computer to GitHub. |
| Pull request (PR) | A request to put your branch into the team repo. |
| `origin` | The short name for your fork. |
| `upstream` | The short name for the team repo. |

How the three copies connect:

```
 TEAM REPO (upstream)  <---- pull request ----  YOUR FORK (origin)
        |                                            ^
        |  git pull upstream main                    |  git push
        v                                            |
        +-------------->  YOUR COMPUTER  ------------+
```

New code comes down from the team repo. Your work goes up to your fork.
A pull request moves it from your fork into the team repo.

---

## Part 1: Do this one time

### Step 1. Install the tools

1. Make a GitHub account, if you do not have one.
2. Install Git from https://git-scm.com/downloads
3. Install Python 3.11 or newer from https://www.python.org/downloads
4. Open a terminal and check that both work:

```bash
git --version
```

```bash
python --version
```

On a Mac, the command can be `python3` instead of `python`.

### Step 2. Make your fork

1. Open https://github.com/Macweese/fixathon
2. Click **Fork** (top right).
3. Click **Create fork**.

> **If you own the team repo (Macweese):** you cannot fork your own repo.
> Skip Step 2 and Step 4. In Step 3, clone the team repo itself.
> In all later commands, type `origin` where this document says `upstream`.

### Step 3. Copy your fork to your computer

Replace `YOUR-USERNAME` with your GitHub username.

```bash
git clone https://github.com/YOUR-USERNAME/fixathon.git
```

```bash
cd fixathon
```

### Step 4. Connect your computer to the team repo

```bash
git remote add upstream https://github.com/Macweese/fixathon.git
```

Check the result:

```bash
git remote -v
```

You must see four lines: two with `origin` and your username, and two with `upstream` and `Macweese`.

### Step 5. Make the Python environment

```bash
python -m venv .venv
```

Turn it on. Do this again each time you open a new terminal.

Mac or Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```bash
.venv\Scripts\Activate.ps1
```

Install the packages:

```bash
pip install -r requirements.txt
```

The file `requirements.txt` arrives with task Q1 in the plan.
If the file is not there yet, do this last command later.

### Step 6. Repo owner only: let the team merge

1. Open the team repo on GitHub.
2. Click **Settings**, then **Collaborators**, then **Add people**.
3. Add the two other team members.

Now each person can merge a pull request. The team does not wait for one person.

---

## Part 2: Do this for each task

### Step 1. Pick a task

1. Open [PLAN.md](PLAN.md) and pick one task, for example `Q3`.
2. Tell the team in the group chat: "I take Q3."

### Step 2. Get the newest code

```bash
git checkout main
```

```bash
git pull upstream main
```

### Step 3. Make a branch for the task

Use the task ID and two or three words.

```bash
git checkout -b q3-mock-data
```

### Step 4. Do the work

Write the code. Run it. Make sure that it works.

### Step 5. Save your work

Look at what you changed:

```bash
git status
```

Add the changes and save them with a message:

```bash
git add .
```

```bash
git commit -m "Q3: add mock data generator"
```

You can do Step 5 many times for one task.

### Step 6. Send the branch to your fork

```bash
git push -u origin q3-mock-data
```

### Step 7. Open a pull request

1. Open your fork on GitHub.
2. Click the yellow button **Compare & pull request**.
3. Check the top line: the base repository must be `Macweese/fixathon` and the base must be `main`.
4. Write one sentence about what you did.
5. Click **Create pull request**.

> **The automatic review by Claude does not work for a pull request from a fork.** The tests run, but Claude does not review it and does not report its failures. See [AUTOMATION.md](AUTOMATION.md).
> If the owner added you to the team repo (Part 1, Step 6), you can send the branch to the team repo instead: in Step 6, type `git push -u upstream q3-mock-data`. Then open the pull request in the team repo.

### Step 8. Merge

1. Paste the pull request link in the group chat.
2. One other person reads it and clicks **Merge pull request**.

For small tasks, a quick look is enough. Speed is more important than a perfect review.

### Step 9. Start the next task

Go back to Step 1. Do not skip Step 2: it gives you the work that the others merged.

---

## Part 3: Team rules

1. Do not work on `main`. Always make a branch.
2. One task = one branch = one pull request.
3. Keep pull requests small. Merge often.
4. Always get the newest code (Part 2, Step 2) before you start.
5. Do not commit data files, API keys or the `.venv` folder. The `.gitignore` file stops most of these.
6. If two people must change the same file, talk first.
7. Mock data is not real data. Always put the word "MOCK" on it in the app and in the pitch.

---

## Part 4: When something goes wrong

### Git says "CONFLICT"

This happens when you and another person changed the same lines.

1. Go to your branch and get the newest code:

```bash
git pull upstream main
```

2. Git prints the names of the files that have a conflict. Open each file.
3. Find the lines that start with `<<<<<<<`, `=======` and `>>>>>>>`.
4. Keep the correct code. Delete the three marker lines.
5. Save and send:

```bash
git add .
```

```bash
git commit -m "Merge main into my branch"
```

```bash
git push
```

If you do not know which code is correct, ask the person who wrote the other version.

### You changed files on `main` by mistake

If you did not commit yet, make a branch now. Your changes move with you.

```bash
git checkout -b my-task-name
```

### GitHub says that your pull request "can't automatically merge"

This is a conflict. Do the steps under "Git says CONFLICT". The pull request updates when you push.

### You committed an API key

Tell the team at once. Make a new key on the provider's website and delete the old one.
A key that was on GitHub is not safe, even if you delete the commit.

### You are stuck for more than 15 minutes

Ask the team. Do not lose an hour to a Git problem.

---

## Part 5: Work with an AI helper

The repo has ready-made AI agents for research, build and review. [AI_AGENTS.md](AI_AGENTS.md) explains how to use them.
The rules below are for all AI tools.

1. Give the AI one task at a time. Give it the task ID.
2. Tell it where to work. Example:

```
Read docs/PLAN.md. Do task Q3 only.
Work on the branch q3-mock-data. Do not change files that the task does not need.
```

3. Read what the AI wrote, and run it, before you open a pull request. You are responsible for your pull request.
4. Do not paste API keys into an AI chat.
5. If you use Claude Code on the web: open https://claude.ai/connect-github and install the Claude GitHub App on **your fork**. Without this, Claude cannot push to your fork.
