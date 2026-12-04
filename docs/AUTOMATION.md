# The automatic agents on GitHub

Four workflows run on GitHub by themselves. You do not start them.
They are different from the agents in [AI_AGENTS.md](AI_AGENTS.md), which you start with a command on your computer.

| Workflow | It starts when | What it does |
|---|---|---|
| **CI** | A pull request opens or changes, or `main` changes. | Runs the checks and the tests. |
| **Claude review** | A pull request opens or changes. | Claude reviews the changes and writes comments. |
| **Claude** | A person writes `@claude` in an issue or a pull request. | Claude does what the person asks. |
| **Claude CI failure** | The CI workflow fails. | On a pull request: Claude makes a small fix, or explains the failure in a comment. On `main`: Claude makes an issue with the label `ci-failure`. |

Claude does not approve and does not merge. A person always does that.

## Setup (repo owner, one time)

The workflows do nothing until these steps are done.

### Step 1. Install the Claude GitHub App

1. Open https://github.com/apps/claude
2. Click **Install** (or **Configure**), select the account that owns the repo, and select the repo.

### Step 2. Turn on issues and Actions

1. Open the repo on GitHub and click **Settings**.
2. Under **General**, go down to **Features** and put a check mark next to **Issues**.
3. Click **Actions**, then **General**. Select **Allow all actions and reusable workflows**.
4. On the same page, put a check mark next to **Allow GitHub Actions to create and approve pull requests**. Click **Save**.

### Step 3. Add the Claude token as a secret

1. On your computer, run this command and copy the token that it prints:

```bash
claude setup-token
```

2. In the repo, click **Settings**, then **Secrets and variables**, then **Actions**.
3. Click **New repository secret**.
4. The name is `CLAUDE_CODE_OAUTH_TOKEN`. Paste the token as the value. Click **Add secret**.

The token is a password. Do not put it in a file, a chat or a commit.
The work that Claude does on GitHub uses the Claude subscription of the person who made the token.

### Step 4. Merge these files to `main`

The workflows start to work when the folder `.github/workflows/` is on `main`.

### Step 5. Make the Kanban board

Follow "Make the Kanban board" in [AI_AGENTS.md](AI_AGENTS.md).
With the "Auto-add" workflow of the board, each new issue goes on the board. This includes the `ci-failure` issues.

## Test that it works

1. Make a branch **in the team repo** (not in a fork), change one line, and open a pull request.
   - The **CI** check must show a green check mark.
   - After some minutes, Claude must write a review comment.
2. Write this comment on the pull request: `@claude say hello`. Claude must answer.
3. Add a Python file with a syntax error to the branch and push it. CI fails. Claude must write a comment that explains the failure, or push a fix.

If a step does not work, open the **Actions** tab of the repo and read the log of the failed run.

## Limits

1. **Forks do not work with the Claude workflows.** A pull request from a fork cannot read the secret, so Claude does not review it and does not fix its CI failures. The CI workflow itself does run. For automatic reviews, each team member needs write access to the team repo and pushes branches to it directly.
2. **One automatic fix for each failure.** If CI still fails after Claude's fix, Claude stops and a person must look.
3. **Claude cannot move cards on the board.** The board's own workflows do that (new issue: added to the board; closed issue: moved to Done).
4. **Each run uses the subscription limit** of the person who made the token. If the limit is reached, the Claude workflows fail until it resets. To review less often, delete `synchronize` from the `types` line in `claude-review.yml`.
5. **These workflows were checked for format errors, but they were not run on GitHub yet.** Do the tests above before you rely on them.

## How to turn a workflow off

Open the **Actions** tab, click the workflow name on the left, click the **...** button, and click **Disable workflow**.
