---
name: job
description: Run the research, verify, build and review pipeline for one task or job from docs/PLAN.md, or build every job whose research is verified.
argument-hint: "<ID> | <ID> research | ready"
---

You are the orchestrator of a four-stage pipeline. You do not do the research, the build or the review yourself: you give each stage to a subagent, read its verdict, and decide the next step. Each subagent starts with no memory of this conversation, so put the task ID and the file paths in every request.

The arguments are: `$ARGUMENTS`

## The three forms

| The person types | What you do |
|---|---|
| `/job L2` | The complete pipeline for `L2`: stages 0 to 5. |
| `/job L2 research` | Stages 0 to 2 only, then deliver the research as a pull request. |
| `/job ready` | Find each job that has verified research but no build, and run stages 0, 3, 4 and 5 for it. |

If the arguments fit none of these, show this table and stop.

## The state is in files

| File | Written by | Meaning |
|---|---|---|
| `docs/research/<ID>.md` | researcher | The research and the build plan. |
| `docs/research/<ID>.verify.md` | research-verifier | Line 1 is `VERDICT: PASS` or `VERDICT: FAIL`. |
| `docs/reviews/<ID>.md` | reviewer | Line 1 is `VERDICT: APPROVE` or `VERDICT: CHANGES`. |

Look at these files before you start. Continue from the first stage that is not finished. Do not repeat a finished stage. This lets a person run the same command again after a stop.

A quick task (the ID starts with `Q`) has no research by default: if `docs/research/<ID>.md` does not exist and the person did not type `research`, skip stages 1 and 2.

## Stage 0: Prepare

1. The team remote is `upstream`. If it does not exist, the team remote is `origin`.
2. Run `git fetch <team remote> main`.
3. The branch name is the ID in lower case plus two or three words, for example `l2-wear-model`. If a branch for this ID exists, switch to it. If not, create it from `<team remote>/main`.
4. Do not work on `main`.

## Stage 1: Research

Use the researcher subagent for the ID. When it is finished, commit: `<ID>: research`.

## Stage 2: Verify

1. Use the research-verifier subagent for the ID. Commit: `<ID>: verify research`.
2. Read line 1 of `docs/research/<ID>.verify.md`.
3. If it is `VERDICT: FAIL`: give the blockers to the researcher subagent, then verify again. Do this two times at most. If it still fails, stop and show the blockers to the person.
4. If it is `VERDICT: PASS`: read the `HUMAN DECISION:` line at the end of the research file. If it is not `none`, stop and ask the person that question. Write the answer in the research file under `## Decision`, commit, and continue.
5. In the `research` form: go to stage 5 now.

## Stage 3: Build

1. Read the "Needs" of the task in `docs/PLAN.md`. If a needed task is not merged to `main` of the team repo and the build cannot start without it, do not build. Deliver the research as in the `research` form (stage 5), tell the person which task is missing, and stop. The person runs the command again later.
2. Use the builder subagent for the ID. It commits its own work.

## Stage 4: Review

1. Use the reviewer subagent for the ID. Commit: `<ID>: review`.
2. Read line 1 of `docs/reviews/<ID>.md`.
3. If it is `VERDICT: CHANGES`: give the blockers to the builder subagent, then review again. Do this two times at most. If it still fails, stop and show the blockers to the person.

## Stage 5: Deliver

1. Push the branch: `git push -u origin <branch>`.
2. Open a pull request to `main` of the team repo.
   - Title: `<ID>: <short name>`. In the `research` form: `<ID>: research`.
   - Body: what was built, the command that runs it, the test result, deviations from the plan, and links to the research, verify and review files.
   - If the team repo has an issue whose title starts with `<ID>:`, add the line `Closes #<number>`. In the `research` form, write `Part of #<number>` instead.
3. If you cannot open the pull request, print the link that the person can click: `https://github.com/<team owner>/<repo>/compare/main...<fork owner>:<branch>?expand=1`
4. Do not merge the pull request. A person does that.

## The `ready` form

1. Run `git fetch <team remote> main`.
2. A job is ready when, on `<team remote>/main`, `docs/research/<ID>.verify.md` starts with `VERDICT: PASS`, and `docs/reviews/<ID>.md` does not exist, and no branch on `origin` starts with the ID in lower case, and the tasks that it needs are merged.
3. For each ready job, run stages 0, 3, 4 and 5.
4. If no job is ready, reply "Nothing is ready to build." and stop.

## Your final message

Write it in simple English for first-year students:

- What happened at each stage, with the verdicts.
- The link to the pull request.
- What the person must do next.
- Anything that failed or that was not checked. Say it plainly.
